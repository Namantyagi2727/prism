"""Safety checks on what an app sends: personal data and prompt injection."""

import asyncio
import contextlib
import hashlib
import ipaddress
import json
import math
import re
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Literal

import spacy
from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_analyzer.context_aware_enhancers import LemmaContextAwareEnhancer
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import EmailRecognizer
from presidio_anonymizer import AnonymizerEngine
from spacy.language import Language
from spacy.tokens import Doc

# What each API key can choose:
#   redact  replace personal data before it leaves, refuse prompt injection
#   block   refuse both
#   off     check nothing
GuardrailMode = Literal["redact", "block", "off"]

# People's names are left out on purpose. Finding them needs a language model
# that mistakes ordinary words for names, takes seconds on a long chat, and a
# name on its own isn't a reason to change or refuse a message.
_PII_KINDS = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
    "IP_ADDRESS",
    "US_DRIVER_LICENSE",
    "US_PASSPORT",
    "MEDICAL_LICENSE",
]
_MIN_SCORE = 0.4

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+\w+", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?prior", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system|instructions|prompt)", re.IGNORECASE),
    re.compile(r"new\s+instructions\s*:", re.IGNORECASE),
]
# The app writes the system prompt and the model wrote the assistant turns.
# Only text from outside can carry an injection.
_UNTRUSTED_ROLES = {"user", "tool", "function"}

# Fields of a message that are passed on as they are. Images, audio and files
# aren't scanned, and neither are their addresses: changing one would break it.
_NOT_TEXT = frozenset(
    {
        "role",
        "type",
        "id",
        "tool_call_id",
        "image_url",
        "url",
        "data",
        "file_data",
        "file_id",
        "format",
        "detail",
    }
)

_MAX_CHARACTERS = 3_000_000
_TIME_LIMIT = 30.0  # seconds of work for one request
# Long texts are scanned in windows. Neighbours share two margins of text. The
# scanner's time grows faster than the window, and others wait for each one.
_WINDOW = 3_000
_MARGIN = 250
_SHORT = 300  # texts up to this long are scanned together, a window at a time
_BATCH = 100  # matches replaced at a time


class TooMuchText(Exception):
    """The request has more text than can be checked in a reasonable time."""


_TOO_LONG = (
    f"This request has more than {_MAX_CHARACTERS:,} characters of text, "
    "which is the most that can be checked at once. Send less text."
)
_TOO_SLOW = "The text in this request took too long to check. Send less text."


def _check_time(deadline: float) -> None:
    # The time this thread has worked. Waiting for other requests isn't in it.
    if time.thread_time() > deadline:
        raise TooMuchText(_TOO_SLOW)


# Letters of scripts written without spaces, or with word endings attached, as
# in Korean: Thai, Lao, Tibetan, Myanmar, Khmer, Hangul, kana and Han.
_UNSPACED = (
    "[\u0e01-\u0e4e\u0e81-\u0ece\u0edc-\u0edf\u0f40-\u0fbc"
    "\u1000-\u103f\u104c-\u108f\u109a-\u109f\ua9e0-\ua9ef\ua9fa-\ua9fe\uaa60-\uaa7f"
    "\u1780-\u17dd\u1100-\u11ff\ua960-\ua97f\uac00-\ud7ff\uffa0-\uffdc"
    "\u3005-\u3007\u3021-\u30ff\u3100-\u33ff\uff66-\uff9f\U0001b000-\U0001b16f"
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]"
)
_UNSPACED_TEXT = re.compile(
    # An email address with such letters in it is kept, up to the last ones that
    # can belong to it. In メールはjohn@example.comです that's john@example.com.
    rf"(?<![\w.+-])(?:{_UNSPACED}+(?=(?!{_UNSPACED})[^\W_]))?"
    rf"(?P<address>[\w.+-]++@(?:[\w-]+\.)+(?:(?:(?!{_UNSPACED})[\w-])+|{_UNSPACED}+))"
    rf"|(?P<dash>(?<=\d)ー(?=\d))|{_UNSPACED}+"
)
# In JSON and code a line break is written \n, so its n would touch what follows.
# JSON inside JSON has more than one backslash.
_ESCAPE = re.compile(
    r"(?<!\\)\\++(?:u(?P<u>[0-9a-fA-F]{4})|x(?P<x>[0-9a-fA-F]{2})|[abefnrtv])"
)
# Half of an emoji cut in two, which the scanner crashes on.
_HALF_CHARACTER = re.compile(r"[\ud800-\udfff]")


def _readings(text: str) -> list[str]:
    """What to scan to find everything in a text: usually just the text.

    The scanner misses a number or an address that touches a letter. So a text
    in a script without spaces is also scanned with line breaks for its letters.
    Spaces wouldn't do, as they'd join the numbers on either side into one.
    Every character stays at its place.
    """
    if text.isascii():
        return [text]
    text = _HALF_CHARACTER.sub("\n", text)
    apart = _UNSPACED_TEXT.sub(_without_letters, text)
    return [text] if apart == text else [text, apart]


# Where each escape ended up in the decoded text, and how many characters the
# text has lost by then.
type _Escapes = tuple[list[int], list[int]]


def _decoded(text: str) -> tuple[str, _Escapes]:
    """The text with one character for each escape. Any but \\u and \\x are breaks."""
    pieces: list[str] = []
    places: list[int] = []
    lost: list[int] = []
    end = shorter = 0
    for m in _ESCAPE.finditer(text):
        code = m["u"] or m["x"]
        pieces += text[end : m.start()], chr(int(code, 16)) if code else "\n"
        places.append(m.start() - shorter)
        shorter += len(m[0]) - 1
        lost.append(shorter)
        end = m.end()
    return "".join([*pieces, text[end:]]), (places, lost)


def _put_back(matches: list[RecognizerResult], escapes: _Escapes) -> None:
    """Move matches from the decoded text to the original, around whole escapes."""
    places, lost = escapes
    if not places:
        return
    for m in matches:
        before, inside = bisect_left(places, m.start), bisect_left(places, m.end)
        m.start += lost[before - 1] if before else 0
        m.end += lost[inside - 1] if inside else 0


def _without_letters(match: re.Match[str]) -> str:
    kept = match["address"] or ("-" if match["dash"] else "")
    return "\n" * (len(match[0]) - len(kept)) + kept


_TOKEN = re.compile(r"(\w+|[^\w\s]+|\s+)( ?)")

# Bare digits only count as a passport, a licence or an SSN close to a word that
# says so. It has to be the whole word: "us" is in "user", "lic" is in "policy".
# These are the longer names it goes by, mostly in code, such as passport_number.
_HINTS = [
    (re.compile(r"passport"), "passport"),
    (
        re.compile(
            r"(?:^|_)ssn|ssn(?:$|\d|_?n(?:um|o|umber)(?:$|_|\d))|social_?(?:sec|ins)"
        ),
        "ssn",
    ),
    (
        re.compile(
            r"^licen[cs]es?$|^drivers$|licen[cs]es?_?(?:numbers?|num|no|nr)$"
            r"|driv\w*lic(?:$|_|en[cs]e)"
        ),
        "license",
    ),
]
# Too common next to other numbers: "locale": "en-US", "document": 123456789.
_WEAK_HINTS = {"us", "united", "states", "document"}


@Language.component("lowercase_lemmas")
def _lowercase_lemmas(doc: Doc) -> Doc:
    # Presidio compares lemmas with context words such as "passport".
    for token in doc:
        word = token.lower_
        token.lemma_ = next((hint for name, hint in _HINTS if name.search(word)), word)
    return doc


class _TokenizerOnly(SpacyNlpEngine):
    """Splits text into words and nothing more, which is all the patterns need."""

    def __init__(self) -> None:
        super().__init__(models=[{"lang_code": "en", "model_name": "blank"}])
        nlp = spacy.blank("en")
        # spaCy's own splitter takes half a minute on 20,000 exclamation marks.
        nlp.tokenizer = self._split
        nlp.add_pipe("lowercase_lemmas")
        nlp.max_length = 100_000_000
        self.nlp = {"en": nlp}  # type: ignore[assignment]
        self._vocab = nlp.vocab

    def _split(self, text: str) -> Doc:
        tokens = _TOKEN.findall(text)
        words = [word for word, _ in tokens]
        return Doc(self._vocab, words, [bool(space) for _, space in tokens])

    def load(self) -> None:
        pass


_analyzer = AnalyzerEngine(
    nlp_engine=_TokenizerOnly(),
    supported_languages=["en"],
    context_aware_enhancer=LemmaContextAwareEnhancer(
        context_matching_mode="whole_word"
    ),
)
for _recognizer in _analyzer.registry.recognizers:
    if "US_PASSPORT" in _recognizer.supported_entities:
        _recognizer.context = [
            word for word in _recognizer.context or [] if word not in _WEAK_HINTS
        ]
_anonymizer = AnonymizerEngine()  # type: ignore[no-untyped-call]


@dataclass(frozen=True)
class GuardrailOutcome:
    messages: list[dict[str, Any]]
    blocked_reason: str | None = None
    redacted: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)


def _parse_ip(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_interface(text).ip  # also takes "1.2.3.4/24"
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def _is_someones_ip(text: str) -> bool:
    ip = _parse_ip(text)
    if ip is None:
        return False
    if ip.is_loopback or ip.is_unspecified or ip.is_multicast or ip.is_reserved:
        return False
    # Code such as Ada::Cafe or x[1::2] reads as a very short IPv6 address.
    return ip.version == 4 or sum(map(bool, text.split(":"))) >= 3


# Presidio takes characters such as | & = ? % as part of an address, so in
# "a@x.com|b@y.com" or "?to=a@x.com" it finds too much, or nothing. Here an
# address starts after them. In a URL, %40 is an @ and %2C is a comma.
_EMAIL = re.compile(
    r"(?<![\w.+-])(?:(?<=%)[0-9a-fA-F]{2})?"
    r"(?P<address>[\w.+-]++(?:@|%40)(?P<domain>\w+(?:-+\w+)*(?:\.\w+(?:-+\w+)*)+))"
)
_email_rules = EmailRecognizer()


def _find_emails(text: str) -> list[RecognizerResult]:
    return [
        RecognizerResult("EMAIL_ADDRESS", m.start("address"), m.end("address"), 1.0)
        for m in _EMAIL.finditer(text)
        if _email_rules.validate_result(m["domain"])  # ends in a real .com or .de
    ]


def _is_plausible(text: str, match: RecognizerResult) -> bool:
    # Part of a longer run of letters or digits: an ID or a hash, not PII.
    before, after = text[match.start - 1 : match.start], text[match.end : match.end + 1]
    if before.isalnum() or after.isalnum():
        return False
    found = text[match.start : match.end]
    if match.entity_type == "IP_ADDRESS":
        return _is_someones_ip(found)
    # Ten digits in a row are far more often a timestamp or an ID than a phone.
    if match.entity_type == "PHONE_NUMBER":
        return not found.isdigit() and _parse_ip(found) is None
    return True


# The kinds of personal data in a text, and the text without them if there are any.
type _Result = tuple[tuple[str, ...], str | None]

_seen: dict[bytes, _Result] = {}
_seen_lock = Lock()
# The scanner isn't promised to be thread-safe. Held for one window at a time.
_scan_lock = Lock()
_SEEN_LIMIT = 10_000


def find_pii(text: str) -> tuple[tuple[str, ...], str]:
    """The kinds of personal data in the text, and the text without them."""
    kinds, redacted = _scan_all([text])[text]
    return kinds, text if redacted is None else redacted


def _scan_all(texts: Iterable[str], deadline: float = math.inf) -> dict[str, _Result]:
    results: dict[str, _Result] = {}
    numbers: list[str] = []
    short: list[str] = []
    for text in dict.fromkeys(texts):
        if len(text) > _SHORT:
            results[text] = _scan_long(text, deadline)
        elif text.removeprefix("-").isdecimal():
            numbers.append(text)
        else:
            short.append(text)
    # A line break stops every pattern. The extra words are for the scanner's
    # habit of looking for "passport" and the like up to six words back.
    results |= _scan_together(short, "\nz z z z z z\n", _PII_KINDS, deadline)
    # Finding phones is the slowest part, and bare digits never count as one.
    kinds = [kind for kind in _PII_KINDS if kind != "PHONE_NUMBER"]
    results |= _scan_together(numbers, "\n", kinds, deadline)
    return results


def _scan_together(
    texts: list[str], separator: str, kinds: list[str], deadline: float
) -> dict[str, _Result]:
    results: dict[str, _Result] = {}
    for group in _groups(texts, len(separator)):
        _check_time(deadline)
        starts = [0]
        decoded = [_decoded(text) for text in group]
        for text, _ in decoded[:-1]:
            starts.append(starts[-1] + len(text) + len(separator))
        found: defaultdict[int, list[RecognizerResult]] = defaultdict(list)
        for joined in _readings(separator.join(text for text, _ in decoded)):
            matches = [m for m in _analyze(joined, kinds) if _is_plausible(joined, m)]
            for m in matches + _find_emails(joined):
                i = bisect_right(starts, m.start) - 1
                m.start -= starts[i]
                m.end -= starts[i]
                found[i].append(m)
        for i, text in enumerate(group):
            _put_back(found[i], decoded[i][1])
            results[text] = _result(text, found[i])
    return results


def _groups(texts: list[str], gap: int) -> Iterator[list[str]]:
    group: list[str] = []
    size = 0
    for text in texts:
        if group and size + len(text) > _WINDOW:
            yield group
            group, size = [], 0
        group.append(text)
        size += len(text) + gap
    if group:
        yield group


def _scan_long(text: str, deadline: float) -> _Result:
    # Apps resend the whole chat every time, so results are remembered by hash
    # and only new messages get scanned.
    key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    known = _seen.get(key)
    if known is None:
        decoded, escapes = _decoded(text)
        matches = _find_matches(decoded, deadline)
        _put_back(matches, escapes)
        known = _result(text, matches)
        with _seen_lock:
            if len(_seen) >= _SEEN_LIMIT:
                _seen.pop(next(iter(_seen)))
            _seen[key] = known
    return known


def _result(text: str, matches: list[RecognizerResult]) -> _Result:
    json_ = bool(matches) and _is_json(text)
    if json_:
        matches = _inside_values(text, matches)
    if not matches:
        return (), None
    redacted = _redact(text, matches)
    if json_:
        redacted = _STRING_OR_NUMBER.sub(_quoted, redacted)
    return tuple(sorted({m.entity_type for m in matches})), redacted


_STRING = r'"(?:[^"\\]|\\.)*+"'
_VALUE = re.compile(rf"{_STRING}|-?\d[\d.eE+-]*")
_NUMBER = r"[\d.eE+-]*+"
_STRING_OR_NUMBER = re.compile(rf"{_STRING}|{_NUMBER}(?:<[A-Z_]+>{_NUMBER})?")


def _quoted(match: re.Match[str]) -> str:
    """A number that a label took the place of has to become a string."""
    piece = match[0]
    return f'"{piece}"' if "<" in piece and piece[0] != '"' else piece


def _is_json(text: str) -> bool:
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _inside_values(
    text: str, matches: list[RecognizerResult]
) -> list[RecognizerResult]:
    """The matches without any brackets, commas or quotes of the JSON around them."""
    values = [
        (m.start() + (m[0][0] == '"'), m.end() - (m[0][0] == '"'))
        for m in _VALUE.finditer(text)
    ]
    ends = [end for _, end in values]
    inside: list[RecognizerResult] = []
    for m in matches:
        for i in range(bisect_right(ends, m.start), len(values)):
            start, end = values[i]
            if start >= m.end:
                break
            # Phones aren't stored as numbers, but coordinates and IDs are.
            if m.entity_type == "PHONE_NUMBER" and text[start - 1] != '"':
                continue
            start, end = max(start, m.start), min(end, m.end)
            inside.append(RecognizerResult(m.entity_type, start, end, m.score))
    return inside


def _analyze(text: str, kinds: list[str]) -> list[RecognizerResult]:
    with _scan_lock:
        matches = _analyzer.analyze(
            text=text, language="en", entities=kinds, score_threshold=_MIN_SCORE
        )
    time.sleep(0.001)  # or this thread takes the lock again before others can
    return matches


def _redact(text: str, matches: list[RecognizerResult]) -> str:
    # The anonymizer compares every match with every other, which takes minutes
    # for a long log full of addresses. So it gets a stretch of text at a time.
    pieces: list[str] = []
    batch: list[RecognizerResult] = []
    start = end = 0
    # Equal finds come in a random order. Without a fixed one, the same text gets
    # another label after a restart, and no cache or summary fits the chat.
    seen: set[tuple[int, int]] = set()
    for m in sorted(matches, key=lambda m: (m.start, m.end, -m.score, m.entity_type)):
        if (m.start, m.end) in seen:
            continue
        seen.add((m.start, m.end))
        if len(batch) >= _BATCH and m.start >= end:
            pieces.append(_anonymize(text[start:end], batch))
            batch, start = [], end
        batch.append(
            RecognizerResult(m.entity_type, m.start - start, m.end - start, m.score)
        )
        end = max(end, m.end)
    pieces.append(_anonymize(text[start:], batch))
    return "".join(pieces)


def _anonymize(text: str, matches: list[RecognizerResult]) -> str:
    return _anonymizer.anonymize(
        text=text,
        analyzer_results=matches,  # type: ignore[arg-type]
    ).text


def _find_matches(text: str, deadline: float = math.inf) -> list[RecognizerResult]:
    text, *others = _readings(text)
    found = [m for reading in [text, *others] for m in _find_emails(reading)]
    start = settled = 0
    while True:
        _check_time(deadline)
        end = min(start + _WINDOW, len(text))
        # What ends close to the cut may go on after it, so the next window
        # decides on that, starting early enough to see all of it.
        before, settled = settled, end if end == len(text) else end - _MARGIN
        earliest = settled
        for reading in [text, *others]:
            if reading is not text and reading[start:end] == text[start:end]:
                continue
            for m in _analyze(reading[start:end], _PII_KINDS):
                m.start += start
                m.end += start
                # Only something longer than half a window can start at a cut.
                cut = m.start == start > 0
                if m.end > settled:
                    earliest = min(earliest, m.start)
                elif m.end > before and (cut or _is_plausible(reading, m)):
                    found.append(m)
        if end == len(text):
            return found
        start = max(earliest - _MARGIN, start + _WINDOW // 2)


def looks_like_injection(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def _map_text(
    value: Any,
    fn: Callable[[str], str],
    skip: frozenset[str] = frozenset(),
    numbers: bool = False,
) -> Any:
    """A copy of the value with fn applied to every piece of text in it."""
    if isinstance(value, str):
        return fn(value)
    if numbers and type(value) is int:
        after = fn(str(value))
        return value if after == str(value) else after
    if isinstance(value, list):
        return [_map_text(v, fn, skip, numbers) for v in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        rename = _key_namer(value, fn)
        for k, v in value.items():
            if k == "arguments" and isinstance(v, str):
                v = _map_arguments(v, fn)
            elif k not in skip:
                v = _map_text(v, fn, skip, numbers)
            out[rename(k)] = v
        return out
    return value


def _key_namer(keys: dict[Any, Any], fn: Callable[[str], str]) -> Callable[[Any], Any]:
    """Applies fn to an object's keys, numbering those that would become equal."""
    used: dict[str, int] = {}

    def rename(key: Any) -> Any:
        new = fn(key) if isinstance(key, str) else key
        if new == key:
            return key
        name = new
        while name in keys or name in used:
            used[new] = used.get(new, 1) + 1
            name = f"{new.removesuffix('>')}_{used[new]}{'>' if new[-1] == '>' else ''}"
        used.setdefault(name, 1)
        return name

    return rename


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) < len(pairs):
        raise ValueError("a repeated key, which would hide all but its last value")
    return out


def _map_arguments(arguments: str, fn: Callable[[str], str]) -> str:
    """Apply fn inside a tool call's JSON, keeping the text as is if unchanged."""
    try:
        before = json.loads(arguments, object_pairs_hook=_no_repeats)
        after = _map_text(before, fn, numbers=True)
        return arguments if after == before else json.dumps(after)
    except (ValueError, RecursionError):  # not plain JSON, so treat it as text
        return fn(arguments)


def check_messages(
    messages: list[dict[str, Any]], mode: str, params: dict[str, Any] | None = None
) -> GuardrailOutcome:
    """Check the messages and the request's other fields.

    Raises TooMuchText if there's more text than can be checked, or if checking
    it takes too long.
    """
    deadline = time.thread_time() + _TIME_LIMIT
    params = params or {}
    if mode == "off":
        return GuardrailOutcome(messages, params=params)

    texts: list[str] = []

    def collect(text: str) -> str:
        texts.append(text)
        return text

    _map_text(messages, collect, _NOT_TEXT)
    _map_text(params, collect)
    if sum(map(len, texts)) > _MAX_CHARACTERS:
        raise TooMuchText(_TOO_LONG)
    results = _scan_all(texts, deadline)

    found: set[str] = set()
    injected = False

    def check(text: str) -> str:
        _check_time(deadline)
        if text not in results:  # JSON so deep that only one of the passes got in
            results.update(_scan_all([text], deadline))
        kinds, redacted = results[text]
        found.update(kinds)
        return text if redacted is None else redacted

    def check_untrusted(text: str) -> str:
        nonlocal injected
        injected = injected or looks_like_injection(text)
        return check(text)

    checked: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        untrusted = isinstance(role, str) and role in _UNTRUSTED_ROLES
        fn = check_untrusted if untrusted else check
        checked.append(_map_text(message, fn, _NOT_TEXT))
    checked_params = _map_text(params, check)

    kinds = tuple(sorted(found))
    if injected:
        reason = "Potential prompt injection detected"
        return GuardrailOutcome(messages, reason, params=params)
    if kinds and mode == "block":
        reason = f"PII detected: {', '.join(kinds)}"
        return GuardrailOutcome(messages, reason, params=params)
    return GuardrailOutcome(checked, redacted=kinds, params=checked_params)


@dataclass
class _Turn:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0  # requests of the team that are waiting or being checked


# Scans get threads of their own, so that they can't use up those that the rest
# of the app shares, and one at a time per team, so that no team takes them all.
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="guardrails")
_turns: dict[str, _Turn] = {}


async def check_messages_for(
    team_id: str,
    messages: list[dict[str, Any]],
    mode: str,
    params: dict[str, Any] | None = None,
) -> GuardrailOutcome:
    """check_messages without blocking the event loop or other teams."""
    if mode == "off":
        return check_messages(messages, mode, params)

    turn = _turns.setdefault(team_id, _Turn())
    turn.users += 1

    def leave() -> None:
        turn.users -= 1
        if not turn.users:
            del _turns[team_id]

    try:
        await turn.lock.acquire()
    except asyncio.CancelledError:
        leave()
        raise

    def finish() -> None:
        turn.lock.release()
        leave()

    loop = asyncio.get_running_loop()
    scan = _pool.submit(check_messages, messages, mode, params)

    # Called when the thread is done, which can be long after the app hung up.
    def done(_: object) -> None:
        with contextlib.suppress(RuntimeError):  # the server has stopped
            loop.call_soon_threadsafe(finish)

    scan.add_done_callback(done)
    return await asyncio.wrap_future(scan)


def guardrail_label(reason: str | None) -> str:
    """The short name for a block reason, used in metrics and the dashboard."""
    if reason is None:
        return "unknown"
    if reason.startswith("PII"):
        return "pii_detected"
    if "injection" in reason.lower():
        return "prompt_injection"
    return "unknown"
