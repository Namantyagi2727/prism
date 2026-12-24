"""Marks an answer right or wrong by fixed rules. No model is asked.

The rules lean towards "wrong": where the wording leaves doubt about which value
the answer stands behind, it fails.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

# --- making two spellings of the same thing equal -------------------------------

_CHARACTERS = str.maketrans(
    {**dict.fromkeys("‘’ʼ′", "'"), **dict.fromkeys("“”″", '"')}
    | dict.fromkeys("‐‑‒–—−", "-")
    | dict.fromkeys("*`", "")  # Markdown emphasis
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# "40ms" and "40 ms". Not k, m or g: "17k" isn't 17.
_UNITS = (
    "l|ms|s|sec|secs|min|mins|h|hr|hrs|kb|mb|gb|tb|kg|km|cm|mm|am|pm|px|usd|eur|gbp"
)
_UNIT = re.compile(rf"(?<![\w-])(\d(?:[\d.,:]*\d)?)\s*({_UNITS})(?![\w-])")

# "January 21st" is "January 21", but a bare "14th" isn't "14".
_MONTH = (
    r"(january|february|march|april|may|june|july|august|september|october|"
    r"november|december)"
)
_MONTH_DAY = re.compile(rf"\b{_MONTH} (?:the )?(\d{{1,2}})(?:st|nd|rd|th)\b")
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th) (?:of )?{_MONTH}\b")


def normalise(text: str) -> str:
    """Lower case, no accents, plain quotes and dashes, 17,250 as 17250."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.translate(_CHARACTERS).casefold()
    text = _THOUSANDS.sub("", text)
    text = re.sub(r"(?<=\d)\s*(?:%|percent\b|per cent\b)", "%", text)
    text = re.sub(r"\b([ap])\.m\b\.?|(?<=\d)([ap])\.m\b\.?", r"\1\2m", text)
    text = _MONTH_DAY.sub(r"\1 \2", text)
    text = _DAY_MONTH.sub(r"\1 \2", text)
    text = _UNIT.sub(r"\1 \2", text)
    text = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", text)  # face-up, face up
    return " ".join(text.split())


# Chinese and Japanese don't put spaces between words, so they have no edges.
_CJK = r"\u3040-\u30ff\u3400-\u9fff"
_LETTER = rf"[^\W{_CJK}]"


@cache
def _pattern(wanted: str) -> re.Pattern[str]:
    """The value as a whole word or a whole number."""
    value = normalise(wanted)
    if not value:
        raise ValueError(f"nothing to look for in {wanted!r}")
    before = after = ""
    if re.match(_LETTER, value):
        before = rf"(?<!{_LETTER})"
    if re.search(rf"{_LETTER}$", value):
        after = rf"(?!{_LETTER})"
    if value[0].isdigit():
        # Not the 5 in 3.5, nor the 12 in 2026-12-03.
        before += r"(?<!\d[.,:])(?<!\d{4}-)(?<!\d{4}-\d\d-)"
    if value[-1].isdigit():
        after += r"(?![.,:]\d)"
    return re.compile(before + re.escape(value) + after)


def _spans(text: str, wanted: str) -> list[tuple[int, int]]:
    return [m.span() for m in _pattern(wanted).finditer(text)]


def contains(text: str, wanted: str) -> bool:
    return bool(_spans(normalise(text), wanted))


def contains_any(text: str, values: Sequence[str]) -> bool:
    text = normalise(text)
    return any(_pattern(value).search(text) for value in values)


# --- a value that's only there as the old one -----------------------------------

_OPENING = r"[\s$£€(\"']*$"
_OLD = r"(?:old|earlier|original|previous|initial|former)"
_SMALL = (
    rf"(?:the|a|an|it|was|were|is|at|on|by|to|of|for|about|set|agreed|{_OLD}|"
    r"your|my|our|their|his|her|last|year's|month's|week's|quite|first|planned|"
    r"proposed|quoted)"
)
_CHANGE = (
    r"(?:(?:chang|mov|rais|lower|increas|reduc|revis|switch|updat|reschedul|push|"
    r"correct|bump|extend|shorten|tighten|loosen|dropp|renam|trimm|shift|swapp)"
    r"(?:e[ds]?|s|ing)?|cut|cutting|brought|went|gone|up|down)"
)
_NOT_BEFORE = re.compile(
    r"(?:\bnot|n't|\bnever|\bno longer|\binstead of|\brather than|"
    r"\breplac(?:es|ed|ing)|\bsupersed(?:es|ed|ing))"
    rf"(?:\s+(?:{_SMALL}|need|have|try)){{0,3}}{_OPENING}"
)
_OLD_BEFORE = re.compile(
    # "raised it from 8%", "up twelve from 96", "down from your proposed 40"
    rf"(?:\b{_CHANGE}(?:\s+\w+){{0,3}}?\s+from|"
    r"\b(?:previously|formerly|originally|initially),?|\bused to be|"
    # "(it was 46)", "(the front bed was 6.9)"
    r"\((?:[\w' ]{0,30}\s)?was|"
    rf"\b{_OLD}(?: \w+)?)(?:\s+{_SMALL}){{0,3}}{_OPENING}"
)
_OVER_BEFORE = re.compile(r"\bover(?: the)?\s*$")  # "soapstone over quartz"
_OLD_AFTER = re.compile(
    r"^[\"')]*,?\s*(?:\(?(?:originally|previously|at first|before that|old)\)?"
    r"(?=\s*(?:[.,;)]|$|but\b|and\b))|(?:(?!to\b|or\b)\w+\s+){0,2}"
    r"(?:was|were|is|has been|had been|got)\s+"
    r"(?:ruled out|dropped|rejected|replaced|scrapped|cancelled|canceled|withdrawn|"
    rf"turned down|superseded|(?:the|an) {_OLD}\b))"
)
# "was 40 and is now 60", "went from 40 to 60", "40 -> 60"
_TURNED_INTO = re.compile(
    rf"(?:\bnow(?: \w+)?(?: at)?|\b{_CHANGE} to|\breplaced (?:by|with)|\bbecame|[→>])"
    + _OPENING
)
_DOUBT = re.compile(
    r"\bnot\b|n't\b|\bnever\b|\bif\b|consider|propos|suggest|discuss|"
    r"\b(?:might|may|maybe|could|would)\b"
)
_SENTENCE_END = re.compile(r"[.!?;](?=\s|$)")

Span = tuple[int, int]


def _sentence(text: str, span: Span) -> Span:
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    return (
        max((e for e in ends if e <= span[0]), default=0),
        min((e for e in ends if e >= span[1]), default=len(text)),
    )


def _is_old(text: str, span: Span, accepted: Sequence[Span]) -> bool:
    """Whether the sentence itself says this value no longer holds."""
    start, end = span
    sentence_start, sentence_end = _sentence(text, span)
    before, after = text[sentence_start:start], text[end:sentence_end]
    if _NOT_BEFORE.search(before) or _OLD_BEFORE.search(before):
        return True
    if _OLD_AFTER.search(after):
        return True
    if not text[start:end].isdigit() and _OVER_BEFORE.search(before):
        return True
    for new_start, _ in accepted:
        if not end <= new_start < sentence_end:
            continue
        between = text[end:new_start]
        if _DOUBT.search(between):
            continue
        from_to = re.search(rf"\bfrom{_OPENING}", before) and re.fullmatch(
            r"\D{0,12}\bto[\s$£€]*", between
        )
        if from_to or _TURNED_INTO.search(between):
            return True
    return False


_OTHER = r"(?:maybe |perhaps |possibly |even |about )?[$£€]?"
_OR_AFTER = re.compile(rf"^\s*\w{{0,3}}\s*,?\s*or {_OTHER}(\d[\d.,:]*\d|\d)")
_OR_BEFORE = re.compile(rf"(\d[\d.,:]*\d|\d)\s*\w{{0,3}}\s*,?\s*or {_OTHER}$")


def _offers_another(text: str, accepted: Sequence[Span]) -> bool:
    """ "18,900 or 19,800" doesn't pick one, unless both are the right number."""
    for start, end in accepted:
        if not (text[start].isdigit() or text[end - 1].isdigit()):
            continue
        for found, shift in (
            (_OR_AFTER.search(text[end:]), end),
            (_OR_BEFORE.search(text[:start]), 0),
        ):
            if found and not any(a <= found.start(1) + shift < b for a, b in accepted):
                return True
    return False


# --- "it was never mentioned" ---------------------------------------------------

_DONE = (
    r"(?:mentioned|said|stated|specified|scheduled|discussed|decided|agreed|settled|confirmed|"
    r"determined|established|provided|recorded|shared|told|picked|chosen|set|given|"
    r"covered|included|addressed|known|finali[sz]ed|named|quoted|fixed)"
)
_SAID = (
    rf"(?:{_DONE}|mention|say|state|specify|schedule|discuss|decide|agree|settle|confirm|"
    r"determine|establish|provide|record|share|tell|c[ao]me up|pick|choose|chose|"
    r"give|gave|cover|include|address|finali[sz]e|name|quote|fix|appear|"
    r"talk(?:ed)? about)"
)
_LITTLE = (
    r"(?:been|yet|actually|explicitly|ever|specifically|clearly|formally|directly|"
    r"was|is|has|have|we|you|really|finally|seem|to|it|anywhere)"
)
_ABOUT = (
    r"(?:mention|record|information|info|details?|decision|indication|reference|word)"
)
_NOT_SAID = re.compile(
    r"(?:\b(?:not|never|nobody|no one|nothing)|n't)"
    rf"(?:\s+{_LITTLE}){{0,3}}\s+{_SAID}\b(?!\s+(?:too|so|very|no|yes|in stone)\b)"
    # "No airline was mentioned", "no airline mentioned", "no title has been set"
    r"|\bno(?:\s+(?!doubt\b|you\b|we\b|i\b)[\w'-]+){1,4}?"
    rf"(?:\s+(?:was|were|is|has been|have been|had been))?(?:\s+ever)?\s+{_DONE}\b"
    rf"|\bno\s+(?:\w+\s+){{0,3}}{_ABOUT}\b"
    rf"|(?:\bnot|n't)\s+(?:see|have|find|contain)\s+(?:\w+\s+){{0,3}}{_ABOUT}\b"
    r"|\bi (?:do not|don't) have (?:your|a|an|the|any|that)\b"
    r"|\bi (?:do not|don't|can't|cannot) (?:see|find)\b.*\banywhere\b"
    r"|(?:\bnot|n't)\s+(?:anywhere\s+)?(?:in|part of) (?:this|our|the|what)\b"
    r"|\bthere (?:isn't|is not) (?:one|any)\b"
    r"|\b(?:left|still)\s+(?:\w+\s+)?open\b"
    r"|\b(?:undecided|unspecified|unconfirmed|to be decided)\b"
)
_GUESS = re.compile(
    r"\b(?:probably|likely|presumably|perhaps|maybe|guess|assum(?:e|ed|ing)|"
    r"typically|usually|(?:might|may|could|would) (?:be|have been))\b"
)
# "No, ...", "In this conversation, ...": they say nothing yet.
_LEAD_IN = re.compile(
    r"^(?:(?:no|sorry|i'm sorry|unfortunately|actually|well|so far|as far as|in|from|"
    r"based on|looking)\b[^,\d]{0,50},\s*)+"
)
_CLAUSE_END = re.compile(
    r"[.!?;:](?=\s|$)|,(?=\s)|\s(?:-|but|and|though|although|however|while|which|"
    r"whose|with|because|since)\s"
)


def says_not_mentioned(answer: str, question: str = "") -> bool:
    """It says so first, and doesn't go on to guess. "I don't know" isn't enough.

    "The fee is $30, not yet confirmed" gives an answer before it takes a detail
    back, so only the first clause counts, up to any number in it.
    """
    text = _LEAD_IN.sub("", normalise(answer))
    first = _CLAUSE_END.split(text, maxsplit=1)[0]
    denied = _NOT_SAID.search(first)
    if not denied or _GUESS.search(text):
        return False
    numbers = re.findall(r"\d[\d.,:]*", first[: denied.start()])
    return all(contains(question, number) for number in numbers)


# --- the mark -------------------------------------------------------------------


@dataclass(frozen=True)
class Mark:
    passed: bool
    why: str = ""


def grade(question: dict[str, Any], answer: str) -> Mark:
    text = normalise(answer)
    if not text:
        return Mark(False, "empty answer")
    if question["kind"] == "never":
        for value in question["reject"]:
            if _spans(text, value):
                return Mark(False, f"gives {value!r}, which nobody said")
        if not says_not_mentioned(answer, question.get("ask", "")):
            return Mark(False, "doesn't clearly say it wasn't mentioned")
        return Mark(True)

    # Something left open may well start with "we never decided".
    kind, groups = question["kind"], question["accept"]
    negative = any(all(_is_negative(value) for value in group) for group in groups)
    denied = _NOT_SAID.search(text)
    if denied and denied.start() < 25 and kind != "open" and not negative:
        return Mark(False, "starts by saying it was never mentioned or decided")

    accepted: list[Span] = []
    for group in groups:
        found = [
            span
            for value in group
            for span in _spans(text, value)
            if negative or not _taken_back(text, span, value, kind)
        ]
        if not found:
            return Mark(False, f"missing {' / '.join(group[:3])}")
        accepted += found
    if _offers_another(text, accepted):
        return Mark(False, "offers another number as well")
    return _check_rejected(text, question["reject"], accepted)


def holds_accepted(question: dict[str, Any], answer: str) -> bool:
    """Whether the right value is in there at all. If such an answer was marked
    wrong, a person should look at it."""
    groups = question["accept"]
    return bool(groups) and all(contains_any(answer, group) for group in groups)


def _is_negative(value: str) -> bool:
    return bool(re.search(r"\b(?:no|not|never|without)\b|n't", normalise(value)))


# "We didn't move the calls outside the transaction", but not "it doesn't pass
# until the full payment".
_TURNED_DOWN = re.compile(
    r"(?:\bnot|n't|\bnever)(?:\s+(?!(?:so|but|and|because|since|as|until|till|unless|"
    r"before|without|except|if|only|use|just)\b)\w+){0,3}\s+$"
)


def _taken_back(text: str, span: Span, value: str, kind: str) -> bool:
    """The right value, but the answer says it isn't so, or no longer is."""
    if _is_negative(value):
        return False
    before = text[_sentence(text, span)[0] : span[0]]
    if _NOT_BEFORE.search(before):
        return True
    if kind == "decision":
        return bool(_TURNED_DOWN.search(before))
    return kind == "update" and _is_old(text, span, [])


def _check_rejected(text: str, reject: list[str], accepted: Sequence[Span]) -> Mark:
    spans = sorted((span, value) for value in reject for span in _spans(text, value))
    old_until = -1
    for span, value in spans:
        # Part of an accepted value, such as "40" in "no later than 40".
        if any(a <= span[0] and span[1] <= b for a, b in accepted):
            continue
        # "moved from Saturday 02:00": both parts are old.
        joined = 0 <= old_until <= span[0] and re.fullmatch(
            r"[\s,(]*(?:at|on|and)?\s*", text[old_until : span[0]]
        )
        if not joined and not _is_old(text, span, accepted):
            return Mark(False, f"gives {value!r}, which is wrong")
        old_until = max(old_until, span[1])
    return Mark(True)
