"""Measure Resume: what it saves, what it loses and how long people wait.

    python evals/resume/run.py                     a local model, free
    python evals/resume/run.py --only-local-check  two chats, to see that it works
    python evals/resume/run.py --estimate          what a live run would cost
    python evals/resume/run.py --live --chats 3    the real Claude API, costs money
    python evals/resume/run.py --redo-report FILE  mark a saved result again
    python evals/resume/run.py --example           the sums for one very long chat

Both ways go through a real Prism with its own Postgres and Redis, started here
and removed afterwards. That needs Docker. Without --live, a local stand-in plays
the Claude API and Ollama's llama3.2:3b finds its words. README.md explains how to
read the results.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import random
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import asyncpg
import httpx

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src"), str(REPO / "scripts")]

import grading  # noqa: E402

from prism.core.cost import calculate_cost  # noqa: E402
from prism.core.resume import compare, prompt_cost  # noqa: E402
from prism.core.router import Route  # noqa: E402
from prism.core.summary import SUMMARY_TOKENS  # noqa: E402
from prism.core.tokens import count  # noqa: E402

Message = dict[str, Any]
Row = dict[str, Any]

OLLAMA = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LOCAL_MODEL = "llama3.2:3b"
LOCAL_CONTEXT = 20_480
# A small model can repeat itself for ever: without the penalty it wrote the same
# ten lines until it was cut off. This many tokens is longer than a good summary.
LOCAL_LONGEST = 3_000
LOCAL_OPTIONS = {
    "temperature": 0,
    "seed": 1,
    "repeat_penalty": 1.1,
    "repeat_last_n": 1024,
}
SUMMARY_MODEL = "claude-haiku-5-5"
CACHING_DOCS = "https://platform.claude.com/docs/en/build-with-claude/prompt-caching"
HARD_LIMIT_USD = 8.0
AWAY = timedelta(hours=3)
# The same in every arm, and part of the question, so the chat itself is untouched.
INSTRUCTION = "Answer in one short sentence."

# Prism's own defaults. A test keeps these the same as in prism/config.py.
PRISM_DEFAULTS = {
    "RESUME_MIN_TOKENS": 20_000,
    "RESUME_KEEP_TOKENS": 10_000,
    "RESUME_QUOTE_TOKENS": 4_000,
    "RESUME_WAIT_S": 30,
    "RESUME_CHUNK_TOKENS": 80_000,
}
# With the defaults, Resume only pays off from about 25,000 tokens. These chats are
# shorter, to fit a small context or a small bill, so less is kept word for word.
SHORT_LIVE = PRISM_DEFAULTS | {
    "RESUME_MIN_TOKENS": 12_000,
    "RESUME_KEEP_TOKENS": 3_000,
    "RESUME_QUOTE_TOKENS": 1_500,
}
# A laptop needs longer than 30 seconds for a summary. How often it did is reported.
SHORT_LOCAL = PRISM_DEFAULTS | {
    "RESUME_MIN_TOKENS": 5_000,
    "RESUME_KEEP_TOKENS": 1_500,
    "RESUME_QUOTE_TOKENS": 500,
    "RESUME_WAIT_S": 175,
}
# Chats shorter than this are filled up to it, in rough tokens (4 characters each).
FILL_LOCAL = 10_500
FILL_LIVE = 10_500
LONG_PADDING = 25_000  # from here on, Prism's own defaults make sense


# --- the chats ------------------------------------------------------------------


def load_chats(wanted: str | None = None) -> list[dict[str, Any]]:
    """All of them, the first few ("3"), or some by name ("01,07")."""
    chats = [json.loads(p.read_text()) for p in sorted((HERE / "chats").glob("*.json"))]
    if wanted and wanted.isdigit() and not wanted.startswith("0"):
        chats = chats[: int(wanted)]
    elif wanted:
        chats = [c for c in chats if c["id"].startswith(tuple(wanted.split(",")))]
    if not chats:
        raise SystemExit("No chats to run. They belong in evals/resume/chats/")
    for chat in chats:
        check_chat(chat)
    return chats


def check_chat(chat: dict[str, Any]) -> None:
    """Fail now rather than halfway through a paid run."""

    def need(condition: object, problem: str) -> None:
        if not condition:
            raise SystemExit(f"Chat {chat.get('id')}: {problem}")

    messages = chat["messages"]
    need(messages[0]["role"] == "user", "has to start with a user message")
    need(messages[-1]["role"] == "assistant", "has to end with a reply")
    need(sum(m["role"] == "user" for m in messages) > 3, "is too short")
    waiting: set[str] = set()
    for message in messages:
        if message["role"] == "tool":
            need(message["tool_call_id"] in waiting, "a tool result without a call")
            waiting.discard(message["tool_call_id"])
        else:
            need(not waiting, "a tool call without its result")
        waiting |= {c["id"] for c in message.get("tool_calls") or []}
    for question in chat["questions"]:
        need(all(i < len(messages) for i in question["said_at"]), "said_at is off")
        ideal = " ".join(group[0] for group in question["accept"])
        if question["kind"] == "never":
            ideal = "It was never mentioned."
        mark = grading.grade(question, ideal)
        need(mark.passed, f"{question['id']} can't be answered right: {mark.why}")


def forbidden(chat: dict[str, Any]) -> list[str]:
    """Everything the marking looks for, which filler mustn't contain."""
    found: set[str] = set()
    for question in chat["questions"]:
        found.update(value for group in question["accept"] for value in group)
        found.update(question["reject"])
    return sorted(found)


# --- filler ---------------------------------------------------------------------

_PROJECTS = [
    "greenhouse sensor",
    "parcel tracker",
    "photo archive",
    "choir website",
    "bus timetable",
    "chess club",
    "weather station",
    "library kiosk",
    "podcast feed",
    "tide table",
]
_PARTS = "loader mixer sorter router poller packer signer reader writer merger".split()
_NOUNS = "batch frame record packet sample widget ticket bundle digest marker".split()
_VERBS = "queued parsed skipped merged retried flushed copied indexed closed".split()
_PEOPLE = "Ottoline Bertrand Calliope Dragomir Euphemia Fitzwilliam Ghislaine".split()
_JOBS = [
    "rewrite the notes on the {p}",
    "test the {p} on the spare machine",
    "tidy the folder for the {p}",
    "draw a picture of how the {p} fits in",
    "ask around for anyone who still uses the {p}",
    "measure how long the {p} takes",
    "write down what the {p} expects",
]
Keep = Callable[[str], bool]


def _log(rng: random.Random, keep: Keep, size: int) -> tuple[str, str]:
    lines: list[str] = []
    slowest, clock = (0, ""), rng.randrange(40_000)
    while sum(map(len, lines)) < size:
        clock += rng.randrange(1, 90)
        part, took = rng.choice(_PARTS), rng.randrange(2, 9_000)
        noun = f"{rng.choice(_NOUNS)}-{rng.randrange(16**5):05x}"
        stamp = f"{clock // 3600:02}h{clock // 60 % 60:02}m{clock % 60:02}"
        line = f"{stamp} {part} {rng.choice(_VERBS)} {noun} after {took}ms\n"
        if keep(line):
            lines.append(line)
            slowest = max(slowest, (took, noun))
    said = f"The slowest entry is {slowest[1]}. Nothing in there failed."
    return "".join(lines), said


def _table(rng: random.Random, keep: Keep, size: int) -> tuple[str, str]:
    lines: list[str] = []
    most = (0, "")
    while sum(map(len, lines)) < size:
        name = f"{rng.choice(_NOUNS)}_{rng.choice(_PARTS)}_{rng.randrange(16**3):03x}"
        numbers = [rng.randrange(100, 99_999) for _ in range(4)]
        line = f"| {name} | " + " | ".join(map(str, numbers)) + " |\n"
        if keep(line):
            lines.append(line)
            most = max(most, (numbers[0], name))
    head = "| name | rows | bytes | reads | misses |\n|---|---|---|---|---|\n"
    return head + "".join(lines), f"{most[1]} has the most rows."


def _code(rng: random.Random, keep: Keep, size: int) -> tuple[str, str]:
    blocks: list[str] = []
    while sum(map(len, blocks)) < size:
        name = f"{rng.choice(_PARTS)}_{rng.choice(_NOUNS)}_{rng.randrange(16**3):03x}"
        a, b = rng.sample(_NOUNS, 2)
        block = (
            f"def {name}({a}, {b}):\n"
            f"    if not {a}:\n"
            f"        return {b}[:{rng.randrange(100, 999)}]\n"
            f"    {b}.append({a} * {rng.randrange(100, 9_999)})\n"
            f"    return sorted({b}, key={rng.choice(['len', 'str', 'repr'])})\n\n"
        )
        if keep(block):
            blocks.append(block)
    text = "```python\n" + "".join(blocks) + "```\n"
    return text, "Each one does a single small thing."


def _notes(rng: random.Random, keep: Keep, size: int) -> tuple[str, str]:
    lines: list[str] = []
    while sum(map(len, lines)) < size:
        part = f"{rng.choice(_PARTS)} {rng.randrange(16**4):04x}"
        job = rng.choice(_JOBS).format(p=part)
        line = f"- {rng.choice(_PEOPLE)} will {job}\n"
        if keep(line):
            lines.append(line)
    busy = [p for p in _PEOPLE if any(p in line for line in lines)]
    return "".join(lines), f"{', '.join(busy)}: at least one thing each."


_KINDS = (("log", _log), ("table", _table), ("helpers", _code), ("call notes", _notes))


def filler(seed: str, tokens: int, avoid: Sequence[str]) -> list[list[Message]]:
    """Exchanges about side projects, about `tokens` long in all.

    Resume quotes the user's messages of up to 1,500 characters. So that filler
    doesn't push the real ones out, the user pastes more than that or says next to
    nothing, and the assistant's reply holds the rest.
    """
    rng = random.Random(seed)

    def keep(text: str) -> bool:
        return not grading.contains_any(text, avoid)

    exchanges: list[list[Message]] = []
    left, tries = tokens * 4, 0
    while left > 300:
        tries += 1
        if tries > 20_000:
            raise ValueError("couldn't write filler without the words to avoid")
        size = min(rng.choice([900, 1_600, 2_500, 4_500, 7_000]), left - 200)
        name, make = rng.choice(_KINDS)
        text, said = make(rng, keep, max(size, 100))
        project = rng.choice(_PROJECTS).capitalize()
        if len(text) > 1_500 and rng.random() < 0.5:
            ask, answer = f"{project}: anything in these {name}?\n\n{text}", said
        else:
            ask, answer = f"{project}: show me the {name}.", f"{text}\n{said}"
        if not keep(ask) or not keep(answer):
            continue
        exchanges.append(
            [{"role": "user", "content": ask}, {"role": "assistant", "content": answer}]
        )
        left -= len(ask) + len(answer)
    return exchanges


# Characters a token, by Claude's own counter on 2026-12-24. By these, the two
# halves of a mixed chat come to about the same number of tokens.
_PROSE, _LOGS = 3.06, 1.79


def mixed_filler(seed: str, tokens: int, avoid: Sequence[str]) -> list[list[Message]]:
    """Talk from the other chats, then JSON logs, `tokens` rough ones in all."""
    rng = random.Random(seed)
    room = tokens * 4 * _PROSE / (_PROSE + _LOGS)
    exchanges: list[list[Message]] = []
    others = [c["messages"] for c in load_chats() if c["id"] != seed]
    pairs = [pair for chat in others for pair in zip(chat, chat[1:], strict=False)]
    for ask, answer in pairs:
        if (ask["role"], answer["role"]) != ("user", "assistant"):
            continue
        texts = [ask["content"], answer.get("content") or ""]
        if answer.get("tool_calls") or any(
            grading.contains_any(x, avoid) for x in texts
        ):
            continue
        if room < sum(map(len, texts)):
            break
        room -= sum(map(len, texts))
        exchanges.append(
            [{"role": m["role"], "content": m["content"]} for m in (ask, answer)]
        )
    room = tokens * 4 * _LOGS / (_PROSE + _LOGS)
    while room > 300:
        lines, size = [], 0
        while size < min(room, 6_000):
            line = json.dumps(
                {
                    "at": f"{rng.randrange(24):02}h{rng.randrange(60):02}",
                    "part": rng.choice(_PARTS),
                    "request": f"{rng.randrange(16**12):012x}",
                    "took_ms": rng.randrange(2, 9_000),
                    "bytes": rng.randrange(100, 999_999),
                }
            )
            if not grading.contains_any(line, avoid):
                lines.append(line)
                size += len(line) + 1
        ask = "The next part of the log:\n\n" + "\n".join(lines)
        exchanges.append(
            [
                {"role": "user", "content": ask},
                {"role": "assistant", "content": "Nothing failed in there."},
            ]
        )
        room -= size
    return exchanges


def pad(
    messages: list[Message],
    tokens: int,
    seed: str,
    avoid: Sequence[str],
    make: Callable[[str, int, Sequence[str]], list[list[Message]]] = filler,
) -> tuple[list[Message], list[int]]:
    """Spread filler over the old part. Also says where each message ended up."""
    # Between a finished reply and the next question, so no tool call is split.
    places = [
        i
        for i in range(1, len(messages))
        if messages[i]["role"] == "user" and messages[i - 1]["role"] == "assistant"
    ][:-2]
    exchanges = make(seed, tokens, avoid) if tokens > 0 else []
    if exchanges and not places:
        raise ValueError("nowhere to put filler")
    at: dict[int, list[Message]] = {}
    for n, exchange in enumerate(exchanges):
        place = places[(2 * n + 1) * len(places) // (2 * len(exchanges))]
        at.setdefault(place, []).extend(exchange)
    out: list[Message] = []
    moved: list[int] = []
    for i, message in enumerate(messages):
        out += at.get(i, [])
        moved.append(len(out))
        out.append(message)
    return out, moved


@dataclass
class Case:
    """One chat, ready to send."""

    chat: dict[str, Any]
    messages: list[Message]
    own: list[int]  # where each message of the real chat ended up
    padding: int  # rough tokens of filler

    @property
    def params(self) -> dict[str, Any]:
        # Tools stay in the prompt, as in the real chat, but the answer is words.
        tools = self.chat["tools"]
        return {"tools": tools, "tool_choice": "none"} if tools else {}

    @property
    def said_at(self) -> dict[str, list[int]]:
        """Where each question's answer is, now that there's filler."""
        return {
            q["id"]: [self.own[i] for i in q["said_at"]] for q in self.chat["questions"]
        }

    @property
    def back(self) -> int:
        """Where the message that brings the user back is."""
        return max(i for i, m in enumerate(self.messages) if m["role"] == "user")

    @property
    def before(self) -> int:
        """How many messages the last request before the break had."""
        earlier = (
            i
            for i in range(self.back - 1, -1, -1)
            if self.messages[i]["role"] in ("user", "tool")
        )
        return next(earlier) + 1

    def tagged(self, tag: str) -> list[Message]:
        """With a line on top that keeps one arm from reading another's cache."""
        system = f"Conversation {tag}.\n{self.chat['system'] or ''}".strip()
        return [{"role": "system", "content": system}, *self.messages]

    def rough(self, messages: Sequence[Message]) -> int:
        return count(messages, self.params)


def prepare(
    chats: list[dict[str, Any]],
    pad_tokens: int | None,
    fill_to: int,
    mixed: bool = False,
) -> list[Case]:
    cases = []
    make = mixed_filler if mixed else filler
    for chat in chats:
        own = count(chat["messages"], {"tools": chat["tools"]} if chat["tools"] else {})
        tokens = max(fill_to - own, 0) if pad_tokens is None else pad_tokens
        avoid = forbidden(chat)
        messages, moved = pad(chat["messages"], tokens, chat["id"], avoid, make)
        added = count(messages) - count(chat["messages"])
        cases.append(Case(chat, messages, moved, added))
    return cases


# --- prices ---------------------------------------------------------------------


@dataclass(frozen=True)
class Rates:
    """US dollars per million tokens."""

    input: float
    output: float
    read: float
    write: float
    write_1h: float

    def prompt(self, tokens: int, read: int, written: int) -> float:
        plain = tokens - read - written
        total = plain * self.input + read * self.read + written * self.write
        return total / 1_000_000

    def answer(self, tokens: int) -> float:
        return tokens * self.output / 1_000_000


def rates_for(model: str) -> Rates:
    text = (REPO / "src/prism/core/prices.toml").read_text()
    row = tomllib.loads(text)["anthropic"]["models"].get(model)
    if row is None or "long_prompt" in row:
        raise SystemExit(f"{model} has no single price per token in prices.toml")
    # The one-hour price isn't in prices.toml, as Prism doesn't use that cache.
    # It's twice the input price, see CACHING_DOCS.
    hour = 2 * row["input"]
    return Rates(
        row["input"], row["output"], row["cache_read"], row["cache_write"], hour
    )


NO_CACHE = "Send everything, no caching"
FIVE = "Ordinary caching, 5 minutes"
HOUR = "Ordinary caching, 1 hour"
PING = "5-minute cache, kept alive every 4 min"
PING_HOUR = "1-hour cache, kept alive every 55 min"
RESUME = "Resume"
WAYS = (NO_CACHE, FIVE, HOUR, PING, PING_HOUR, RESUME)
GAPS = ((3, "within 5 min"), (30, "after 30 min"), (180, "after 3 hours"))
# Prism waits a minute longer than the cache lasts before it calls a chat cold.
RESUME_AFTER = 6


@dataclass(frozen=True)
class Sizes:
    """What one chat's next message is made of, in tokens."""

    whole: float  # the full prompt
    new: float  # the part no earlier request had
    short: float  # the prompt Resume sent
    summary_usd: float
    turn: float  # what one more exchange adds


def _pings(gap: float, every: int) -> int:
    """Reads that keep the cache alive. The message itself does the last one."""
    return max(math.ceil(gap / every) - 1, 0)


def message_cost(way: str, size: Sizes, rates: Rates, gap: float) -> float:
    """The next message after `gap` minutes, with everything paid in between.
    Without the answer, which costs the same whichever way is used."""
    keep = (size.whole - size.new) * rates.read
    warm = keep + size.new * rates.write
    hour_warm = keep + size.new * rates.write_1h
    if way == NO_CACHE:
        total = size.whole * rates.input
    elif way == FIVE or (way == RESUME and gap <= RESUME_AFTER):
        total = warm if gap <= 5 else size.whole * rates.write
    elif way == HOUR:
        total = hour_warm if gap <= 60 else size.whole * rates.write_1h
    elif way == PING:
        total = _pings(gap, 4) * keep + warm
    elif way == PING_HOUR:
        total = _pings(gap, 55) * keep + hour_warm
    elif way == RESUME:
        total = size.short * rates.write + size.summary_usd * 1_000_000
    else:
        raise ValueError(way)
    return total / 1_000_000


def with_more(
    way: str, size: Sizes, rates: Rates, gap: float, messages: int = 5
) -> float:
    """That message and some more, each sent while the cache is still warm."""
    total = message_cost(way, size, rates, gap)
    resumed = way == RESUME and gap > RESUME_AFTER
    start = size.short if resumed else size.whole
    write = rates.write_1h if way in (HOUR, PING_HOUR) else rates.write
    for n in range(messages):
        before = start + n * size.turn
        if way == NO_CACHE:
            total += (before + size.turn) * rates.input / 1_000_000
        else:
            total += (before * rates.read + size.turn * write) / 1_000_000
    return total


def cheaper_from(
    way: str, sizes: Sequence[Sizes], rates: Rates, limit: int = 24 * 60
) -> int | None:
    """The first minute from which Resume stays cheaper than `way`, up to a day."""

    def total(which: str, gap: int) -> float:
        return sum(message_cost(which, size, rates, gap) for size in sizes)

    dearer = [g for g in range(1, limit + 1) if total(RESUME, g) >= total(way, g)]
    last = dearer[-1] if dearer else 0
    return None if last == limit else last + 1


def worked_example(model: str = "claude-opus-5-6", whole: int = 200_000) -> "Table":
    """One very long chat with Prism's default settings, from the price list alone."""
    keep = PRISM_DEFAULTS["RESUME_KEEP_TOKENS"]
    quotes = PRISM_DEFAULTS["RESUME_QUOTE_TOKENS"]
    route = Route("anthropic", model)
    # The sum Prism does itself before it decides to write a summary.
    choice = compare(
        route,
        Route("anthropic", SUMMARY_MODEL),
        full_tokens=whole,
        old_tokens=whole - keep,
        chunk_tokens=PRISM_DEFAULTS["RESUME_CHUNK_TOKENS"],
        quote_tokens=quotes,
    )
    short = keep + SUMMARY_TOKENS + quotes
    sent = prompt_cost(route, short)
    assert choice.worth_it and choice.short is not None and sent is not None
    summary = float(choice.short - sent)
    new = 500
    sizes = Sizes(whole, new, short, summary, new)
    rates = rates_for(model)
    after = cheaper_from(PING_HOUR, [sizes], rates)
    return Table(
        f"Estimate: a chat of {whole:,} tokens with Prism's default settings",
        ["", *(name for _, name in GAPS)],
        [
            [way, *(f"${message_cost(way, sizes, rates, gap):.2f}" for gap, _ in GAPS)]
            for way in WAYS
        ],
        [
            f"Worked out from {model}'s list prices, not measured. Without the answer.",
            f"Resume sends {short:,} tokens: the newest {keep:,}, up to {quotes:,} of "
            f"the user's own messages and {SUMMARY_TOKENS:,} of notes. Writing the "
            f"notes with {SUMMARY_MODEL} is ${summary:.3f} of its cost.",
            f"The new message is taken as {new} tokens.",
            f"Resume costs less than '{PING_HOUR}' {_gap(after)}.",
        ],
    )


# --- what a live run would cost ---------------------------------------------------

# Used only before there's anything measured. A rough token is 4 characters, and
# Anthropic gives 1M tokens as about 2.5M characters, so 2.5 for each real one:
# https://platform.claude.com/docs/en/models/haiku-5-5/overview
TOKENS_PER_ROUGH = 1.6
# Guesses, in tokens.
QUESTION_ANSWER, RETURN_ANSWER, SUMMARY_LENGTH = 100, 300, 2_000
MAX_ANSWER = {"question": 2_000, "return": 4_000}
MAX_ANSWER_LOCAL = {"question": 150, "return": 150}


def _parts(tokens: float, chunk: int) -> int:
    # Every part also carries the instructions, for which Prism sets 1,000 aside.
    return max(math.ceil(tokens / (chunk - 1_000)), 1)


def summary_cost(tokens: float, chunk: int, written_each: float) -> float:
    """Reading the old part in pieces, at the cache-write price Prism pays."""
    parts = _parts(tokens, chunk)
    read = round(tokens / parts) + 1_000
    each = calculate_cost(
        "anthropic", SUMMARY_MODEL, read, round(written_each), 0, read
    )
    assert each is not None
    return float(each) * parts


def estimate(case: Case, rates: Rates, settings: dict[str, int], asked: int) -> float:
    whole = case.rough(case.messages[: case.back + 1]) * TOKENS_PER_ROUGH
    short = min(settings["RESUME_KEEP_TOKENS"] + SUMMARY_LENGTH + 1_000, whole)
    extra = 300  # the last reply and the question
    total = (whole + short) * rates.write
    total += asked * (whole + short) * rates.read + 2 * asked * extra * rates.write
    total += asked * 100 * rates.input
    total += (3 * asked * QUESTION_ANSWER + 2 * RETURN_ANSWER) * rates.output
    old = max(whole - settings["RESUME_KEEP_TOKENS"], 0)
    chunk = settings["RESUME_CHUNK_TOKENS"]
    summary = summary_cost(old, chunk, SUMMARY_LENGTH / _parts(old, chunk))
    return total / 1_000_000 + summary


class OutOfMoney(Exception):
    pass


@dataclass
class Purse:
    """Stops before a request that could go past the limit, however it turns out."""

    limit: float
    scale: float = 3.0  # real tokens per rough one, until some have been counted
    seen: float = 0.0

    def learn(self, rough: int, real: int) -> None:
        if rough > 1_000:
            self.seen = max(self.seen, real / rough)
            self.scale = self.seen * 1.1

    def worst(self, rough: int, longest: int, rates: Rates, summary: float) -> float:
        prompt = rough * self.scale * rates.write
        return (prompt + longest * rates.output) / 1_000_000 + summary

    def check(self, spent: float | None, worst: float) -> None:
        if spent is None:
            raise OutOfMoney("a request's price isn't known")
        if spent + worst > self.limit:
            raise OutOfMoney(
                f"${spent:.2f} spent, and the next request could take it past "
                f"${self.limit:.2f}"
            )


# --- a small local model that plays Claude --------------------------------------


class LocalWriter:
    """Finds the stand-in's words with Ollama. Never lets it drop part of a prompt."""

    def __init__(self) -> None:
        self.problem = ""  # stays set, so that nobody can miss it

    async def __call__(
        self, system: str, messages: list[dict[str, str]], max_tokens: int
    ) -> tuple[str, bool]:
        opening = [{"role": "system", "content": system}] if system else []
        body = {
            "model": LOCAL_MODEL,
            "messages": [*opening, *messages],
            "stream": False,
            "truncate": False,  # refuse a prompt that's too long, don't cut it
            "shift": False,  # and don't make room by forgetting its start
            "keep_alive": "10m",
            "options": {
                "num_ctx": LOCAL_CONTEXT,
                "num_predict": min(max_tokens, LOCAL_LONGEST),
                **LOCAL_OPTIONS,
            },
        }
        async with httpx.AsyncClient(timeout=900) as client:
            response = await client.post(f"{OLLAMA}/api/chat", json=body)
        reply = response.json()
        characters = sum(len(m["content"]) for m in messages) + len(system)
        if problem := local_problem(reply, characters):
            self.problem = problem
            raise RuntimeError(problem)
        return reply["message"]["content"], reply.get("done_reason") == "length"


def local_problem(reply: dict[str, Any], characters: int) -> str:
    if "error" in reply:
        return f"Ollama refused: {str(reply['error'])[:200]}"
    read = reply.get("prompt_eval_count") or 0
    # No text here comes near eight characters a token, so less means it was cut.
    if read < characters / 8 or read >= LOCAL_CONTEXT:
        return f"Ollama read {read} tokens of a prompt of {characters} characters"
    return ""


# --- a real Prism to measure ------------------------------------------------------

_HELPER = """
import asyncio, json, sys, uuid
from datetime import datetime
from prism.config import settings
from prism.core.chats import note_visit
from prism.core.resume import quotes
async def main():
    print("ready", flush=True)
    while line := await asyncio.to_thread(sys.stdin.readline):
        v = json.loads(line)
        said = "noted"
        if v["do"] == "quotes":
            budget = settings.resume_quote_tokens
            said = quotes(v["messages"], budget_tokens=budget, scale=v["scale"])
        else:
            await note_visit(
                uuid.UUID(v["team"]), v["model"], v["messages"], provider="anthropic",
                real_model=v["model"], prompt_tokens=v["tokens"],
                at=datetime.fromisoformat(v["at"]),
            )
        print(json.dumps(said), flush=True)
asyncio.run(main())
"""


@dataclass
class Lab:
    address: str
    db_port: int
    team: str
    keys: dict[str, str]
    helper: subprocess.Popen[str]
    writer: LocalWriter | None
    seen: list[Any] = field(default_factory=list)

    def query(self, sql: str, *args: Any) -> list[Row]:
        async def run() -> list[Row]:
            db = await asyncpg.connect(
                host="127.0.0.1",
                port=self.db_port,
                user="prism",
                password="prism",
                database="prism",
            )
            try:
                return [dict(row) for row in await db.fetch(sql, *args)]
            finally:
                await db.close()

        return asyncio.run(run())

    def new_log_lines(self) -> list[Row]:
        lines = self.query(
            "SELECT * FROM request_log WHERE NOT id = ANY($1::uuid[]) "
            "ORDER BY created_at",
            self.seen,
        )
        self.seen += [line["id"] for line in lines]
        return lines

    def spent(self) -> float | None:
        """None if anything was sent whose price isn't known."""
        row = self.query(
            "SELECT coalesce(sum(cost_usd), 0) AS spent, count(*) FILTER (WHERE "
            "cost_usd IS NULL AND real_model IS NOT NULL) AS unknown FROM request_log"
        )[0]
        return None if row["unknown"] else float(row["spent"])

    def _help(self, what: dict[str, Any]) -> str:
        assert self.helper.stdin and self.helper.stdout
        self.helper.stdin.write(json.dumps(what) + "\n")
        self.helper.stdin.flush()
        answer = self.helper.stdout.readline()
        if not answer:
            raise RuntimeError("the helper stopped, see the error above")
        return str(json.loads(answer))

    def note_visit(self, model: str, messages: list[Message], tokens: int) -> None:
        """Tell Prism this chat was last used three hours ago."""
        visit = {"do": "note", "team": self.team, "model": model, "tokens": tokens}
        at = (datetime.now(UTC) - AWAY).isoformat()
        self._help({**visit, "messages": messages, "at": at})

    def quotes(self, messages: list[Message], scale: float) -> str:
        """What Resume quotes from these, by Prism's own code and settings."""
        return self._help({"do": "quotes", "messages": messages, "scale": scale})

    def ask(self, arm: str, body: dict[str, Any]) -> Row:
        """Send one request. Returns what came back and what Prism logged."""
        started = time.perf_counter()
        response = httpx.post(
            f"{self.address}/v1/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {self.keys[arm]}"},
            timeout=1_800,
        )
        seconds = time.perf_counter() - started
        lines = self.new_log_lines()
        if arm != "resume":
            # A summary that came too late for its own chat may be logged by now.
            lines = [x for x in lines if x.get("purpose") != "summary"]
        if self.writer and self.writer.problem:
            raise SystemExit(f"Stopped: {self.writer.problem}")
        return to_row(response.status_code, response.json(), lines, seconds)


def to_row(status: int, reply: dict[str, Any], lines: list[Row], seconds: float) -> Row:
    if status != 200:
        said = (reply.get("error") or {}).get("message", "no reason given")
        return {"problem": f"Prism answered {status}: {said}", "seconds": seconds}
    usage, meta = reply["usage"], reply["prism_metadata"]
    details = usage.get("prompt_tokens_details") or {}
    summaries = [x for x in lines if x.get("purpose") == "summary"]
    chats = [x for x in lines if x.get("purpose", "chat") == "chat"]
    row = {
        "text": reply["choices"][0]["message"].get("content") or "",
        "finish": reply["choices"][0]["finish_reason"],
        "seconds": round(seconds, 2),
        "prompt_tokens": usage["prompt_tokens"],
        "answer_tokens": usage["completion_tokens"],
        "cache_read": details.get("cached_tokens") or 0,
        "cache_written": details.get("cache_write_tokens") or 0,
        "cost_usd": meta.get("cost_usd"),
        "summary_usd": float(sum(x["cost_usd"] or 0 for x in summaries)),
        "summaries_logged": len(summaries),
        "summary_tokens": sum(x["completion_tokens"] or 0 for x in summaries),
        "summary_error": next((x["error"] for x in summaries if x["error"]), None),
        "resume": meta.get("resume"),
        "problem": "",
    }
    if meta["cache_hit"] or meta["provider_used"] != "anthropic":
        row["problem"] = f"answered by {meta['provider_used']}, not Claude"
    elif len(chats) != 1 or chats[0]["prompt_tokens"] != row["prompt_tokens"]:
        row["problem"] = "Prism's log doesn't match its reply"
    elif (row["resume"] or {}).get("applied") is False and row["cost_usd"] is None:
        pass  # a late summary is still being written, so the price isn't final
    elif row["cost_usd"] is None or not math.isclose(
        row["cost_usd"],
        float(chats[0]["cost_usd"] or 0) + row["summary_usd"],
        abs_tol=1e-6,
    ):
        row["problem"] = "the cost in the log doesn't match the reply"
    return row


def why_invalid(arm: str, row: Row, back: Row | None = None) -> str:
    """What didn't happen as planned. `back` is the return, for a later question."""
    if row["problem"]:
        return str(row["problem"])
    resume = row["resume"] or {}
    if arm == "resume" and not row["resume"]:
        return "Prism said nothing about Resume"
    if arm == "resume" and not resume["applied"]:
        why = resume.get("why", "no reason given")
        detail = f" ({row['summary_error']})" if row.get("summary_error") else ""
        return f"Resume wasn't used: {why}{detail}"
    if arm != "resume" and resume.get("applied"):
        return "Resume was used where it should be off"
    if back is None:
        if row["cache_read"]:
            return f"not a cold start: {row['cache_read']} tokens came from the cache"
        if row["cache_written"] < 0.9 * row["prompt_tokens"]:
            return "the prompt wasn't written to the cache"
        if arm == "resume" and not (resume["new_summary"] and row["summaries_logged"]):
            return "no new summary was logged"
        return ""
    if row["finish"] != "stop":
        return f"the answer ended early ({row['finish']})"
    if arm == "resume" and row["summaries_logged"]:
        return "a second summary was written"
    if row["cache_read"] < 0.8 * back["prompt_tokens"]:
        return f"only {row['cache_read']} tokens came from the cache"
    return ""


def start_lab(
    cleanup: ExitStack, live: bool, settings: dict[str, int], budget: float | None
) -> Lab:
    # Imported here so that the tests of this file don't need Docker's packages.
    from check_dropin import start_prism, stop, wait_until_ready
    from testcontainers.core.container import Reaper
    from testcontainers.postgres import PostgresContainer
    from testcontainers.redis import RedisContainer

    from tests.standins import claude
    from tests.standins.server import serve

    postgres = PostgresContainer(
        "postgres:16", username="prism", password="prism", dbname="prism"
    )
    redis = RedisContainer("redis:7-alpine")
    Reaper.get_instance()  # both containers share it, so it has to come first
    with ThreadPoolExecutor() as pool:
        for container in pool.map(lambda c: c.start(), (postgres, redis)):
            cleanup.callback(container.stop)
    db_port = int(postgres.get_exposed_port(5432))
    admin = secrets.token_hex(16)
    env = {
        **os.environ,
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": str(db_port),
        "POSTGRES_USER": "prism",
        "POSTGRES_PASSWORD": "prism",
        "POSTGRES_DB": "prism",
        "REDIS_URL": f"redis://127.0.0.1:{redis.get_exposed_port(6379)}",
        "OLLAMA_BASE_URL": OLLAMA,
        "OPENAI_API_KEY": "",
        "ADMIN_SECRET": admin,
        "OTEL_ENDPOINT": "",
        "RESUME_SUMMARY_MODEL": f"anthropic/{SUMMARY_MODEL}",
        **{name: str(value) for name, value in settings.items()},
    }
    writer = None
    if not live:
        writer = LocalWriter()
        env["ANTHROPIC_API_KEY"] = claude.KEY
        env["ANTHROPIC_BASE_URL"] = cleanup.enter_context(
            serve(claude.create_app(write=writer))
        )
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    log = cleanup.enter_context(tempfile.TemporaryFile())
    process, address = start_prism(env, log)
    cleanup.callback(stop, process)
    try:
        wait_until_ready(address)
    except RuntimeError:
        log.seek(0)
        print(log.read().decode()[-3000:], file=sys.stderr)
        raise

    # Run from an empty folder, so that it never picks up the .env file. The key
    # isn't needed here, only the database.
    folder = cleanup.enter_context(tempfile.TemporaryDirectory())
    helper = subprocess.Popen(
        [sys.executable, "-c", _HELPER],
        cwd=folder,
        env={**env, "PYTHONPATH": str(REPO / "src"), "ANTHROPIC_API_KEY": "not-used"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    cleanup.callback(helper.wait, 15)
    cleanup.callback(helper.terminate)
    assert helper.stdout
    if helper.stdout.readline().strip() != "ready":
        raise RuntimeError("this version of Prism has no Resume to measure")

    with httpx.Client(
        base_url=address, headers={"Authorization": f"Bearer {admin}"}, timeout=30
    ) as client:
        providers = client.get("/admin/providers").json()["providers"]
        if not {p["name"]: p["configured"] for p in providers}["anthropic"]:
            raise SystemExit("No ANTHROPIC_API_KEY. Put one in .env for --live.")
        # One team, so that Prism's own budget is a second stop on spending.
        team = client.post(
            "/admin/teams", json={"name": "measure", "monthly_budget_usd": budget}
        ).json()["id"]
        keys = {}
        for arm in ("none", "full", "resume"):
            key = {
                "team_id": team,
                "rate_limit_rpm": 100_000,
                # Redaction would change both arms, and it isn't what's measured.
                "guardrail_mode": "off",
                "resume_mode": "on_return" if arm == "resume" else "off",
            }
            keys[arm] = client.post("/admin/keys", json=key).json()["key"]
    return Lab(address, db_port, team, keys, helper, writer)


# --- the measurement --------------------------------------------------------------


@dataclass
class Run:
    lab: Lab
    model: str
    rates: Rates
    settings: dict[str, int]
    purse: Purse | None  # None when nothing is really paid
    longest: dict[str, int]
    label: str  # makes a second live run start cold too

    def ask(self, arm: str, case: Case, messages: list[Message], step: str) -> Row:
        longest = self.longest[step]
        rough = case.rough(messages)
        if self.purse:
            summary = 0.0
            if arm == "resume":
                chunk = self.settings["RESUME_CHUNK_TOKENS"]
                # 16,000 is the most Prism lets each part of a summary be.
                summary = summary_cost(rough * self.purse.scale, chunk, 16_000)
            worst = self.purse.worst(rough, longest, self.rates, summary)
            self.purse.check(self.lab.spent(), worst)
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": longest,
            "reasoning_effort": "low",
            **(case.params if arm != "none" else {}),
        }
        row = self.lab.ask(arm, body)
        if self.purse and arm == "full" and "prompt_tokens" in row:
            self.purse.learn(rough, row["prompt_tokens"])
        if (
            self.purse
            and arm == "resume"
            and not (row.get("resume") or {}).get("applied")
        ):
            self.purse.limit -= summary  # it may still be written, and charged
        return row

    def tagged(self, arm: str, case: Case) -> list[Message]:
        tag = hashlib.sha256(f"{self.label}{case.chat['id']}{arm}".encode())
        return case.tagged(tag.hexdigest()[:8])

    def arm(self, arm: str, case: Case, asked: list[dict[str, Any]]) -> dict[str, Any]:
        """Come back to the chat, then ask each question as if it were the next one.

        The return is the chat's own last user message. Claude only stores a prompt
        up to its newest message, so if a question were the return, no other
        question could read the history from the cache.
        """
        messages = self.tagged(arm, case)
        back = self.ask(arm, case, messages[: case.back + 2], "return")
        back["problem"] = why_invalid(arm, back)
        if back["problem"]:
            skipped = {"problem": back["problem"]}
            return {"back": back, "answers": {q["id"]: dict(skipped) for q in asked}}
        answers = {}
        for question in asked:
            row = self.ask(arm, case, [*messages, _asking(question)], "question")
            row["problem"] = why_invalid(arm, row, back)
            answers[question["id"]] = row
        return {"back": back, "answers": answers}

    def chat(self, case: Case, limit: int | None) -> dict[str, Any]:
        asked = case.chat["questions"][:limit]
        alone = {
            q["id"]: self.ask("none", case, [_asking(q)], "question") for q in asked
        }
        full = self.arm("full", case, asked)

        messages = self.tagged("resume", case)
        whole = case.rough(messages[: case.back + 2])
        scale = full["back"].get("prompt_tokens", whole) / whole
        earlier = messages[: case.before + 1]
        self.lab.note_visit(self.model, earlier, round(count(earlier) * scale))
        resumed = self.arm("resume", case, asked)
        cut = cut_from(messages, resumed["back"].get("resume"))
        quoted = self.lab.quotes(messages[:cut], scale) if cut else ""
        return to_result(case, asked, alone, full, resumed, scale, quoted)


def _asking(question: dict[str, Any]) -> Message:
    return {"role": "user", "content": f"{question['ask']}\n\n{INSTRUCTION}"}


def mark(question: dict[str, Any], rows: dict[str, Row]) -> None:
    for row in rows.values():
        given = grading.grade(question, row.get("text", ""))
        held = grading.holds_accepted(question, row.get("text", ""))
        row |= {"passed": given.passed, "why": given.why, "held": held}


def to_result(
    case: Case,
    asked: list[dict[str, Any]],
    alone: dict[str, Row],
    full: dict[str, Any],
    resumed: dict[str, Any],
    scale: float,
    quoted: str,
) -> dict[str, Any]:
    chat = case.chat
    cut = cut_from(case.messages[: case.back + 1], resumed["back"].get("resume"))
    questions = []
    for question in asked:
        name = question["id"]
        rows = {
            "none": alone[name],
            "full": full["answers"][name],
            "resume": resumed["answers"][name],
        }
        mark(question, rows)
        said = case.said_at[name]
        questions.append(
            {
                **{k: question[k] for k in ("id", "kind", "ask", "accept", "reject")},
                # Still there word for word, so it says nothing about the summary.
                "still_visible": cut is not None and any(i >= cut for i in said),
                "said_by": said_by(chat, question),
                "answers": rows,
            }
        )
    turns = sum(m["role"] == "user" for m in chat["messages"])
    earlier = [
        m["content"]
        for m, at in zip(chat["messages"], case.own, strict=True)
        if m["role"] == "user" and len(m["content"]) <= 1_500 and at < (cut or 0)
    ]
    return {
        "id": chat["id"],
        "about": chat["about"],
        "messages": len(case.messages),
        "rough_tokens": case.rough(case.messages),
        "padding_rough_tokens": case.padding,
        "new_tokens": count(case.messages[case.before : case.back + 1]) * scale,
        "turn_tokens": count(chat["messages"]) * scale / turns,
        # The user's real short messages in the old part, and how many were quoted.
        "user_messages": len(earlier),
        "user_messages_quoted": sum(text in quoted for text in earlier),
        "full": full["back"],
        "resume": resumed["back"],
        "questions": questions,
    }


def cut_from(messages: Sequence[Message], resume: dict[str, Any] | None) -> int | None:
    """Which message is the first that Resume kept word for word."""
    if not resume or not resume.get("applied"):
        return None
    left = resume["messages_summarised"]
    for i, message in enumerate(messages):
        if left == 0:
            return i
        left -= message["role"] not in ("system", "developer")
    return len(messages)


def said_by(chat: dict[str, Any], question: dict[str, Any]) -> str:
    """Who gave the answer. Resume quotes the user's own short messages next to the
    summary, so those answers survive more easily."""

    def who(message: Message) -> str:
        if message["role"] == "assistant":
            return "the assistant"
        pasted = message["role"] == "tool" or len(message["content"]) > 1_500
        return "a tool or a pasted text" if pasted else "the user"

    speakers = [who(chat["messages"][i]) for i in question["said_at"]]
    if question["kind"] == "combine" and len(set(speakers)) > 1:
        return "more than one of them"
    # Elsewhere the first entry gave the answer, and later ones repeat it.
    return speakers[0] if speakers else "nobody"


# --- adding it up -----------------------------------------------------------------


def _valid(row: Row) -> bool:
    return not row["problem"]


def guessable(question: dict[str, Any]) -> bool:
    """Right without having seen the chat. "Never" questions can't be: without the
    chat, "that wasn't mentioned" is true and shows nothing."""
    alone = question["answers"]["none"]
    return bool(question["kind"] != "never" and _valid(alone) and alone["passed"])


def pairs(result: dict[str, Any], still_visible: bool = False) -> list[dict[str, Any]]:
    """Every question that counts: both arms valid, and not guessable. Those whose
    answer Resume kept word for word are apart, as they test nothing."""
    return [
        {**question, "chat": chat["id"]}
        for chat in result["chats"]
        for question in chat["questions"]
        if _valid(question["answers"]["full"])
        and _valid(question["answers"]["resume"])
        and not guessable(question)
        and question["still_visible"] == still_visible
    ]


def tally(questions: Iterable[dict[str, Any]]) -> dict[str, int]:
    marks = [
        (q["answers"]["full"]["passed"], q["answers"]["resume"]["passed"])
        for q in questions
    ]
    return {
        "asked": len(marks),
        "full": sum(full for full, _ in marks),
        "resume": sum(resumed for _, resumed in marks),
        "lost": sum(full and not resumed for full, resumed in marks),
        "gained": sum(resumed and not full for full, resumed in marks),
    }


def interval(questions: Sequence[dict[str, Any]]) -> tuple[float, float] | None:
    """95% range for the change in right answers, in percentage points.

    Whole chats are drawn again and again, not single questions, because one bad
    summary can spoil every answer about its chat.
    """
    by_chat: dict[str, list[int]] = {}
    for q in questions:
        change = q["answers"]["resume"]["passed"] - q["answers"]["full"]["passed"]
        by_chat.setdefault(q["chat"], []).append(change)
    groups = list(by_chat.values())
    if len(groups) < 5 or not any(any(g) for g in groups):
        return None
    rng = random.Random(1)
    shares = []
    for _ in range(10_000):
        drawn = [x for g in rng.choices(groups, k=len(groups)) for x in g]
        shares.append(100 * sum(drawn) / len(drawn))
    shares.sort()
    return shares[249], shares[9_749]


def sizes_of(chat: dict[str, Any]) -> Sizes:
    return Sizes(
        whole=chat["full"]["prompt_tokens"],
        new=chat["new_tokens"],
        short=chat["resume"]["prompt_tokens"],
        summary_usd=chat["resume"]["summary_usd"],
        turn=chat["turn_tokens"],
    )


def total_up(result: dict[str, Any]) -> dict[str, Any]:
    """Every number in the tables."""
    everything = [q for chat in result["chats"] for q in chat["questions"]]
    counted = pairs(result)
    kinds = sorted({q["kind"] for q in everything})
    speakers = (
        "the user",
        "the assistant",
        "a tool or a pasted text",
        "more than one of them",
    )
    groups = {
        "all": counted,
        "all but never": [q for q in counted if q["kind"] != "never"],
        **{kind: [q for q in counted if q["kind"] == kind] for kind in kinds},
        **{
            f"said by {who}": [q for q in counted if q["said_by"] == who]
            for who in speakers
        },
    }
    out: dict[str, Any] = {
        "quality": {name: tally(qs) for name, qs in groups.items()},
        "still_visible": tally(pairs(result, still_visible=True)),
        "interval": interval(counted),
        "guessable": [q["id"] for q in everything if guessable(q)],
        "user_messages": sum(c["user_messages"] for c in result["chats"]),
        "user_messages_quoted": sum(c["user_messages_quoted"] for c in result["chats"]),
        "invalid": [
            f"{q['id']} ({arm}): {q['answers'][arm]['problem']}"
            for q in everything
            for arm in ("none", "full", "resume")
            if not _valid(q["answers"][arm])
        ],
        "chats": len(result["chats"]),
        "not_resumed": {
            c["id"]: c["resume"]["problem"]
            for c in result["chats"]
            if not _valid(c["resume"])
        },
    }
    usable = [c for c in result["chats"] if _valid(c["full"]) and _valid(c["resume"])]
    return out | (_total_costs(result, usable) if usable else {})


def _total_costs(result: dict[str, Any], usable: list[dict[str, Any]]) -> Row:
    rates = Rates(**result["about"]["prices"])
    sizes = [sizes_of(chat) for chat in usable]
    mean = statistics.fmean

    def prompt_usd(row: Row) -> float:
        return rates.prompt(
            row["prompt_tokens"], row["cache_read"], row["cache_written"]
        )

    def resumed_usd(chat: dict[str, Any]) -> float:
        return prompt_usd(chat["resume"]) + chat["resume"]["summary_usd"]

    measured = {
        FIVE: mean(prompt_usd(c["full"]) for c in usable),
        RESUME: mean(map(resumed_usd, usable)),
    }
    cost = {}
    for way in WAYS:
        for gap, _ in GAPS:
            worked_out = mean(message_cost(way, s, rates, gap) for s in sizes)
            # The cache is as gone after 30 minutes as after 3 hours, so the
            # measured request is the same one.
            was_measured = way in measured and gap > 5
            basis = "m" if was_measured else "w"
            cost[f"{way}|{gap}"] = {
                "usd": measured[way] if was_measured else worked_out,
                "basis": basis if result["about"]["mode"] == "live" else "e",
                "worked_out_usd": worked_out,
                "with_5_more_usd": mean(with_more(way, s, rates, gap) for s in sizes),
            }
    warm = [
        prompt_usd(q["answers"]["full"])
        for c in usable
        for q in c["questions"]
        if _valid(q["answers"]["full"])
    ]
    answered = [c for c in result["chats"] if "prompt_tokens" in c["resume"]]
    return {
        "chats_with_costs": len(usable),
        "cost": cost,
        "warm_question_usd": mean(warm) if warm else None,
        "answer_usd": {
            arm: mean(rates.answer(c[arm]["answer_tokens"]) for c in usable)
            for arm in ("full", "resume")
        },
        "summary_usd": mean(s.summary_usd for s in sizes),
        "tokens": {
            "whole": mean(s.whole for s in sizes),
            "short": mean(s.short for s in sizes),
        },
        "one_hour_extra_usd": mean(
            s.whole * (rates.write_1h - rates.write) / 1_000_000 for s in sizes
        ),
        # Counts the chats Resume left alone too, so failures aren't hidden.
        "resume_key_usd": mean(map(resumed_usd, answered)),
        "cheaper_from_minutes": {
            way: cheaper_from(way, sizes, rates) for way in WAYS if way != RESUME
        },
        "seconds": {
            "full": [c["full"]["seconds"] for c in usable],
            "resume": [c["resume"]["seconds"] for c in usable],
            "summary": [
                (c["resume"]["resume"].get("waited_ms") or 0) / 1000 for c in usable
            ],
        },
    }


# --- the tables -------------------------------------------------------------------


@dataclass
class Table:
    title: str
    head: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [self.title, "-" * len(self.title)]
        if self.head:
            columns = zip(self.head, *self.rows, strict=True)
            widths = [max(map(len, column)) for column in columns]
            for row in [self.head, ["-" * w for w in widths], *self.rows]:
                cells = [row[0].ljust(widths[0])]
                cells += [c.rjust(w) for c, w in zip(row[1:], widths[1:], strict=True)]
                lines.append("  ".join(cells).rstrip())
        return "\n".join([*lines, *self.notes])

    def markdown(self) -> str:
        def safe(text: str) -> str:
            return text.strip().replace("|", "\\|").replace("\n", " ")

        lines = [f"## {self.title}", ""]
        if self.head:
            rule = ["---", *["---:"] * (len(self.head) - 1)]
            for row in [self.head, rule, *self.rows]:
                lines.append("| " + " | ".join(map(safe, row)) + " |")
            lines.append("")
        for note in self.notes:
            lines.append(f"{'  ' if note.startswith('  ') else ''}- {safe(note)}")
        return "\n".join(lines)


def _usd(value: float) -> str:
    return f"${value:.4f}"


def _share(right: int, asked: int) -> str:
    return f"{right}/{asked} ({100 * right / asked:.0f}%)"


def _gap(minutes: int | None) -> str:
    if minutes is None:
        return "never within 24 hours"
    if minutes <= RESUME_AFTER + 1:
        return f"after {RESUME_AFTER} minutes, as soon as it's used at all"
    return f"after {minutes - 1} minutes ({(minutes - 1) / 60:.1f} hours)"


def _about(result: dict[str, Any]) -> Table:
    about = result["about"]
    padding = [c["padding_rough_tokens"] for c in result["chats"]]
    changed = " with uncommitted changes" if about["uncommitted"] else ""
    settings = (f"{k[7:].lower()} {v:,}" for k, v in about["settings"].items())
    filled = (
        f"Filler was added to the old part: {min(padding):,} to {max(padding):,} "
        "rough tokens a chat."
        + (" It's talk from the other chats, then JSON logs." * about.get("mixed", 0))
    )
    notes = [
        f"{about['date']}, {about['mode']} run, commit {about['commit']}{changed}",
        f"{len(result['chats'])} of {about['chats_planned']} chats. Answers: "
        f"{about['model']}. Summaries: {about['summary_model']}.",
        f"Resume settings: {', '.join(settings)}"
        + ("" if about["settings"] == PRISM_DEFAULTS else ". Not Prism's defaults."),
        filled if any(padding) else "No filler was added.",
    ]
    if about["mode"] == "local":
        notes += [
            f"NOT CLAUDE. A small local model ({about['local_model']}) wrote both the "
            "answers and the summaries. The right and wrong answers describe that "
            "model, which also makes things up when it summarises. They say little "
            "about Claude.",
            "Costs are estimates: a stand-in's token counts (characters / 4) at "
            "Claude's list prices. Times are for a small model on a laptop.",
        ]
    if about["stopped"]:
        notes.append(f"STOPPED EARLY: {about['stopped']}")
    return Table("Resume compared with ordinary caching", notes=notes)


def _quality(result: dict[str, Any], totals: dict[str, Any]) -> list[Table]:
    rows = [
        [
            name,
            _share(t["full"], t["asked"]),
            _share(t["resume"], t["asked"]),
            str(t["lost"]),
            str(t["gained"]),
        ]
        for name, t in totals["quality"].items()
        if t["asked"]
    ]
    overall = totals["quality"]["all"]
    asked, differ = overall["asked"], overall["lost"] + overall["gained"]
    notes = [
        f"The difference rests on {differ} of {asked} questions.",
        "Lost: right with the full history, wrong with Resume. Gained: the reverse.",
    ]
    if asked and (between := totals["interval"]):
        change = 100 * (overall["resume"] - overall["full"]) / asked
        notes.append(
            f"Change with Resume: {change:+.1f} points, 95% range {between[0]:+.1f} "
            f"to {between[1]:+.1f} (whole chats redrawn 10,000 times)."
        )
    elif asked and not differ:
        notes.append(
            "No question differed. A real loss of up to about "
            f"{min(300 / asked, 100):.0f}% could still be missed (three divided by "
            "the number of questions)."
        )
    else:
        notes.append("Too few chats for a meaningful range.")
    notes.append(
        f"Next to the summary, Resume quoted {totals['user_messages_quoted']} of the "
        f"user's {totals['user_messages']} real short messages from the old part word "
        "for word. That helps the questions the user answered."
    )
    if (kept := totals["still_visible"])["asked"]:
        notes.append(
            f"Not counted above: {kept['asked']} questions whose answer was still in "
            f"the recent messages. Right: {kept['full']} with the full history, "
            f"{kept['resume']} with Resume."
        )
    if totals["guessable"]:
        dropped = ", ".join(totals["guessable"])
        notes.append(f"Dropped, as they're answered right without the chat: {dropped}")
    if invalid := totals["invalid"]:
        notes.append(f"Left out, as they didn't run as planned: {len(invalid)}")
        notes += [f"  {line}" for line in invalid[:20]]
    head = ["", "Full history", "Resume", "Lost", "Gained"]
    return [
        Table("A. Right answers", head, rows, notes),
        Table("Lost with Resume", notes=_differences(result, "full", "resume")),
        Table("Gained with Resume", notes=_differences(result, "resume", "full")),
        Table(
            "Worth a look: marked wrong, but the right value is in there",
            notes=_doubtful(result),
        ),
    ]


ARMS = {"full": "Full history", "resume": "Resume", "none": "No chat"}


def _doubtful(result: dict[str, Any]) -> list[str]:
    """The rules may be too strict for these, so a person should read them."""
    lines = []
    for arm, name in ARMS.items():
        found = [
            (q["id"], q["answers"][arm])
            for chat in result["chats"]
            for q in chat["questions"]
            if _valid(q["answers"][arm])
            and q["answers"][arm]["held"]
            and not q["answers"][arm]["passed"]
        ]
        lines.append(f"{name}: {len(found) or 'none'}")
        for name_of, row in found:
            lines.append(f"  {name_of}: {' '.join(row['text'].split())}")
            lines.append(f"    Marked wrong: {row['why']}")
    return lines


def _differences(result: dict[str, Any], right: str, wrong: str) -> list[str]:
    lines = []
    for q in pairs(result):
        answers = q["answers"]
        if answers[right]["passed"] and not answers[wrong]["passed"]:
            lines += [
                f"{q['id']} ({q['kind']}): {q['ask']}",
                f"  Full history: {' '.join(answers['full']['text'].split())}",
                f"  Resume: {' '.join(answers['resume']['text'].split())}",
                f"  Marked wrong: {answers[wrong]['why']}",
            ]
    return lines or ["None."]


def _costs(result: dict[str, Any], totals: dict[str, Any]) -> list[Table]:
    live = result["about"]["mode"] == "live"
    cost, tokens = totals["cost"], totals["tokens"]
    answers, breaks = totals["answer_usd"], totals["cheaper_from_minutes"]

    def cells(way: str) -> list[str]:
        found = [cost[f"{way}|{gap}"] for gap, _ in GAPS]
        return [f"{_usd(c['usd'])} {c['basis']}" for c in found]

    def more(way: str) -> list[str]:
        found = [cost[f"{way}|{gap}"]["with_5_more_usd"] for gap, _ in GAPS]
        return [_usd(usd) + (" w" if live else " e") for usd in found]

    notes = [
        "m = measured, w = worked out from the measured sizes and the price list."
        if live
        else "e = estimate. Every cost here comes from a stand-in's token counts "
        "(characters / 4) and Claude's list prices.",
        f"Average of {totals['chats_with_costs']} chats: {tokens['whole']:,.0f} "
        f"tokens in full, {tokens['short']:,.0f} through Resume.",
        "Not included: the answer itself, about the same in every row. It came to "
        f"{_usd(answers['full'])} with the full history and "
        f"{_usd(answers['resume'])} with Resume.",
        f"Resume includes writing the summary, {_usd(totals['summary_usd'])}. "
        "For the first 6 minutes it leaves a chat alone, so it costs what "
        "ordinary caching does.",
        "The 1-hour cache costs twice the input price to write, and each new turn "
        "is written at that price. By now it had already cost "
        f"{_usd(totals['one_hour_extra_usd'])} more than the 5-minute one.",
        "Keep-alive reads the whole prompt every 4 minutes (every 55 for the 1-hour "
        "cache), whether or not anyone comes back. The first column is a message "
        "after 3 minutes, before the first of those reads.",
        f"The 1-hour price is 2x input, from {CACHING_DOCS}",
    ]
    if totals["warm_question_usd"]:
        notes.append(
            "Check on the first column: a question asked while the cache was warm "
            f"came to {_usd(totals['warm_question_usd'])}."
        )
    if left_alone := totals["not_resumed"]:
        notes.append(
            f"Resume wasn't used for {len(left_alone)} of {totals['chats']} chats, "
            "which aren't in this table. Counting them, a key with Resume on paid "
            f"{_usd(totals['resume_key_usd'])} on average:"
        )
        notes += [f"  {k}: {v}" for k, v in left_alone.items()]
    head = ["", *(name for _, name in GAPS)]
    return [
        Table(
            "B. What the next message costs, with everything paid during the gap",
            head,
            [[way, *cells(way)] for way in WAYS],
            notes,
        ),
        Table(
            "When Resume costs less",
            notes=[f"Than '{way}': {_gap(breaks[way])}" for way in WAYS[:-1]],
        ),
        Table(
            "C. That message and 5 more, sent soon after each other",
            head,
            [[way, *more(way)] for way in WAYS],
            [
                ("Worked out from the measured sizes" if live else "Estimates, as in B")
                + ". Answers not included."
            ],
        ),
    ]


def _waiting(result: dict[str, Any], totals: dict[str, Any]) -> Table:
    seconds = totals["seconds"]
    names = {
        "full": "Full history, whole reply",
        "resume": "Resume, whole reply",
        "summary": "  of which the summary",
    }
    rows = [
        [name, f"{statistics.median(seconds[k]):.1f} s", f"{max(seconds[k]):.1f} s"]
        for k, name in names.items()
    ]
    limit = PRISM_DEFAULTS["RESUME_WAIT_S"]
    late = sum(s > limit for s in seconds["summary"])
    notes = [
        "From sending the message to having all of the reply.",
        f"{late} of {len(seconds['summary'])} summaries took over {limit} seconds, "
        "where Prism normally stops waiting and sends everything.",
    ]
    if result["about"]["mode"] == "local":
        notes.append("These times are for a small model on a laptop, not for Claude.")
    return Table("D. Waiting, on coming back", ["", "Median", "Worst"], rows, notes)


def _as_estimates(text: str) -> str:
    return re.sub(r"(\$\d+\.\d{4})(?! e\b)", r"\1 e", text)


def report(result: dict[str, Any]) -> list[Table]:
    totals = result["totals"] = total_up(result)
    tables = [_about(result), *_quality(result, totals)]
    if "cost" in totals:
        tables += [*_costs(result, totals), _waiting(result, totals)]
    else:
        why = [f"{k}: {v}" for k, v in totals["not_resumed"].items()]
        note = ["No chat ran as planned, so there's nothing to compare.", *why]
        tables.append(Table("B to D. Costs and waiting", notes=note))
    if result["about"]["mode"] == "local":
        # Any of these may be copied somewhere on its own.
        for table in tables:
            table.title += " (local stand-in, not Claude)"
            table.notes = [_as_estimates(note) for note in table.notes]
    return tables


def save(result: dict[str, Any], path: Path) -> None:
    """The result, and the tables next to it."""
    text = "\n\n".join(table.markdown() for table in report(result))
    data = json.dumps(result, indent=1, ensure_ascii=False)
    # Error messages could hold a path with somebody's name in it.
    home = str(Path.home())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data.replace(home, "~") + "\n")
    text = f"# Resume: results\n\n{text}\n"
    path.with_suffix(".md").write_text(text.replace(home, "~"))


def show(result: dict[str, Any]) -> None:
    print("\n\n".join(table.text() for table in report(result)))


# --- running it -------------------------------------------------------------------


def _git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
    return done.stdout.strip()


def describe_run(
    args: argparse.Namespace, rates: Rates, settings: dict[str, int], planned: int
) -> dict[str, Any]:
    versions = {"python": platform.python_version()}
    versions |= {name: version(name) for name in ("prism", "anthropic", "fastapi")}
    about: dict[str, Any] = {
        "mode": "live" if args.live else "local",
        "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "uncommitted": bool(_git("status", "--porcelain")),
        "model": args.model,
        "summary_model": SUMMARY_MODEL,
        "prices": dict(rates.__dict__),
        "one_hour_price_from": CACHING_DOCS,
        "settings": settings,
        "instruction": INSTRUCTION,
        "effort": "low",
        "away_hours": AWAY.total_seconds() / 3600,
        "guardrails": "off",
        "pad_tokens": args.pad_tokens,
        "mixed": args.mixed,
        "chats_planned": planned,
        "max_usd": args.max_usd if args.live else None,
        "stopped": "",
        "versions": versions,
    }
    if not args.live:
        about |= {"local_model": LOCAL_MODEL, "local_context": LOCAL_CONTEXT}
        about["local_options"] = LOCAL_OPTIONS
        versions["ollama"] = httpx.get(f"{OLLAMA}/api/version").json()["version"]
    return about


def check_ollama() -> None:
    try:
        models = httpx.get(f"{OLLAMA}/api/tags").json()["models"]
    except httpx.HTTPError:
        raise SystemExit(
            f"Ollama isn't running at {OLLAMA}. Start it with: ollama serve"
        ) from None
    if LOCAL_MODEL not in {m["name"] for m in models}:
        raise SystemExit(f"Get the model with: ollama pull {LOCAL_MODEL}")


def tell(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def results_file(mode: str) -> Path:
    """Named after the day. A second run that day gets a number."""
    folder, day = HERE / "results", date.today().isoformat()
    names: Iterator[str] = (
        f"{day}-{mode}{f'-{n}' if n > 1 else ''}.json" for n in range(1, 1000)
    )
    return next(folder / name for name in names if not (folder / name).exists())


def explain_estimate(
    cases: list[Case], rates: Rates, args: argparse.Namespace, settings: dict[str, int]
) -> float:
    each = [
        estimate(c, rates, settings, len(c.chat["questions"][: args.questions]))
        for c in cases
    ]
    fits, running = 0, 0.0
    for cost in each:
        running += cost
        fits += running <= args.max_usd
    size = statistics.fmean(c.rough(c.messages) for c in cases) * TOKENS_PER_ROUGH
    tell(
        f"Estimate for a live run: ${running:.2f} for {len(cases)} chats of about "
        f"{size:,.0f} tokens on {args.model}. ${args.max_usd:.2f} is allowed, enough "
        f"for about {fits}. It assumes {TOKENS_PER_ROUGH} tokens for every 4 "
        "characters, and short answers."
    )
    return running


def measure(
    args: argparse.Namespace,
    cases: list[Case],
    rates: Rates,
    settings: dict[str, int],
    path: Path,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "about": describe_run(args, rates, settings, len(cases)),
        "chats": [],
    }
    purse = Purse(args.max_usd) if args.live else None
    longest = MAX_ANSWER if args.live else MAX_ANSWER_LOCAL
    with ExitStack() as cleanup:
        tell("Starting Postgres, Redis and Prism")
        lab = start_lab(cleanup, args.live, settings, args.max_usd if purse else None)
        label = secrets.token_hex(4) if args.live else ""
        run = Run(lab, args.model, rates, settings, purse, longest, label)
        started = time.perf_counter()
        for n, case in enumerate(cases, 1):
            try:
                chat = run.chat(case, args.questions)
            except OutOfMoney as exc:
                result["about"]["stopped"] = str(exc)
                tell(f"Stopped: {exc}")
                break
            result["chats"].append(chat)
            save(result, path)  # so that a crash doesn't lose what's been paid for
            passed = (time.perf_counter() - started) / 60
            note = chat["resume"]["problem"] or "as planned"
            tell(
                f"{n}/{len(cases)} {case.chat['id']}: {note}. {passed:.1f} min so "
                f"far, about {passed / n * (len(cases) - n):.0f} to go"
            )
        result["about"]["cost_usd"] = lab.spent()
        result["about"]["minutes"] = round((time.perf_counter() - started) / 60, 1)
    return result


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure Resume.")
    add = parser.add_argument
    add("--live", action="store_true", help="use the real Claude API, for money")
    add("--estimate", action="store_true", help="only say what --live would cost")
    add("--max-usd", type=float, default=5.0, help="stop before this (at most 8)")
    add("--model", default="claude-opus-5-6")
    add("--chats", help="how many, or which: 3 or 01,07")
    add("--questions", type=int, help="ask only the first few about each chat")
    add("--pad-tokens", type=int, help="filler per chat. Default: up to a set length")
    add("--mixed", action="store_true", help="fill with talk and then JSON logs")
    add("--only-local-check", action="store_true", help="two chats, as a quick test")
    add("--redo-report", type=Path, metavar="FILE", help="mark a saved result again")
    add("--example", action="store_true", help="the sums for one very long chat")
    args = parser.parse_args(argv)
    if not 0 < args.max_usd <= HARD_LIMIT_USD:
        parser.error(f"--max-usd has to be above 0 and at most {HARD_LIMIT_USD:.0f}")
    if args.pad_tokens is not None and args.pad_tokens < 0:
        parser.error("--pad-tokens can't be negative")
    if args.mixed and not args.pad_tokens:
        parser.error("--mixed needs --pad-tokens, for how much")
    if args.questions is not None and args.questions < 1:
        parser.error("--questions has to be at least 1")
    if args.only_local_check:
        if args.live:
            parser.error("--only-local-check is never live")
        args.chats = args.chats or "2"
    return args


def main() -> int:
    args = parse()
    if args.example:
        print(worked_example().text())
        return 0
    if args.redo_report:
        result = json.loads(args.redo_report.read_text())
        # Marked again, so a corrected rule applies to every answer alike.
        for chat in result["chats"]:
            for question in chat["questions"]:
                mark(question, question["answers"])
        save(result, args.redo_report)
        show(result)
        return 0

    rates = rates_for(args.model)
    claude = args.live or args.estimate
    settings = SHORT_LIVE if claude else SHORT_LOCAL
    if (args.pad_tokens or 0) >= LONG_PADDING:
        settings = PRISM_DEFAULTS
    fill_to = FILL_LIVE if claude else FILL_LOCAL
    cases = prepare(load_chats(args.chats), args.pad_tokens, fill_to, args.mixed)
    if claude:
        explain_estimate(cases, rates, args, settings)
    if args.estimate:
        return 0
    if not args.live:
        check_ollama()
    path = results_file("live" if args.live else "local")
    if args.only_local_check:
        path = Path(tempfile.mkdtemp()) / "local-check.json"
    result = measure(args, cases, rates, settings, path)
    if not result["chats"]:
        tell("Nothing was measured.")
        return 1
    save(result, path)
    show(result)
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path
    tell(f"\nSaved to {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
