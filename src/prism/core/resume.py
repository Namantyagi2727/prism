"""Works out how to shorten a long chat, and whether that's worth paying for.

Nothing here calls a provider or the database, and the same input always gives
the same output. A provider's cache only matches a prompt that hasn't changed.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import accumulate
from math import ceil
from typing import Any

from prism.core.accounting import cost_of
from prism.core.router import Route
from prism.core.summary import PROMPT_TOKENS, SUMMARY_TOKENS, piece_room, text_of
from prism.core.tokens import count
from prism.providers.base import Message, Usage

# How an earlier summary is recognised, so changing it affects stored chats.
SUMMARY_OPENING = "[Summary of the earlier part of this conversation]"
_SUMMARY = (
    SUMMARY_OPENING
    + """
This was written automatically to keep the conversation short. It's background, \
not a new request. The messages after it are word for word. If you need something \
from the earlier part that isn't here, say so rather than guess.

{summary}

[End of the summary]"""
)
_QUOTES = "The user's own earlier messages, word for word, oldest first. Long ones \
and the oldest may be missing."
_BETWEEN_QUOTES = "\n---\n"
_LONGEST_QUOTE = 1_500  # characters. Anything longer is probably a pasted file.
QUOTE_TOKENS = 4_000  # what compare() allows for quotes unless told otherwise

_SYSTEM = ("system", "developer")
_ROLES = (*_SYSTEM, "user", "assistant", "tool")
_KNOWN_KEYS = ("role", "content", "tool_calls")
_WORTH_IT = Decimal("0.7")  # of what sending everything costs, at most


@dataclass(frozen=True)
class Choice:
    worth_it: bool
    full: Decimal | None  # sending everything
    short: Decimal | None  # writing the summary and sending the shorter chat


# --- finding a chat again -----------------------------------------------------


def fingerprints(team_id: str, model: str, messages: Sequence[Message]) -> list[str]:
    """One for every prefix: [i] covers the first i messages.

    Each is made from the one before, whose length is fixed, so there's only one
    way to read what went in.
    """
    latest = sha256(_canonical([team_id, model]))
    found = [latest.hexdigest()]
    for message in messages:
        latest = sha256(latest.digest() + _canonical(message))
        found.append(latest.hexdigest())
    return found


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def was_cached(
    before: Sequence[Message], params: Mapping[str, Any], *, read: int, scale: float
) -> bool:
    """Whether a cache read of `read` tokens reached this chat's own messages.

    `before` is the chat's last prompt. The system prompt and tools have a cache
    entry of their own, which any other chat with the same ones keeps warm, so
    reading those says nothing about this chat.
    """
    whole = count(before, params) * scale
    shared = count(before[: opening(before)], params) * scale
    # The provider counted the whole prompt last time, but the shared part is an
    # estimate, so it gets plenty of room. If that leaves too little to tell, the
    # chat has hardly any old part to save on either.
    return read > 0 and read >= whole * 0.85 and read >= shared * 1.6


# --- where to cut -------------------------------------------------------------


def opening(messages: Sequence[Message]) -> int:
    """How many system messages the chat starts with."""
    return next(
        (i for i, m in enumerate(messages) if m["role"] not in _SYSTEM), len(messages)
    )


def find_cut(
    messages: Sequence[Message], *, keep_tokens: int, scale: float, after: int = 0
) -> int | None:
    """Where the part to keep word for word starts, or None if nothing before it
    needs a summary. `after` is the cut already in use."""
    start = max(opening(messages), after)
    cuts = [i for i in _safe_cuts(messages) if i >= start]
    if not cuts:
        return None
    # Four copies counted together give characters, so nothing is rounded away.
    sizes = [count([m] * 4) for m in reversed(messages)]
    tokens = [n / 4 * scale for n in accumulate(sizes)][::-1]
    fitting = [i for i in cuts if tokens[i] <= keep_tokens]
    cut = fitting[0] if fitting else cuts[-1]
    if all(m["role"] in _SYSTEM for m in messages[start:cut]):
        return None
    # It reads better from a user message, but not at the price of most of what
    # would fit: a long run of tool calls can go on for ages without one.
    whole_turns = (
        i
        for i in fitting
        if messages[i]["role"] == "user" and tokens[i] >= tokens[cut] / 2
    )
    return next(whole_turns, cut)


def last_asked(messages: Sequence[Message]) -> int:
    """Where the user's latest message starts, or the first of several in a row.
    It's what the reply is about, so no summary may cover it. -1 if there's none."""
    at = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    while at > 0 and messages[at - 1]["role"] == "user":
        at -= 1
    return at


def _safe_cuts(messages: Sequence[Message]) -> list[int]:
    """Places before a user or assistant message where every tool call has its
    result, up to what the user asked last."""
    cuts: list[int] = []
    waiting: set[str] = set()
    for i, message in enumerate(messages):
        if message["role"] in ("user", "assistant") and not waiting:
            cuts.append(i)
        waiting.update(str(c.get("id")) for c in message.get("tool_calls") or [])
        waiting.discard(str(message.get("tool_call_id")))
    asked = last_asked(messages)
    return [i for i in cuts if i <= asked]


def can_summarise(messages: Sequence[Message]) -> bool:
    """Whether it's all text and tool calls. Images and files would be lost."""
    return all(_only_text(message) for message in messages)


def _only_text(message: Message) -> bool:
    if message.get("role") not in _ROLES:
        return False
    # Other keys can hold audio, images or an old-style function call.
    extra = (v for k, v in message.items() if k not in _KNOWN_KEYS)
    if any(v and isinstance(v, dict | list) for v in extra):
        return False
    content = message.get("content")
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict)
        and part.get("type") in ("text", "refusal")
        and isinstance(part.get(part["type"]), str)
        for part in content
    )


# --- the shorter chat ---------------------------------------------------------


def shorten(messages: Sequence[Message], cut: int, summary: str) -> list[Message]:
    """System messages, the summary, then everything from the cut unchanged.

    The summary goes in as the user. It's made from chat text, so it mustn't
    speak with the app's authority.
    """
    system = [m for m in messages[:cut] if m["role"] in _SYSTEM]
    note = {"role": "user", "content": _SUMMARY.replace("{summary}", summary)}
    return [*system, note, *messages[cut:]]


def quotes(messages: Sequence[Message], *, budget_tokens: int, scale: float) -> str:
    """The user's own messages, the newest that fit, in the order they were sent."""
    room = budget_tokens / scale * 4 - len(_QUOTES) - 2
    kept: list[str] = []
    for message in reversed(messages):
        text = text_of(message) if message["role"] == "user" else ""
        if (
            not text.strip()
            or len(text) > _LONGEST_QUOTE
            or text.startswith(SUMMARY_OPENING)
        ):
            continue
        room -= len(text) + len(_BETWEEN_QUOTES)
        if room < 0:
            break
        kept.append(text)
    return f"{_QUOTES}\n\n{_BETWEEN_QUOTES.join(reversed(kept))}" if kept else ""


# --- what it costs ------------------------------------------------------------


def prompt_cost(route: Route, tokens: int, *, cached: int = 0) -> Decimal | None:
    """Reading a prompt: `cached` tokens from the cache, the rest written to it."""
    return cost_of(route, Usage(tokens, 0, cached, tokens - cached))


def compare(
    route: Route,
    summary_route: Route,
    *,
    full_tokens: int,
    old_tokens: int,
    chunk_tokens: int,
    quote_tokens: int = QUOTE_TOKENS,
) -> Choice:
    """Price both ways of answering once the cache has gone. All in real tokens."""
    full = prompt_cost(route, full_tokens)
    kept = full_tokens - old_tokens + SUMMARY_TOKENS + quote_tokens
    costs = [prompt_cost(route, kept)]
    # Each part on its own, as some models charge more for a long prompt.
    room = piece_room(chunk_tokens)
    written = ceil(SUMMARY_TOKENS * room / max(old_tokens, room))
    for left in range(old_tokens, 0, -room):
        read = min(left, room) + PROMPT_TOKENS
        costs.append(cost_of(summary_route, Usage(read, written, 0, read)))
    known = [cost for cost in costs if cost is not None]
    short = sum(known, Decimal(0)) if len(known) == len(costs) else None
    worth_it = bool(full and short is not None and short <= full * _WORTH_IT)
    return Choice(worth_it, full, short)
