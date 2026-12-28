"""What happens to a stored summary when the shorter chat gets no answer."""

import json
import uuid
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from prism.config import settings
from prism.core import chats, resume
from prism.core.accounting import cost_of
from prism.core.router import PROVIDERS, Route
from prism.db.models import ApiKey, ChatSummary
from prism.providers.base import ChatResult, Message, ProviderError, Usage
from tests.conftest import NewKey
from tests.integration.test_resume import (
    ADDRESS,
    HAIKU,
    OPUS,
    Place,
    _chain,
    _key_id,
    _logs,
    _long_chat,
    _text,
    _user,
    place,
)
from tests.standins import claude

__all__ = ["place"]  # a fixture, so pytest is what uses it

pytestmark = pytest.mark.integration
SONNET = "claude-sonnet-5-6"
STREAMED = pytest.mark.parametrize("stream", [False, True])


async def _post(
    place: Place,
    key: str,
    chat: list[Message],
    headers: dict[str, str] | None = None,
    **body: Any,
) -> httpx.Response:
    return await place.client.post(
        ADDRESS,
        # Ollama can't take this field, so Prism never calls it.
        json={"messages": chat, "parallel_tool_calls": False, **body},
        headers={"Authorization": f"Bearer {key}", **(headers or {})},
    )


async def _go_on(
    place: Place, key: str, chat: list[Message], **body: Any
) -> dict[str, Any]:
    """Get an answer, then add it and one more message. Returns the metadata."""
    response = await _post(place, key, chat, **body)
    assert response.status_code == 200, response.text
    chat += [
        {"role": "assistant", "content": "Fine."},
        _user(f"And then? {uuid.uuid4().hex}"),
    ]
    if not body["stream"]:
        return dict(response.json()["prism_metadata"])
    events = [x[6:] for x in response.text.split("\n\n") if x.startswith("data: ")]
    return dict(json.loads(events[-2])["prism_metadata"])


async def _shortened(place: Place, key: str, **body: Any) -> list[Message]:
    """A chat that came back after three hours and is warm again."""
    chat = _long_chat()
    await _go_on(place, key, chat, **body)
    place.wait(hours=3)
    assert (await _go_on(place, key, chat, **body))["resume"]["applied"] is True
    place.wait(minutes=1)
    return chat


def _is_short(body: dict[str, Any]) -> bool:
    return resume.SUMMARY_OPENING in _text(body)


def _claude_fails(
    patch: pytest.MonkeyPatch, status_for: Callable[[dict[str, Any]], int | None]
) -> None:
    """Make the stand-in turn some requests down. None lets one through."""
    check = claude._check

    def picky(body: dict[str, Any]) -> None:
        if status := status_for(body):
            raise claude.Rejected(status, "Asked for by the test")
        check(body)

    patch.setattr(claude, "_check", picky)


async def _state(db: AsyncSession, key: str) -> str | None:
    team = select(ApiKey.team_id).where(ApiKey.id == await _key_id(db, key))
    found: str | None = await db.scalar(
        select(ChatSummary.state).where(ChatSummary.team_id == team.scalar_subquery())
    )
    return found


@STREAMED
@pytest.mark.parametrize("outage", [False, True])
async def test_a_brief_outage_does_not_turn_resume_off(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    outage: bool,
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("ollama", "llama3.2:3b"))
    body = {"model": model, "stream": stream}
    key = await new_key(resume_mode="on_return")
    chat = await _shortened(place, key, **body)
    if outage:
        asked = len(place.sent())
        with monkeypatch.context() as patch:
            busy = [529]  # only the first request
            _claude_fails(patch, lambda _: busy.pop() if busy else None)
            response = await _post(place, key, chat, **body)
        assert response.status_code == 503, response.text
        assert len(place.sent()) == asked + 1

    # The next messages, and two more long breaks.
    for hours in (0, 0, 3, 3):
        place.wait(hours=hours, minutes=1)
        meta = await _go_on(place, key, chat, **body)
        assert meta["resume"]["applied"] is True
        assert meta["resume"]["new_summary"] is False
    assert all(_is_short(sent) for sent in place.sent()[1:])
    assert len(place.sent(HAIKU)) == 1
    assert await _state(db, key) == "in use"


@STREAMED
async def test_an_outage_gives_the_same_error_as_without_resume(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("ollama", "llama3.2:3b"))
    body = {"model": model, "stream": stream}
    key = await new_key(resume_mode="on_return")
    chat = await _shortened(place, key, **body)
    errors = []
    for headers in ({}, {"X-Prism-Resume": "off"}):
        with monkeypatch.context() as patch:
            busy = [529]
            _claude_fails(patch, lambda _: busy.pop() if busy else None)
            response = await _post(place, key, chat, headers, **body)
        assert response.status_code == 503, response.text
        errors.append(response.json())
    assert errors[0] == errors[1]


@STREAMED
async def test_a_refusal_by_the_one_that_then_takes_it_all_is_remembered(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("ollama", "llama3.2:3b"))
    body = {"model": model, "stream": stream}
    key = await new_key(resume_mode="on_return")
    chat = await _shortened(place, key, **body)
    _claude_fails(monkeypatch, lambda sent: 400 if _is_short(sent) else None)
    did = (await _go_on(place, key, chat, **body))["resume"]
    assert did == {"applied": False, "why": "the provider refused the shorter chat"}
    assert await _state(db, key) == "refused"


@STREAMED
async def test_a_summary_stays_usable_if_another_model_took_the_whole_chat(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("anthropic", SONNET))
    body = {"model": model, "stream": stream}
    key = await new_key(resume_mode="ahead")
    chat = await _shortened(place, key, **body)

    def status_for(sent: dict[str, Any]) -> int | None:
        if sent["model"] == OPUS:
            return 400 if _is_short(sent) else 529
        return 529 if _is_short(sent) else None

    with monkeypatch.context() as patch:
        _claude_fails(patch, status_for)
        meta = await _go_on(place, key, chat, **body)
    assert meta["model"] == SONNET
    assert not _is_short(place.sent(SONNET)[-1])
    assert meta["resume"] == {
        "applied": False,
        "why": "the shorter chat failed, so another model got all of it",
    }
    assert (await _logs(db, key))[-1].resume == meta["resume"]
    assert await _state(db, key) == "in use"
    # There's a summary already, so none gets written ahead from the whole chat.
    assert chats._waiting == {}

    place.wait(minutes=1)
    meta = await _go_on(place, key, chat, **body)
    assert (meta["model"], meta["resume"]["applied"]) == (OPUS, True)
    assert len(place.sent(HAIKU)) == 1


async def test_a_paid_attempt_that_timed_out_on_the_shorter_chat_is_counted(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("anthropic", SONNET))
    body = {"model": model, "stream": False}
    key = await new_key(resume_mode="on_return")
    chat = await _shortened(place, key, **body)
    provider = PROVIDERS["anthropic"]
    ask = provider.chat

    async def picky(messages: list[Message], name: str, /, **params: Any) -> ChatResult:
        if not _is_short({"messages": messages}):
            return await ask(messages, name, **params)
        if name == OPUS:
            raise ProviderError("refused the request: no", rejected=True)
        raise ProviderError("took too long to answer", abandoned=True)

    monkeypatch.setattr(provider, "chat", picky)
    meta = await _go_on(place, key, chat, **body)
    assert meta["cost_note"] == "includes an estimate for an attempt that timed out"
    log = (await _logs(db, key))[-1]
    usage = Usage(
        log.prompt_tokens or 0,
        log.completion_tokens or 0,
        log.cache_read_tokens or 0,
        log.cache_write_tokens or 0,
    )
    answer = cost_of(Route("anthropic", OPUS), usage)
    assert log.cost_usd and answer and log.cost_usd > answer


@pytest.mark.parametrize("status", [529, 429, 400])
async def test_trouble_with_a_summary_in_parts_is_not_held_against_the_chat(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    # One part fails and the others are stopped, which may still be charged.
    monkeypatch.setattr(settings, "resume_chunk_tokens", 4_000)
    trouble = True
    _claude_fails(
        monkeypatch, lambda sent: status if trouble and sent["model"] == HAIKU else None
    )
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    body: dict[str, Any] = {"model": OPUS, "stream": False}
    await _go_on(place, key, chat, **body)
    for _ in range(3):
        place.wait(hours=3)
        did = (await _go_on(place, key, chat, **body))["resume"]
        assert (did["applied"], did["why"]) == (False, "the summary failed")
    trouble = False
    asked = len(place.sent(HAIKU))
    place.wait(hours=3)
    did = (await _go_on(place, key, chat, **body))["resume"]
    assert did["applied"] is True and did["new_summary"] is True
    assert len(place.sent(HAIKU)) - asked > 1  # it really was in parts
