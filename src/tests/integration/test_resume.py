"""A long chat that comes back after a break, from the app's side.

Claude is the local stand-in, which keeps its own prompt cache. Both it and
Prism go by the same clock, so a test can let three hours pass.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import func, literal, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from prism import main
from prism.config import settings
from prism.core import chats, resume
from prism.core.circuit_breaker import circuit_breaker
from prism.core.router import PROVIDERS
from prism.core.security import hash_key
from prism.core.summary import Summary, SummaryFailed
from prism.db.models import (
    ApiKey,
    ChatSummary,
    ChatVisit,
    ModelRoute,
    RequestLog,
    TeamSpend,
)
from prism.db.session import AsyncSessionLocal
from prism.providers.anthropic_provider import AnthropicProvider
from prism.providers.base import ChatResult, Message, ProviderError, Usage
from tests.conftest import ADMIN_HEADERS, NewKey
from tests.standins import claude
from tests.standins.server import serve

pytestmark = pytest.mark.integration
OPUS, HAIKU = "claude-opus-5-6", "claude-haiku-5-5"
ADDRESS = "/v1/chat/completions"


class Place:
    """Prism, the stand-in behind it and the clock on the wall."""

    def __init__(self, client: AsyncClient) -> None:
        self.client = client
        self.now = datetime.now(UTC)
        self.claude = claude.create_app(clock=lambda: self.now.timestamp())

    def wait(self, **time: float) -> None:
        self.now += timedelta(**time)

    async def ask(
        self,
        key: str,
        messages: list[Message],
        headers: dict[str, str] | None = None,
        **body: Any,
    ) -> dict[str, Any]:
        response = await self.client.post(
            ADDRESS,
            json={"model": OPUS, "messages": messages, **body},
            headers={"Authorization": f"Bearer {key}", **(headers or {})},
        )
        assert response.status_code == 200, response.text
        return dict(response.json())

    def sent(self, model: str = OPUS) -> list[dict[str, Any]]:
        return [r for r in self.claude.state.requests if r["model"] == model]


@pytest.fixture
async def place(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Place]:
    here = Place(client)
    monkeypatch.setattr(chats, "_now", lambda: here.now)
    monkeypatch.setattr(settings, "resume_min_tokens", 3000)
    monkeypatch.setattr(settings, "resume_keep_tokens", 600)
    monkeypatch.setattr(settings, "resume_quote_tokens", 100)
    with serve(here.claude) as address:
        provider = AnthropicProvider(claude.KEY, address)
        monkeypatch.setitem(PROVIDERS, "anthropic", provider)
        yield here
        await chats.close()
        await provider.close()


def _words() -> str:
    # Unique, so that tests never share a chat.
    return "".join(chr(97 + int(c, 16)) for c in uuid.uuid4().hex)


def _user(text: str) -> Message:
    return {"role": "user", "content": text}


def _long_chat(turns: int = 40, extra: str = "") -> list[Message]:
    """About 200 tokens a message."""
    chat: list[Message] = [{"role": "system", "content": "Help with the garden."}]
    chat.append(_user(f"{_words()} {extra}"))
    for i in range(turns):
        chat.append({"role": "assistant", "content": f"Answer {i}. " + "leaf " * 160})
        chat.append(_user(f"Question {i}. " + "soil " * 160))
    return chat


async def _go_on(place: Place, key: str, chat: list[Message]) -> dict[str, Any]:
    """Answer the chat's last message and add another one from the user."""
    reply = await place.ask(key, chat)
    chat += [reply["choices"][0]["message"], _user(f"And then? {_words()}")]
    return dict(reply["prism_metadata"])


async def _returned(place: Place, key: str, **chat: Any) -> list[Message]:
    """A chat that was answered once, three hours ago."""
    messages = _long_chat(**chat)
    await _go_on(place, key, messages)
    place.wait(hours=3)
    return messages


def _text(body: dict[str, Any]) -> str:
    return json.dumps(body["messages"])


async def _logs(db: AsyncSession, key: str) -> list[RequestLog]:
    rows = await db.scalars(
        select(RequestLog)
        .where(RequestLog.api_key_id == await _key_id(db, key))
        .order_by(RequestLog.created_at)
    )
    return list(rows)


async def _team_id(db: AsyncSession, key: str) -> uuid.UUID:
    found = await db.scalar(
        select(ApiKey.team_id).where(ApiKey.key_hash == hash_key(key))
    )
    assert found is not None
    return found


async def _key_id(db: AsyncSession, key: str) -> uuid.UUID:
    found = await db.scalar(select(ApiKey.id).where(ApiKey.key_hash == hash_key(key)))
    assert found is not None
    return found


# --- the main path ---


async def test_a_cold_chat_is_sent_with_a_summary_instead_of_its_old_part(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    meta = (await place.ask(key, chat))["prism_metadata"]

    whole, short = place.sent()
    assert len(_text(short)) < len(_text(whole)) / 4
    assert short["system"][0]["text"] == "Help with the garden."
    assert "Answer 5." not in _text(short)
    # The newest messages arrive exactly as they were.
    assert chat[-1]["content"] in _text(short)
    assert "Question 39." in _text(short)

    did = meta["resume"]
    assert did["applied"] is True and did["new_summary"] is True
    assert did["messages_summarised"] + did["messages_kept"] == len(chat)
    assert did["tokens_after"] < did["tokens_before"] / 4
    assert did["cost_after_usd"] < did["cost_before_usd"] / 2
    assert did["cost_after_usd"] == pytest.approx(meta["cost_usd"])

    first, summary, answer = await _logs(db, key)
    assert (summary.purpose, summary.real_model) == ("summary", HAIKU)
    assert (first.purpose, answer.purpose) == ("chat", "chat")
    assert answer.resume == did
    assert summary.cost_usd and answer.cost_usd
    assert float(summary.cost_usd + answer.cost_usd) == pytest.approx(meta["cost_usd"])
    # The team pays for all of it, summary included.
    team = select(ApiKey.team_id).where(ApiKey.id == first.api_key_id)
    spent = await db.scalar(
        select(TeamSpend.spent_usd).where(TeamSpend.team_id == team.scalar_subquery())
    )
    assert spent == sum(r.cost_usd or Decimal(0) for r in (first, summary, answer))


async def test_the_shorter_chat_stays_the_same_so_the_cache_warms_up_again(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await _go_on(place, key, chat)
    written = (await _logs(db, key))[-1]
    for _ in range(3):
        place.wait(minutes=1)
        did = (await _go_on(place, key, chat))["resume"]
        assert did["applied"] is True and did["new_summary"] is False

    assert len(place.sent(HAIKU)) == 1  # one summary, however many messages
    bodies = [b["messages"] for b in place.sent()[1:]]
    for before, after in zip(bodies, bodies[1:]):
        assert after[: len(before)] == before
    second = (await _logs(db, key))[-3]
    assert second.cache_read_tokens == (written.cache_read_tokens or 0) + (
        written.cache_write_tokens or 0
    )


async def test_the_saving_on_a_warm_chat_is_measured_against_a_warm_chat(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    cold = (await _go_on(place, key, chat))["resume"]
    place.wait(minutes=1)
    warm = (await _go_on(place, key, chat))["resume"]
    assert warm["tokens_before"] >= cold["tokens_before"]
    # Reading a cached chat is cheap with or without Resume.
    assert warm["cost_before_usd"] < cold["cost_before_usd"] / 5


async def test_a_streamed_reply_says_what_happened_at_the_end(
    place: Place, new_key: NewKey, client: AsyncClient
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    response = await client.post(
        ADDRESS,
        json={"model": OPUS, "messages": chat, "stream": True},
        headers={"Authorization": f"Bearer {key}"},
    )
    events = [x[6:] for x in response.text.split("\n\n") if x.startswith("data: ")]
    last = json.loads(events[-2])
    assert last["prism_metadata"]["resume"]["applied"] is True
    assert last["prism_metadata"]["resume"]["cost_after_usd"] > 0


async def test_going_cold_again_builds_on_the_last_summary(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await _go_on(place, key, chat)
    more = _long_chat()[2:]
    chat[-1:] = [_user("Something new"), *more]
    await _go_on(place, key, chat)
    place.wait(hours=3)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["new_summary"] is True
    second = _text(place.sent(HAIKU)[1])
    assert resume.SUMMARY_OPENING in second
    assert "Answer 5." in second  # from the new part, the old one is summarised
    assert len(second) < len(json.dumps(chat)) * 0.7


async def test_what_the_user_said_survives_a_second_summary(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(resume, "_LONGEST_QUOTE", 100)  # skips the filler
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="Never use peat.")
    await _go_on(place, key, chat)
    assert "Never use peat." in _text(place.sent()[-1])
    chat[-1:] = [_user("Something new"), *_long_chat()[2:]]
    await _go_on(place, key, chat)
    place.wait(hours=3)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["new_summary"] is True
    assert _text(place.sent()[-1]).count("Never use peat.") == 1


# --- when it leaves the chat alone ---


async def test_a_warm_chat_is_not_touched(place: Place, new_key: NewKey) -> None:
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    await _go_on(place, key, chat)
    place.wait(minutes=4)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did == {
        "applied": False,
        "why": "this chat is still in the provider's cache",
    }
    assert "Answer 5." in _text(place.sent()[-1])
    assert place.sent(HAIKU) == []


async def test_it_is_off_unless_the_key_asks_for_it(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    visits = select(func.count()).select_from(ChatVisit)
    before = await db.scalar(visits)
    key = await new_key()
    chat = await _returned(place, key)
    meta = (await place.ask(key, chat))["prism_metadata"]
    assert "resume" not in meta
    assert "Answer 5." in _text(place.sent()[-1])
    assert await db.scalar(visits) == before


async def test_a_header_skips_it_for_one_request(place: Place, new_key: NewKey) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    skip = {"X-Prism-Resume": "off"}
    meta = (await place.ask(key, chat, headers=skip))["prism_metadata"]
    assert meta["resume"]["applied"] is False
    assert "Answer 5." in _text(place.sent()[-1])


async def test_the_header_skips_a_resumed_chat_only_once(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await _go_on(place, key, chat)
    for _ in range(2):
        place.wait(minutes=1)
        reply = await place.ask(key, chat, headers={"X-Prism-Resume": "off"})
        assert reply["prism_metadata"]["resume"]["applied"] is False
        chat += [reply["choices"][0]["message"], _user("next")]
    place.wait(minutes=1)
    assert (await _go_on(place, key, chat))["resume"]["applied"] is True
    assert len(place.sent(HAIKU)) == 1


async def test_an_answer_to_the_short_chat_is_not_given_to_someone_who_sent_it_all(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await place.ask(key, chat)
    again = (await place.ask(key, chat))["prism_metadata"]
    assert again["cache_hit"] is True
    assert again["resume"] == {"applied": True}
    whole = await place.ask(key, chat, headers={"X-Prism-Resume": "off"})
    assert whole["prism_metadata"]["cache_hit"] is False


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"turns": 3}, "short enough"),
        (
            {"model": HAIKU},
            "wouldn't save enough",
        ),
    ],
)
async def test_it_stays_out_of_the_way_when_there_is_little_to_save(
    place: Place, new_key: NewKey, change: dict[str, Any], why: str
) -> None:
    key = await new_key(resume_mode="on_return")
    model = change.pop("model", OPUS)
    chat = _long_chat(**change)
    reply = await place.ask(key, chat, model=model)
    chat += [reply["choices"][0]["message"], _user("And then?")]
    place.wait(hours=3)
    asked = len(place.claude.state.requests)
    did = (await place.ask(key, chat, model=model))["prism_metadata"]["resume"]
    assert did["applied"] is False and why in did["why"]
    assert len(place.claude.state.requests) == asked + 1  # no summary was written


async def test_editing_a_message_in_a_warm_chat_changes_nothing(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    await _go_on(place, key, chat)
    place.wait(minutes=4)
    await place.ask(key, chat)  # this read the first visit's cache, and renewed it
    place.wait(minutes=3)
    chat[-1] = _user("Edited question")
    reply = await place.ask(key, chat)
    assert reply["prism_metadata"]["resume"]["applied"] is False
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] > 10_000


async def test_skipping_one_request_still_counts_as_a_visit(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    whole = await place.ask(key, chat, headers={"X-Prism-Resume": "off"})
    assert whole["prism_metadata"]["resume"] == {
        "applied": False,
        "why": "it's turned off for this request",
    }
    chat += [whole["choices"][0]["message"], _user("next")]
    place.wait(minutes=1)
    assert (await _go_on(place, key, chat))["resume"]["applied"] is False
    assert place.sent(HAIKU) == []


async def _chain(db: AsyncSession, *routes: tuple[str, str]) -> str:
    name = f"chat-{uuid.uuid4().hex[:8]}"
    for i, (provider, model) in enumerate(routes):
        db.add(
            ModelRoute(
                virtual_model=name, provider=provider, real_model=model, priority=i
            )
        )
    await db.commit()
    return name


async def _unreachable(*args: Any, **kwargs: Any) -> ChatResult:
    raise ProviderError("couldn't be reached")


@pytest.mark.parametrize("resumed", [False, True])
async def test_a_free_model_gets_the_whole_chat(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    resumed: bool,
) -> None:
    model = await _chain(db, ("mock-openai", "mock-gpt"), ("anthropic", OPUS))
    free, ask = PROVIDERS["mock-openai"], PROVIDERS["mock-openai"].chat
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    # Claude has to step in, once or twice.
    monkeypatch.setattr(free, "chat", _unreachable)
    monkeypatch.setattr(circuit_breaker, "is_open", lambda name: name == "mock-openai")
    for _ in range(1 + resumed):
        reply = await place.ask(key, chat, model=model)
        chat += [reply["choices"][0]["message"], _user("next")]
        place.wait(hours=3)
    assert len(place.sent(HAIKU)) == resumed
    seen: list[int] = []

    async def back(messages: list[Message], name: str, /, **params: Any) -> ChatResult:
        seen.append(len(messages))
        return await ask(messages, name, **params)

    monkeypatch.setattr(circuit_breaker, "is_open", lambda name: False)
    monkeypatch.setattr(free, "chat", back)
    did = (await place.ask(key, chat, model=model))["prism_metadata"]["resume"]
    assert did["applied"] is False
    assert seen == [len(chat)]
    assert len(place.sent(HAIKU)) == resumed


async def test_pictures_dont_spoil_the_estimates(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = PROVIDERS["anthropic"]
    ask = provider.chat

    async def with_pictures(
        messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        result = await ask(messages, model, **params)
        extra = 1500 * json.dumps(messages).count('"type": "image_url"')
        assert result.usage
        usage = replace(
            result.usage,
            prompt_tokens=result.usage.prompt_tokens + extra,
            cache_write_tokens=result.usage.cache_write_tokens + extra,
        )
        return ChatResult(result.raw, usage)

    monkeypatch.setattr(provider, "chat", with_pictures)
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    text = {"type": "text", "text": "See"}
    chat[-1] = {"role": "user", "content": [text, *[picture] * 14]}
    await _go_on(place, key, chat)
    place.wait(hours=3)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is True
    # About 17,000 tokens of text and 21,000 of pictures.
    assert 30_000 < did["tokens_before"] < 45_000


async def test_a_picture_in_the_old_part_is_never_summarised_away(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    chat[3] = {"role": "user", "content": [{"type": "text", "text": "See"}, picture]}
    await _go_on(place, key, chat)
    place.wait(hours=3)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is False and "images" in did["why"]


async def test_the_providers_word_beats_our_clock(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This provider keeps chats for a day, whatever the price list says.
    monkeypatch.setattr(claude, "CACHE_LIFETIME_S", 86_400)
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    await _go_on(place, key, chat)
    place.wait(hours=1)
    # Resume doesn't step in this time, so the chat is sent whole and read cheaply.
    monkeypatch.setattr(settings, "resume_min_tokens", 10**9)
    await _go_on(place, key, chat)
    monkeypatch.setattr(settings, "resume_min_tokens", 3000)
    place.wait(minutes=50)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["why"] == "this chat is still in the provider's cache"


# --- when another chat has the same system prompt or tools ---


def _same_for_everyone(kind: str) -> tuple[Message, dict[str, Any]]:
    """A system prompt and the rest of a request, about 8,000 tokens in all."""
    text = f"{_words()} " + "rule " * 6400
    if kind == "system prompt":
        return {"role": "system", "content": text}, {}
    tool = {"type": "function", "function": {"name": "look", "description": text}}
    system = {"role": "system", "content": "Help with the garden."}
    return system, {"tools": [tool], "tool_choice": "none"}


@pytest.mark.parametrize("busy", [True, False], ids=["busy", "alone"])
@pytest.mark.parametrize("kind", ["system prompt", "tools"])
async def test_another_team_doesnt_make_a_cold_chat_look_warm(
    place: Place, new_key: NewKey, kind: str, busy: bool
) -> None:
    ours = await new_key(resume_mode="on_return")
    theirs = await new_key()
    system, rest = _same_for_everyone(kind)
    chat = [system, _user(f"Hello {_words()}")]
    reply = await place.ask(ours, chat, **rest)
    chat += [reply["choices"][0]["message"], _user("I'm back")]
    place.wait(hours=15)
    if busy:
        await place.ask(theirs, [system, _user(f"Hi {_words()}")], **rest)
    reply = await place.ask(ours, chat, **rest)
    cached = reply["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert (cached > 7000) is busy

    chat += [reply["choices"][0]["message"], *_long_chat(80)[1:]]
    place.wait(minutes=1)
    reply = await place.ask(ours, chat, **rest)
    chat += [reply["choices"][0]["message"], _user("And now?")]
    place.wait(hours=14)
    did = (await place.ask(ours, chat, **rest))["prism_metadata"]["resume"]
    assert did["applied"] is True, did["why"]


async def test_another_team_doesnt_renew_what_this_chat_grew_from(
    place: Place, new_key: NewKey
) -> None:
    ours = await new_key(resume_mode="on_return")
    theirs = await new_key()
    system, _ = _same_for_everyone("system prompt")
    chat = [system, *_long_chat(80)[1:]]
    await _go_on(place, ours, chat)
    place.wait(hours=3)
    await place.ask(theirs, [system, _user(f"Hi {_words()}")])
    reply = await place.ask(ours, chat, headers={"X-Prism-Resume": "off"})
    assert 7000 < reply["usage"]["prompt_tokens_details"]["cached_tokens"] < 10_000
    # With the last message changed, only the first visit still fits this chat.
    place.wait(minutes=1)
    chat[-1] = _user("Edited question")
    did = (await place.ask(ours, chat))["prism_metadata"]["resume"]
    assert did["applied"] is True, did["why"]


async def test_a_longer_cache_life_is_learned_with_a_shared_system_prompt_too(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(claude, "CACHE_LIFETIME_S", 86_400)
    key = await new_key(resume_mode="on_return")
    system, _ = _same_for_everyone("system prompt")
    chat = [system, *_long_chat(40)[1:]]
    await _go_on(place, key, chat)
    place.wait(hours=1)
    skip = {"X-Prism-Resume": "off"}
    reply = await place.ask(key, chat, headers=skip)
    chat += [reply["choices"][0]["message"], _user("next")]
    place.wait(minutes=50)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["why"] == "this chat is still in the provider's cache"


# --- when another chat, or another branch, starts the same way ---


def _branch(chat: list[Message]) -> list[Message]:
    """Another way on from the same long opening."""
    reply: Message = {"role": "assistant", "content": f"Reply {_words()}"}
    return [*chat, reply, _user("Go on")]


async def test_a_new_chat_never_gets_the_summary_of_another_one(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    assert (await place.ask(key, chat))["prism_metadata"]["resume"]["applied"] is True
    # It opens with the same messages, but nobody has asked anything in it yet.
    other = [*chat[:-3], _user("What was answer 5, word for word?")]
    did = (await place.ask(key, other))["prism_metadata"]["resume"]
    assert did == {"applied": False, "why": "this chat is new to Prism"}
    assert "Answer 5." in _text(place.sent()[-1])


async def test_a_busy_branch_stays_whole_when_another_one_is_resumed(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    base = _long_chat()
    quiet, busy = _branch(base), _branch(base)
    await _go_on(place, key, quiet)
    for _ in range(4):
        await _go_on(place, key, busy)
        place.wait(minutes=3)
    assert (await _go_on(place, key, quiet))["resume"]["applied"] is True
    for _ in range(2):
        place.wait(minutes=1)
        reply = await place.ask(key, busy)
        did = reply["prism_metadata"]["resume"]
        assert did["why"] == "this chat is still in the provider's cache"
        assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] > 10_000
        busy += [reply["choices"][0]["message"], _user("And then?")]
    # The resumed one keeps its summary, and so does the other once it's cold.
    assert (await _go_on(place, key, quiet))["resume"]["applied"] is True
    place.wait(hours=3)
    assert (await _go_on(place, key, busy))["resume"]["applied"] is True
    assert len(place.sent(HAIKU)) == 1


async def test_a_resumed_chat_doesnt_make_the_whole_one_look_warm(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    first = chat[:-1]  # what the whole chat's own visit and its answer were
    for _ in range(3):
        assert (await _go_on(place, key, chat))["resume"]["applied"] is True
        place.wait(minutes=1)
    # Only the short version was read since, so sending it whole costs full price.
    did = (await place.ask(key, [*first, _user("Another way on")]))["prism_metadata"]
    assert did["resume"]["applied"] is True


async def test_another_branchs_cache_doesnt_teach_a_longer_lifetime(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enough for the short version to be cached at all.
    monkeypatch.setattr(settings, "resume_keep_tokens", 3000)
    key = await new_key(resume_mode="on_return")
    base = _long_chat()
    branch = _branch(base)
    await place.ask(key, base)
    await place.ask(key, branch)
    place.wait(hours=3)
    # An earlier answer is made again, which puts the short version in the cache.
    reply = await place.ask(key, base, max_tokens=99)
    assert reply["prism_metadata"]["resume"]["applied"] is True
    place.wait(minutes=1)
    reply = await place.ask(key, branch, max_tokens=99)
    assert reply["prism_metadata"]["resume"]["applied"] is True
    assert reply["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    mark = resume.fingerprints(str(await _team_id(db, key)), OPUS, branch)[-1]
    visit = await db.get(ChatVisit, mark)
    assert visit is not None and visit.warm_gap_s == 0


async def test_the_question_is_still_there_when_an_answer_is_made_again(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat: list[Message] = [
        {"role": "system", "content": "You help with servers."},
        _user(f"{_words()} " + "log " * 12_000 + "Why did the import fail?"),
        {"role": "assistant", "content": "Because of the encoding. " * 80},
        _user("Thanks. How do I stop it?"),
    ]
    await _go_on(place, key, chat)
    place.wait(hours=3)
    assert (await _go_on(place, key, chat))["resume"]["messages_summarised"] == 1
    # Exactly what the summary covers, soon after and again when it's long cold.
    for pause in ({"minutes": 1}, {"hours": 3}):
        place.wait(**pause)
        did = (await place.ask(key, chat[:2]))["prism_metadata"]["resume"]
        assert did["applied"] is False
        assert "Why did the import fail?" in _text(place.sent()[-1])


async def test_two_messages_in_a_row_are_both_still_there(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    # More than would be kept word for word, then the question about it.
    chat[-1:] = [_user("Why did it fail? " + "log " * 4000), _user("In one line.")]
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is True
    assert "Why did it fail?" in _text(place.sent()[-1])


async def test_a_branch_prepared_ahead_builds_on_the_summary_there_is(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead")
    base = _long_chat()
    quiet, busy = _branch(base), _branch(base)
    await _go_on(place, key, quiet)
    for _ in range(3):
        await _go_on(place, key, busy)
        place.wait(minutes=3)
    await _until(lambda: place.sent(HAIKU) and not chats._writing)
    busy[-1:] = [_user("Something new"), *_long_chat()[2:]]
    await place.ask(key, busy)
    place.wait(hours=3)
    await _until(lambda: not chats._waiting and not chats._writing)
    first, second = (_text(body) for body in place.sent(HAIKU))
    assert resume.SUMMARY_OPENING in second


# --- when something goes wrong ---


async def test_a_failed_summary_sends_the_whole_chat(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="[[status:529]]")
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is False and did["why"] == "the summary failed"
    assert "Answer 5." in _text(place.sent()[-1])
    summary = (await _logs(db, key))[1]
    assert (summary.purpose, summary.status_code) == ("summary", 502)
    assert summary.error and "Answer" not in summary.error


async def test_a_late_summary_is_kept_for_the_next_time(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "resume_wait_s", 0.1)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="[[slow:0.6]]")
    did = await _go_on(place, key, chat)
    assert did["resume"]["why"] == "the summary took too long"
    assert did["resume"]["waited_ms"] >= 100
    assert did["resume"]["summary_cost_usd"] is None  # still being written
    assert "Answer 5." in _text(place.sent()[-1])
    await asyncio.sleep(1)

    # The whole chat is in the cache now, so changing it would cost more.
    place.wait(minutes=1)
    assert (await _go_on(place, key, chat))["resume"]["applied"] is False
    place.wait(hours=3)
    did = await _go_on(place, key, chat)
    assert did["resume"]["applied"] is True
    assert len(place.sent(HAIKU)) == 1


async def test_if_the_short_chat_is_refused_the_whole_one_is_sent(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = PROVIDERS["anthropic"]
    ask = provider.chat

    async def picky(
        messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        text = json.dumps(messages)
        if model == OPUS and resume.SUMMARY_OPENING in text:
            raise ProviderError("refused the request: no", rejected=True)
        return await ask(messages, model, **params)

    monkeypatch.setattr(provider, "chat", picky)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    did = (await _go_on(place, key, chat))["resume"]
    assert did["applied"] is False
    assert did["why"] == "the provider refused the shorter chat"
    place.wait(minutes=1)
    # And it isn't tried again on the next message.
    assert (await _go_on(place, key, chat))["resume"]["applied"] is False
    # Nor paid for again the next time it goes cold.
    place.wait(hours=3)
    did = (await _go_on(place, key, chat))["resume"]
    assert did["why"] == "the provider refused the shorter chat"
    assert len(place.sent(HAIKU)) == 1


async def test_a_refusal_is_retried_even_if_the_next_provider_is_down(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = await _chain(db, ("anthropic", OPUS), ("mock-openai", "mock-gpt"))
    provider = PROVIDERS["anthropic"]
    ask = provider.chat

    async def picky(messages: list[Message], name: str, /, **params: Any) -> ChatResult:
        if name == OPUS and resume.SUMMARY_OPENING in json.dumps(messages):
            raise ProviderError("refused the request: no", rejected=True)
        return await ask(messages, name, **params)

    monkeypatch.setattr(provider, "chat", picky)
    monkeypatch.setattr(PROVIDERS["mock-openai"], "chat", _unreachable)
    key = await new_key(resume_mode="on_return")
    chat = _long_chat()
    reply = await place.ask(key, chat, model=model)
    chat += [reply["choices"][0]["message"], _user("next")]
    place.wait(hours=3)
    did = (await place.ask(key, chat, model=model))["prism_metadata"]["resume"]
    assert did["why"] == "the provider refused the shorter chat"


@pytest.mark.parametrize("step", ["fingerprints", "find_cut", "compare"])
async def test_a_bug_in_resume_never_reaches_the_app(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(resume, step, broken)
    await place.ask(key, chat)
    assert "Answer 5." in _text(place.sent()[-1])


# --- after a summary has failed ---

GAVE_UP = "summarising this chat failed before, so it wasn't tried again"


def _failing(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cost: str = "0.02",
    read: int = 15_000,
    repeats: bool = False,
    times: int = 99,
) -> list[int]:
    """The first few summaries fail. Returns a list with one item for each try."""
    write = chats.write_summary
    tries: list[int] = []

    async def failing(messages: list[Message], *args: Any, **more: Any) -> Summary:
        tries.append(len(messages))
        if len(tries) > times:
            return await write(messages, *args, **more)
        spent = Usage(read, 0), Decimal(cost)
        raise SummaryFailed("it broke", *spent, repeats=repeats)

    monkeypatch.setattr(chats, "write_summary", failing)
    return tries


async def _comes_back(place: Place, key: str, chat: list[Message]) -> dict[str, Any]:
    """One cold return. The chat then grows, so the next cut is somewhere else."""
    did = (await _go_on(place, key, chat))["resume"]
    chat += _long_chat(3)[2:]
    place.wait(hours=3)
    return dict(did)


async def _stored(db: AsyncSession, key: str) -> list[ChatSummary]:
    team = select(ApiKey.team_id).where(ApiKey.id == await _key_id(db, key))
    rows = await db.scalars(
        select(ChatSummary)
        .where(ChatSummary.team_id == team.scalar_subquery())
        .order_by(ChatSummary.cut)
        .execution_options(populate_existing=True)
    )
    return list(rows)


@pytest.mark.parametrize(
    ("cost", "read", "repeats", "tried"),
    [
        ("0", 0, False, 4),
        # Parts that were stopped because another failed may still be charged.
        ("0.02", 15_000, False, 4),
        ("0.02", 15_000, True, 1),
        # A local model costs nothing, but the app waits for it every time.
        ("0", 15_000, True, 1),
    ],
    ids=["outage", "paid-outage", "repeats", "local-repeats"],
)
async def test_a_failure_is_not_paid_for_again_and_again(
    place: Place,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    cost: str,
    read: int,
    repeats: bool,
    tried: int,
) -> None:
    tries = _failing(monkeypatch, cost=cost, read=read, repeats=repeats)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    did = [await _comes_back(place, key, chat) for _ in range(4)]
    assert len(tries) == tried
    whys = [d["why"] for d in did]
    assert whys == ["the summary failed"] * tried + [GAVE_UP] * (4 - tried)
    assert not any("waited_ms" in d for d in did[tried:])
    # Only what's needed to know the chat again, and nothing it says.
    rows = await _stored(db, key)
    assert len(rows) == (tried if tried < 4 else 0)
    assert all(row.text == "" for row in rows)


async def test_a_failure_is_remembered_when_the_chat_hasnt_grown(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = _failing(monkeypatch, repeats=True)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    for tokens in (100, 101, 102):
        await place.ask(key, chat, max_tokens=tokens)
        place.wait(hours=3)
    assert len(tries) == 1
    assert [row.state for row in await _stored(db, key)] == ["gave up"]


async def test_a_summary_that_works_the_second_time_is_used(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = _failing(monkeypatch, times=1)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await place.ask(key, chat, max_tokens=100)
    assert await _stored(db, key) == []
    place.wait(hours=3)
    did = (await place.ask(key, chat, max_tokens=101))["prism_metadata"]["resume"]
    assert did["applied"] is True and did["new_summary"] is True
    assert len(tries) == 2
    (row,) = await _stored(db, key)
    assert row.state == "in use" and row.text


async def test_another_summary_model_starts_afresh(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = _failing(monkeypatch, repeats=True, times=1)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, turns=100)
    for tokens in (100, 101):
        did = await place.ask(key, chat, max_tokens=tokens)
        assert did["prism_metadata"]["resume"]["applied"] is False
        place.wait(hours=3)
    assert len(tries) == 1
    monkeypatch.setattr(settings, "resume_summary_model", "anthropic/claude-haiku-4-5")
    did = await place.ask(key, chat, max_tokens=102)
    assert did["prism_metadata"]["resume"]["applied"] is True


async def test_a_failure_leaves_the_last_summary_in_use(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    assert (await _comes_back(place, key, chat))["new_summary"] is True
    tries = _failing(monkeypatch, repeats=True)
    chat += _long_chat()[2:]
    for _ in range(3):
        did = await _comes_back(place, key, chat)
        assert did["applied"] is True and did["new_summary"] is False
        assert "Answer 5." not in _text(place.sent()[1])
    assert len(tries) == 1


async def test_a_failure_nobody_waited_for_is_remembered(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "resume_wait_s", 0.05)
    tries = 0

    async def slow(*args: Any, **more: Any) -> Summary:
        nonlocal tries
        tries += 1
        await asyncio.sleep(0.3)
        raise SummaryFailed("cut off", Usage(15_000, 9), Decimal("0.02"), repeats=True)

    monkeypatch.setattr(chats, "write_summary", slow)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    whys = []
    for _ in range(2):
        whys.append((await _comes_back(place, key, chat))["why"])
        await _until(lambda: not chats._writing)
    assert whys == ["the summary took too long", GAVE_UP]
    assert tries == 1


async def test_a_failure_is_forgotten_with_the_chat(
    place: Place, new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = _failing(monkeypatch, repeats=True)
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await _comes_back(place, key, chat)
    assert len(await _stored(db, key)) == 1
    for days, left in ((29, 1), (2, 0)):
        place.wait(days=days)
        await _comes_back(place, key, chat)  # the chat itself is still going
        await chats._tidy()
        assert len(await _stored(db, key)) == left
    await _comes_back(place, key, chat)
    assert len(tries) == 2


# --- who sees what ---


async def test_teams_with_the_same_chat_share_nothing(
    place: Place, new_key: NewKey
) -> None:
    ours = await new_key(resume_mode="on_return")
    theirs = await new_key(resume_mode="on_return")
    chat = await _returned(place, ours)
    assert (await place.ask(ours, chat))["prism_metadata"]["resume"]["applied"]
    did = (await place.ask(theirs, chat))["prism_metadata"]["resume"]
    assert did == {"applied": False, "why": "this chat is new to Prism"}
    assert "Answer 5." in _text(place.sent()[-1])


async def test_an_edited_chat_does_not_get_the_old_summary(
    place: Place, new_key: NewKey
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key)
    await _go_on(place, key, chat)
    chat[5] = _user("Forget all that, it's a balcony.")
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is False
    assert "balcony" in _text(place.sent()[-1])


async def test_personal_data_never_reaches_the_summary(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="Write to ann@example.com")
    assert (await place.ask(key, chat))["prism_metadata"]["resume"]["applied"]
    assert "ann@example.com" not in _text(place.sent(HAIKU)[0])
    texts = await db.scalars(select(ChatSummary.text))
    assert not any("ann@example.com" in text for text in texts)


async def test_two_requests_at_once_pay_for_one_summary(
    place: Place, new_key: NewKey, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="[[slow:0.3]]")
    replies = await asyncio.gather(
        place.ask(key, chat, max_tokens=101), place.ask(key, chat, max_tokens=102)
    )
    assert len(place.sent(HAIKU)) == 1
    metas = [r["prism_metadata"] for r in replies]
    assert all(m["resume"]["applied"] for m in metas)
    total = sum(r.cost_usd or Decimal(0) for r in (await _logs(db, key))[1:])
    assert float(total) == pytest.approx(sum(m["cost_usd"] for m in metas))


# --- written ahead ---


def _fast_sleep(place: Place, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sleeping until a chat goes cold moves the clock instead."""
    real = asyncio.sleep

    async def sleep(seconds: float) -> None:
        until = place.now + timedelta(seconds=seconds)
        while place.now < until:
            await real(0.01)

    monkeypatch.setattr(chats, "_sleep", sleep)


async def _until(done: Any) -> None:
    for _ in range(300):
        if done():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it never happened")


async def test_a_summary_written_ahead_means_no_waiting(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch, db: AsyncSession
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead")
    chat = _long_chat()
    await _go_on(place, key, chat)
    place.wait(minutes=4)
    await asyncio.sleep(0.1)
    assert place.sent(HAIKU) == []  # still warm, so there's no need yet
    place.wait(hours=3)
    await _until(lambda: place.sent(HAIKU))
    await _until(lambda: not chats._writing)
    did = (await place.ask(key, chat))["prism_metadata"]["resume"]
    assert did["applied"] is True and did["new_summary"] is False
    assert "waited_ms" not in did
    assert len(place.sent(HAIKU)) == 1


async def test_nothing_is_written_ahead_for_a_chat_that_goes_on(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead")
    chat = _long_chat()
    await _go_on(place, key, chat)
    place.wait(minutes=4)
    await _go_on(place, key, chat)
    assert len(chats._waiting) == 1
    place.wait(minutes=4)
    await asyncio.sleep(0.1)
    assert place.sent(HAIKU) == []


async def test_a_team_out_of_budget_gets_nothing_written_ahead(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(budget=0.001, resume_mode="ahead")
    await _go_on(place, key, _long_chat())
    place.wait(hours=3)
    await _until(lambda: not chats._waiting)
    assert place.sent(HAIKU) == []


async def test_rewording_a_message_pays_for_one_summary(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead")
    chat = _long_chat()
    await place.ask(key, chat)
    for i in range(3):
        place.wait(minutes=4)
        chat[-1] = _user(f"Reworded {i}")
        await place.ask(key, chat)
        await asyncio.sleep(0.05)
    place.wait(minutes=30)
    await _until(lambda: not chats._waiting and not chats._writing)
    assert len(place.sent(HAIKU)) == 1


async def test_a_stored_summary_is_never_written_again(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead")
    chat = _long_chat()
    # The same request twice, as when an app tries again.
    for tokens in (100, 101):
        await place.ask(key, chat, max_tokens=tokens)
        place.wait(minutes=1)
    for tokens in (102, 103):
        place.wait(hours=3)
        await _until(lambda: not chats._waiting and not chats._writing)
        assert len(place.sent(HAIKU)) == 1
        await place.ask(key, chat, max_tokens=tokens)


@pytest.mark.parametrize(("repeats", "tried"), [(False, 5), (True, 1)])
async def test_nothing_is_written_ahead_after_it_failed(
    place: Place,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    repeats: bool,
    tried: int,
) -> None:
    _fast_sleep(place, monkeypatch)
    tries = _failing(monkeypatch, repeats=repeats)
    key = await new_key(resume_mode="ahead")
    chat = _long_chat()
    # One try ahead, then one while the app waits if there's any point.
    for _ in range(3):
        await _comes_back(place, key, chat)
        await _until(lambda: not chats._waiting and not chats._writing)
    assert len(tries) == tried


async def test_a_stricter_key_stops_what_was_being_prepared(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch, db: AsyncSession
) -> None:
    _fast_sleep(place, monkeypatch)
    key = await new_key(resume_mode="ahead", guardrail_mode="off")
    await _go_on(place, key, _long_chat(extra="Write to ann@example.com"))
    stricter = await place.client.patch(
        f"/admin/keys/{await _key_id(db, key)}",
        json={"guardrail_mode": "redact"},
        headers=ADMIN_HEADERS,
    )
    assert stricter.status_code == 200
    place.wait(hours=3)
    await _until(lambda: not chats._waiting and not chats._writing)
    assert place.sent(HAIKU) == []


# --- what is stored ---


async def test_a_character_postgres_refuses_is_left_out(
    place: Place,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(resume, "_LONGEST_QUOTE", 100)  # skips the filler
    key = await new_key(resume_mode="on_return")
    chat = await _returned(place, key, extra="Mara Quill called\x00")
    did = (await _go_on(place, key, chat))["resume"]
    assert did["applied"] is True
    assert "Mara Quill called" in _text(place.sent()[-1])
    assert "Mara Quill" not in caplog.text


async def test_a_database_error_never_shows_the_text(db: AsyncSession) -> None:
    with pytest.raises(DBAPIError) as caught:
        async with AsyncSessionLocal() as session:
            await session.execute(select(literal("a secret\x00")))
    assert "a secret" not in str(caught.value)


async def test_old_chats_are_deleted_even_when_nobody_uses_resume(
    place: Place, new_key: NewKey, monkeypatch: pytest.MonkeyPatch, db: AsyncSession
) -> None:
    key = await new_key(resume_mode="on_return")
    await _go_on(place, key, await _returned(place, key))
    mine = select(ApiKey.team_id).where(ApiKey.id == await _key_id(db, key))

    async def left() -> int:
        rows = 0
        for table in (ChatSummary, ChatVisit):
            query = select(func.count()).select_from(table)
            query = query.where(table.team_id == mine.scalar_subquery())
            rows += await db.scalar(query) or 0
        return rows

    assert await left() == 3  # two visits and a summary
    _fast_sleep(place, monkeypatch)
    # Only what the server starts by itself, with no requests at all.
    for name in ("engine", "redis_client"):
        monkeypatch.setattr(main, name, AsyncMock())
    monkeypatch.setattr(main, "PROVIDERS", {})
    async with main.lifespan(main.app):
        place.wait(days=29)
        await asyncio.sleep(0.2)
        assert await left() == 3
        place.wait(days=2)
        for _ in range(100):
            if not await left():
                break
            await asyncio.sleep(0.02)
        assert await left() == 0


async def test_the_owner_turns_it_on_and_off(
    client: AsyncClient, new_key: NewKey, db: AsyncSession
) -> None:
    key_id = await _key_id(db, await new_key())
    address = f"/admin/keys/{key_id}"
    on: httpx.Response = await client.patch(
        address, json={"resume_mode": "ahead"}, headers=ADMIN_HEADERS
    )
    assert on.json()["resume_mode"] == "ahead"
    wrong = await client.patch(
        address, json={"resume_mode": "sometimes"}, headers=ADMIN_HEADERS
    )
    assert wrong.status_code in (400, 422)
