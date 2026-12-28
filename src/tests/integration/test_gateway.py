"""What an app sees when it calls Prism, with providers that act on demand."""

import asyncio
import json
import tracemalloc
import uuid
from collections.abc import AsyncIterator
from datetime import date
from decimal import Decimal
from typing import Any

import anyio
import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from prism.api import chat
from prism.config import OPENAI_URL, settings
from prism.core import accounting, redis_client
from prism.core.accounting import cost_of
from prism.core.router import PROVIDERS, Attempt, Route
from prism.core.security import hash_key
from prism.core.tokens import count
from prism.db.models import ApiKey, ModelRoute, RequestLog, TeamSpend
from prism.providers.anthropic_provider import AnthropicProvider
from prism.providers.base import ChatResult, ProviderError, Usage
from tests.conftest import ADMIN_HEADERS, NewKey
from tests.fakes import DOWN, FakeProvider
from tests.standins import claude
from tests.standins.server import serve

pytestmark = pytest.mark.integration
OPUS = "claude-opus-5-6"
# 1,000 prompt tokens at $4 a million and 100 reply tokens at $20 a million.
OPUS_COST = Decimal("0.006")


def _use(monkeypatch: pytest.MonkeyPatch, **providers: FakeProvider) -> None:
    for name in ("ollama", "openai", "anthropic"):
        fake = providers.get(name) or FakeProvider(DOWN)
        monkeypatch.setitem(PROVIDERS, name, fake)


def _question() -> list[dict[str, Any]]:
    # Unique words, so the cache never answers for an earlier test.
    letters = "".join(chr(97 + int(c, 16)) for c in uuid.uuid4().hex)
    return [{"role": "user", "content": f"What does {letters} mean?"}]


async def _ask(client: AsyncClient, key: str, **body: Any) -> httpx.Response:
    return await client.post(
        "/v1/chat/completions",
        json={"model": "fast", "messages": _question(), **body},
        headers={"Authorization": f"Bearer {key}"},
    )


def _events(response: httpx.Response) -> list[dict[str, Any]]:
    lines = [x[6:] for x in response.text.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


async def _last_log(db: AsyncSession) -> RequestLog:
    result = await db.execute(
        select(RequestLog).order_by(RequestLog.created_at.desc()).limit(1)
    )
    return result.scalar_one()


# --- replies and failover ---


async def test_every_field_reaches_the_provider(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": None, "tool_calls": []},
        *_question(),
    ]
    params = {"max_tokens": 5, "seed": 3, "tools": [{"type": "function"}], "new": 1}
    response = await _ask(
        client, await new_key(), messages=messages, **params, stop=None
    )
    assert response.status_code == 200
    assert ollama.seen == [(messages, "llama3.2:3b", params)]


async def test_reply_carries_metadata(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, ollama=FakeProvider())
    data = (await _ask(client, await new_key())).json()
    meta = data["prism_metadata"]
    assert meta["provider_used"] == "ollama"
    assert meta["model"] == "llama3.2:3b"
    assert meta["cache_hit"] is False
    assert meta["fallback_triggered"] is False
    assert meta["cost_usd"] == 0


async def test_failover_is_reported_and_logged(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    response = await _ask(client, await new_key(budget=None))
    assert response.json()["prism_metadata"]["provider_used"] == "anthropic"
    assert response.json()["prism_metadata"]["fallback_triggered"] is True
    log = await _last_log(db)
    assert log.fallback_triggered is True
    assert log.real_model == "claude-haiku-5-5"
    assert log.attempts is not None
    assert [a["provider"] for a in log.attempts] == ["ollama", "openai", "anthropic"]


async def test_total_failure_is_503_and_logged(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch)
    response = await _ask(client, await new_key())
    assert response.status_code == 503
    assert "ollama couldn't be reached" in response.json()["detail"]
    log = await _last_log(db)
    assert (log.provider_used, log.status_code) == ("none", 503)
    assert log.error is not None


async def test_a_refused_request_is_a_400_with_the_reason(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = ProviderError("refused the request: too long", rejected=True)
    _use(monkeypatch, anthropic=FakeProvider(refused))
    response = await _ask(client, await new_key(), model=OPUS)
    assert response.status_code == 400
    assert "too long" in response.json()["error"]["message"]


async def test_a_real_model_can_be_called_by_name(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    anthropic = FakeProvider()
    _use(monkeypatch, anthropic=anthropic)
    assert (await _ask(client, await new_key(), model=OPUS)).status_code == 200
    assert anthropic.seen[0][1] == OPUS


async def test_unknown_model_is_404(client: AsyncClient, new_key: NewKey) -> None:
    response = await _ask(client, await new_key(), model="nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert "nope" in response.json()["detail"]


async def test_a_malformed_request_is_a_readable_400(
    client: AsyncClient, new_key: NewKey
) -> None:
    response = await _ask(client, await new_key(), messages=[])
    assert response.status_code == 400
    assert "messages" in response.json()["error"]["message"]
    assert isinstance(response.json()["detail"], str)


@pytest.mark.parametrize(
    "extra", ['"seed": NaN', '"user": "\\ud800"', '"stop": "\\udfff"']
)
async def test_what_cannot_be_sent_on_is_refused_before_any_provider(
    client: AsyncClient,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    extra: str,
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    message = '{"role": "user", "content": "hi"}'
    response = await client.post(
        "/v1/chat/completions",
        content=f'{{"model": "fast", "messages": [{message}], {extra}}}',
        headers={
            "Authorization": f"Bearer {await new_key()}",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"]
    assert ollama.seen == []


async def test_half_an_emoji_in_a_content_part_is_a_clear_400(
    client: AsyncClient, new_key: NewKey
) -> None:
    response = await client.post(
        "/v1/chat/completions",
        content='{"model": "fast", "messages": [{"role": "user", "content": '
        '[{"type": "text", "text": "a \\ud800 b"}]}]}',
        headers={
            "Authorization": f"Bearer {await new_key()}",
            "Content-Type": "application/json",
        },
    )
    assert response.status_code == 400


async def test_only_mock_models_reach_a_mock(db: AsyncSession) -> None:
    routes = (await db.execute(select(ModelRoute))).scalars().all()
    for r in routes:
        assert r.provider.startswith("mock-") == r.virtual_model.startswith("mock-")


# --- cost ---


async def test_cost_and_cached_tokens_are_logged(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with serve(claude.create_app()) as address:
        monkeypatch.setitem(
            PROVIDERS, "anthropic", AnthropicProvider(claude.KEY, address)
        )
        key = await new_key()
        opening = "Some long opening text. " * 200 + _question()[0]["content"]
        messages = [{"role": "user", "content": opening}]
        first = await _ask(client, key, model=OPUS, messages=messages)
        written = (await _last_log(db)).cache_write_tokens
        messages += [first.json()["choices"][0]["message"], *_question()]
        second = await _ask(client, key, model=OPUS, messages=messages)
    assert second.status_code == 200, second.text
    log = await _last_log(db)
    assert written is not None and written > 1000
    assert log.cache_read_tokens == written
    assert log.cost_usd is not None and log.prompt_tokens is not None
    assert 0 < log.cost_usd < Decimal(log.prompt_tokens) * 4 / 1_000_000


async def test_unknown_price_is_said_so_and_never_zero(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, openai=FakeProvider())
    db.add(
        ModelRoute(
            virtual_model="unpriced", priority=1, provider="openai", real_model="new-x"
        )
    )
    await db.commit()
    meta = (await _ask(client, await new_key(budget=None), model="unpriced")).json()
    assert meta["prism_metadata"]["cost_usd"] is None
    assert meta["prism_metadata"]["cost_note"] == "price unknown"
    assert (await _last_log(db)).cost_usd is None


async def test_openai_prices_do_not_apply_to_another_address(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The tests point openai_base_url away from api.openai.com.
    _use(monkeypatch, openai=FakeProvider())
    data = (await _ask(client, await new_key(budget=None), model="gpt-4o-mini")).json()
    assert data["prism_metadata"]["cost_usd"] is None


async def test_a_dearer_service_tier_is_not_priced_as_standard(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "openai_base_url", OPENAI_URL)
    _use(monkeypatch, openai=FakeProvider())
    key = await new_key(budget=None)
    standard = await _ask(client, key, model="gpt-4o-mini")
    assert standard.json()["prism_metadata"]["cost_usd"] > 0
    for streamed in (False, True):
        response = await _ask(
            client, key, model="gpt-4o-mini", service_tier="priority", stream=streamed
        )
        last = _events(response)[-1] if streamed else response.json()
        assert last["prism_metadata"]["cost_usd"] is None


# --- budgets ---


async def test_a_team_can_have_no_limit(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=None)
    codes = [(await _ask(client, key, model=OPUS)).status_code for _ in range(2)]
    assert codes == [200, 200]


async def test_no_limit_is_stored_as_no_limit(client: AsyncClient) -> None:
    for budget in (None, 0, 12.5):
        body = {"name": "t", "monthly_budget_usd": budget}
        made = await client.post("/admin/teams", json=body, headers=ADMIN_HEADERS)
        assert made.json()["monthly_budget_usd"] == budget


async def test_a_server_can_insist_on_a_budget(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "max_team_budget_usd", Decimal(5))
    team = {"name": "t", "monthly_budget_usd": 5}
    made = await client.post("/admin/teams", json=team, headers=ADMIN_HEADERS)
    assert made.status_code == 201
    address = f"/admin/teams/{made.json()['id']}"
    for budget in (None, 5.01):
        body = {"name": "t", "monthly_budget_usd": budget}
        new = await client.post("/admin/teams", json=body, headers=ADMIN_HEADERS)
        change = await client.patch(address, json=body, headers=ADMIN_HEADERS)
        for refused in (new, change):
            assert refused.status_code == 400
            assert "at most $5" in refused.json()["detail"]
    # The usual $50 is too much here, so leaving it out is refused as well.
    new = await client.post("/admin/teams", json={"name": "t"}, headers=ADMIN_HEADERS)
    assert new.status_code == 400


@pytest.mark.parametrize("old_budget", [None, 1000])
async def test_a_team_from_before_the_limit_is_held_to_it_too(
    client: AsyncClient,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    old_budget: float | None,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=old_budget)
    limit = OPUS_COST * 2
    monkeypatch.setattr(settings, "max_team_budget_usd", limit)
    codes = [(await _ask(client, key, model=OPUS)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


class Reads(FakeProvider):
    """Charges for what it was sent, four characters a token."""

    async def chat(
        self, messages: list[dict[str, Any]], model: str, /, **params: Any
    ) -> ChatResult:
        done = await super().chat(messages, model, **params)
        return ChatResult(raw=done.raw, usage=Usage(count(messages), 10))


@pytest.mark.parametrize("stream", [False, True])
async def test_requests_at_the_same_time_cannot_outspend_the_budget(
    client: AsyncClient,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    db: AsyncSession,
    stream: bool,
) -> None:
    claude = Reads(delay_s=0.5)
    _use(monkeypatch, anthropic=claude)
    each = cost_of(Route("anthropic", OPUS), Usage(10_000, 10))
    assert each
    key = await new_key(budget=float(each * 7))
    before = await db.scalar(select(func.sum(TeamSpend.spent_usd))) or Decimal(0)

    async def ask(n: int) -> httpx.Response:
        messages = [{"role": "user", "content": f"{n:05} " + "word " * 8000}]
        options = {"messages": messages, "max_tokens": 10, "stream": stream}
        return await _ask(client, key, model=OPUS, **options)

    replies = await asyncio.gather(*(ask(n) for n in range(20)))
    codes = [r.status_code for r in replies]
    assert codes.count(200) == len(claude.seen) in range(3, 9)
    refused = next(r for r in replies if r.status_code == 429)
    assert "still running" in refused.json()["detail"]
    assert refused.headers["retry-after"]
    assert "x-should-retry" not in refused.headers  # it helps to wait
    await db.commit()
    spent = await db.scalar(select(func.sum(TeamSpend.spent_usd))) - before
    assert spent < each * 8  # the last one may go over, by itself
    assert not any(tab.held for tab in accounting._tabs.values())


class Fails(FakeProvider):
    """Never answers in time, and may still charge for it."""

    async def chat(
        self, messages: list[dict[str, Any]], model: str, /, **params: Any
    ) -> ChatResult:
        await super().chat(messages, model, **params)
        raise ProviderError("took too long to answer", abandoned=True)


async def test_every_paid_route_counts_because_each_may_charge(
    client: AsyncClient,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    db: AsyncSession,
) -> None:
    claude = Fails(delay_s=0.5)
    _use(monkeypatch, anthropic=claude)
    db.add_all(
        ModelRoute(
            virtual_model="three", provider="anthropic", real_model=OPUS, priority=n
        )
        for n in range(3)
    )
    await db.commit()
    each = cost_of(Route("anthropic", OPUS), Usage(10_000, 50))
    assert each
    key = await new_key(budget=float(each * 7))

    async def ask(n: int) -> int:
        messages = [{"role": "user", "content": f"{n:05} " + "word " * 8000}]
        options = {"messages": messages, "max_tokens": 10}
        return (await _ask(client, key, model="three", **options)).status_code

    codes = await asyncio.gather(*(ask(n) for n in range(10)))
    await db.execute(delete(ModelRoute).where(ModelRoute.virtual_model == "three"))
    await db.commit()
    assert codes.count(429) == 9


async def test_a_lone_request_only_needs_something_left(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It may cost more than that. Otherwise a small budget would allow nothing."""
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=0.0001)
    codes = [(await _ask(client, key, model=OPUS)).status_code for _ in range(2)]
    assert codes == [200, 429]


async def test_what_could_not_be_saved_still_counts(
    client: AsyncClient,
    new_key: NewKey,
    monkeypatch: pytest.MonkeyPatch,
    db: AsyncSession,
) -> None:
    """A full disk refuses every new row while reading goes on."""
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=float(OPUS_COST * 2))
    team = await db.scalar(
        select(ApiKey.team_id).where(ApiKey.key_hash == hash_key(key))
    )
    for step in (
        "CREATE FUNCTION no_space() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE 'could not extend file' USING errcode = '53100'; END $$",
        "CREATE TRIGGER full_disk BEFORE INSERT ON request_log "
        "FOR EACH ROW EXECUTE FUNCTION no_space()",
    ):
        await db.execute(text(step))
    await db.commit()
    try:
        codes = [(await _ask(client, key, model=OPUS)).status_code for _ in range(4)]
        assert codes == [200, 200, 429, 429]
    finally:
        await db.execute(text("DROP FUNCTION no_space CASCADE"))
        await db.commit()
    assert (await _ask(client, key, model=OPUS)).status_code == 429
    # Saved with the next log line that works, and only once.
    for _ in range(2):
        spent = await db.scalar(
            select(TeamSpend.spent_usd).where(TeamSpend.team_id == team)
        )
        assert spent == OPUS_COST * 2
        await db.commit()
        await _ask(client, key, model=OPUS)


async def test_refused_requests_do_not_hide_what_could_not_be_saved(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    key_hash = hash_key(await new_key())
    key = await db.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash))
    assert key
    seen: list[Decimal] = []

    class Full:
        """Looks at what's owed while a log line is being saved, then fails."""

        async def __aenter__(self) -> None:
            seen.append(await accounting.spent_this_month(db, key.team_id))
            raise OSError("no space left")

        async def __aexit__(self, *_: object) -> None: ...

    monkeypatch.setattr(accounting, "AsyncSessionLocal", Full)
    for spent in (Decimal("0.5"), Decimal(0), Decimal(0)):
        await accounting.record(RequestLog(), key.team_id, spent)
    assert seen == [0, Decimal("0.5"), Decimal("0.5")]


async def test_unsaved_spending_stays_in_its_month(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=float(OPUS_COST))
    team = await db.scalar(
        select(ApiKey.team_id).where(ApiKey.key_hash == hash_key(key))
    )
    assert team
    december, january = date(2026, 12, 1), date(2027, 1, 1)
    accounting._tabs[team].unsaved[december] = OPUS_COST
    monkeypatch.setattr(accounting, "_this_month", lambda: december)
    assert (await _ask(client, key, model=OPUS)).status_code == 429
    accounting._tabs[team].unsaved[december] = OPUS_COST
    monkeypatch.setattr(accounting, "_this_month", lambda: january)
    assert (await _ask(client, key, model=OPUS)).status_code == 200
    rows = await db.execute(
        select(TeamSpend.month, TeamSpend.spent_usd).where(TeamSpend.team_id == team)
    )
    # Twice in December, because the refused request there saved the first.
    assert {(r.month, r.spent_usd) for r in rows} == {
        (december, OPUS_COST * 2),
        (january, OPUS_COST),
    }


async def test_a_budget_cannot_be_dodged_with_a_dearer_tier(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "openai_base_url", OPENAI_URL)
    openai = FakeProvider()
    _use(monkeypatch, openai=openai)
    key = await new_key()
    for tier in ("priority", "flex", ["x"]):
        response = await _ask(client, key, model="gpt-4o-mini", service_tier=tier)
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "service_tier"
    assert openai.seen == []
    standard = await _ask(client, key, model="gpt-4o-mini", service_tier="default")
    assert standard.status_code == 200


async def test_a_budget_cannot_be_dodged_with_an_unknown_price(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # openai is at an address of its own in tests, so its price isn't known.
    openai = FakeProvider()
    _use(monkeypatch, openai=openai)
    key = await new_key()
    response = await _ask(client, key, model="gpt-4o-mini")
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"
    assert "price" in response.json()["detail"]
    assert (await _last_log(db)).status_code == 400
    # A backup without a price is passed over. The rest still work.
    assert (await _ask(client, key)).status_code == 503
    assert openai.seen == []
    assert (await _ask(client, await new_key(budget=None))).status_code == 200


@pytest.mark.parametrize("limit", [None, 40])
async def test_a_reply_nobody_waited_for_is_estimated_too(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
) -> None:
    _time_out_first(monkeypatch, Route("anthropic", OPUS, timeout_ms=1000))
    _use(monkeypatch, anthropic=FakeProvider(delay_s=5))
    asked = {} if limit is None else {"max_tokens": limit}
    assert (await _ask(client, await new_key(), **asked)).status_code == 503
    cost = (await _last_log(db)).cost_usd
    assert cost is not None
    # The prompt is about 12 tokens. A second of writing is about 100 more, at $20
    # a million, unless the app asked for less.
    written = limit or 100
    assert Decimal(written * 20) / 1_000_000 <= cost < Decimal("0.003")
    if limit:
        assert cost < Decimal("0.001")


async def test_the_estimate_stops_at_the_longest_reply_prism_asks_for() -> None:
    # Prism asks Claude for 16,000 tokens at most when the app doesn't say.
    ten_minutes = Attempt("anthropic", OPUS, "took too long", 600_000, True)
    assert chat._written_unseen(ten_minutes, {}) == 16_000
    assert chat._written_unseen(ten_minutes, {"max_tokens": 50}) == 50
    assert chat._written_unseen(ten_minutes, {"max_tokens": -5}) == 16_000


@pytest.mark.parametrize("backup", [True, False])
async def test_a_paid_request_that_timed_out_still_costs_something(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
) -> None:
    async def routes(*_: Any) -> list[Route]:
        return [Route("anthropic", OPUS, timeout_ms=30), Route("ollama", "llama3.2:3b")]

    monkeypatch.setattr(chat, "_routes_for", routes)
    ollama = FakeProvider() if backup else FakeProvider(DOWN)
    _use(monkeypatch, anthropic=FakeProvider(delay_s=5), ollama=ollama)
    messages = [{"role": "user", "content": _question()[0]["content"] * 100}]
    response = await _ask(client, await new_key(), messages=messages)
    assert response.status_code == (200 if backup else 503)
    log = await _last_log(db)
    assert log.provider_used == ("ollama" if backup else "anthropic")
    assert log.cost_usd
    assert log.usage_estimated is True


def _time_out_first(monkeypatch: pytest.MonkeyPatch, *routes: Route) -> None:
    async def fixed(*_: Any) -> list[Route]:
        return list(routes)

    monkeypatch.setattr(chat, "_routes_for", fixed)


@pytest.mark.parametrize("backup", [True, False])
async def test_a_timed_out_request_counts_even_if_the_next_price_is_unknown(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
) -> None:
    # openai is at an address of its own in tests, so its price isn't known.
    second = Route("openai", "gpt-4o-mini", timeout_ms=30)
    _time_out_first(monkeypatch, Route("anthropic", OPUS, timeout_ms=30), second)
    openai = FakeProvider(delay_s=0 if backup else 5)
    _use(monkeypatch, anthropic=FakeProvider(delay_s=5), openai=openai)
    messages = [{"role": "user", "content": _question()[0]["content"] * 100}]
    before = await db.scalar(select(func.sum(TeamSpend.spent_usd))) or 0
    await db.commit()
    key = await new_key(budget=None)
    response = await _ask(client, key, messages=messages)
    assert response.status_code == (200 if backup else 503)
    assert (await _last_log(db)).cost_usd is None
    after = await db.scalar(select(func.sum(TeamSpend.spent_usd)))
    assert after is not None and after > before


async def test_a_timed_out_request_at_an_unknown_price_is_not_called_exact(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = Route("openai", "gpt-4o-mini", timeout_ms=30)
    _time_out_first(monkeypatch, first, Route("anthropic", OPUS))
    _use(monkeypatch, openai=FakeProvider(delay_s=5), anthropic=FakeProvider())
    data = (await _ask(client, await new_key(budget=None))).json()
    assert "timed out" in data["prism_metadata"]["cost_note"]
    assert (await _last_log(db)).usage_estimated is True


async def test_tool_definitions_count_in_an_estimate(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _time_out_first(monkeypatch, Route("anthropic", OPUS, timeout_ms=30))
    _use(monkeypatch, anthropic=FakeProvider(delay_s=5))
    function = {"name": "f", "description": "word " * 8_000}
    tools = [{"type": "function", "function": function}]
    assert (await _ask(client, await new_key(), tools=tools)).status_code == 503
    cost = (await _last_log(db)).cost_usd
    assert cost is not None
    assert cost > Decimal("0.03")  # about 10,000 tokens at $4 a million


async def test_budget_runs_out(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    key = await new_key(budget=float(OPUS_COST * 2))
    codes = [(await _ask(client, key, model=OPUS)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    response = await _ask(client, key, model=OPUS)
    assert response.json()["error"]["code"] == "insufficient_quota"
    assert "budget" in response.json()["detail"]
    assert response.headers["x-should-retry"] == "false"
    assert (await _last_log(db)).status_code == 429


async def test_raising_the_budget_lets_requests_through_again(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, ollama=FakeProvider())
    team = await client.post(
        "/admin/teams",
        json={"name": "t", "monthly_budget_usd": 0},
        headers=ADMIN_HEADERS,
    )
    team_id = team.json()["id"]
    made = await client.post(
        "/admin/keys", json={"team_id": team_id}, headers=ADMIN_HEADERS
    )
    key = made.json()["key"]
    assert (await _ask(client, key)).status_code == 429
    patched = await client.patch(
        f"/admin/teams/{team_id}",
        json={"monthly_budget_usd": 1.5},
        headers=ADMIN_HEADERS,
    )
    assert patched.json()["monthly_budget_usd"] == 1.5
    assert (await _ask(client, key)).status_code == 200


async def test_spend_adds_up_when_requests_finish_together(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    before = await db.scalar(select(func.sum(TeamSpend.spent_usd))) or 0
    await db.commit()
    key = await new_key()
    await asyncio.gather(*(_ask(client, key, model=OPUS) for _ in range(20)))
    after = await db.scalar(select(func.sum(TeamSpend.spent_usd)))
    assert after - before == OPUS_COST * 20


# --- cache ---


async def test_cache_is_not_shared_between_teams(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    messages, first, second = _question(), await new_key(), await new_key()
    for key in (first, first, second):
        response = await _ask(client, key, messages=messages)
        assert response.status_code == 200
    assert len(ollama.seen) == 2


async def test_cached_reply_is_marked(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, ollama=FakeProvider())
    key, messages = await new_key(), _question()
    first = (await _ask(client, key, messages=messages)).json()
    second = (await _ask(client, key, messages=messages)).json()
    meta = second.pop("prism_metadata")
    first.pop("prism_metadata")
    assert second == first
    assert (meta["provider_used"], meta["cache_hit"]) == ("cache", True)
    assert meta["cached_from"] == "ollama"


async def test_a_failed_structured_reply_is_not_cached(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = claude.create_app()
    with serve(app) as address:
        provider = AnthropicProvider(claude.KEY, address)
        monkeypatch.setitem(PROVIDERS, "anthropic", provider)
        key = await new_key()
        for _ in range(2):
            messages = [{"role": "user", "content": "[[bad-schema]]"}]
            await _ask(client, key, model=OPUS, messages=messages)
    assert len(app.state.requests) == 2


async def test_a_filtered_reply_is_not_cached(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider(finish="content_filter")
    _use(monkeypatch, ollama=ollama)
    key, messages = await new_key(), _question()
    for _ in range(2):
        await _ask(client, key, messages=messages)
    assert len(ollama.seen) == 2


# --- streaming ---


async def test_stream(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use(monkeypatch, anthropic=FakeProvider())
    response = await _ask(client, await new_key(), model=OPUS, stream=True)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response)
    words = [e["choices"][0]["delta"].get("content") or "" for e in events]
    assert "".join(words) == "hello there"
    assert events[0]["prism_metadata"]["provider_used"] == "anthropic"
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["prism_metadata"]["cost_usd"] == float(OPUS_COST)
    assert not any("usage" in e for e in events)
    log = await _last_log(db)
    assert log.streamed is True
    assert (log.prompt_tokens, log.cost_usd) == (1000, OPUS_COST)
    assert log.usage_estimated is False


async def test_stream_includes_usage_when_asked(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, ollama=FakeProvider())
    options = {"include_usage": True}
    response = await _ask(client, await new_key(), stream=True, stream_options=options)
    events = _events(response)
    assert events[-1]["choices"] == []
    assert events[-1]["usage"]["prompt_tokens"] == 1000
    assert all(e["usage"] is None for e in events[:-1])


async def test_stream_fails_over_before_it_starts(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, openai=FakeProvider())
    events = _events(await _ask(client, await new_key(budget=None), stream=True))
    assert events[0]["prism_metadata"]["provider_used"] == "openai"
    assert events[0]["prism_metadata"]["fallback_triggered"] is True


async def test_stream_that_cannot_start_is_a_plain_error(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch)
    response = await _ask(client, await new_key(), stream=True)
    assert response.status_code == 503


async def test_stream_that_breaks_says_so_and_is_logged_as_an_error(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ollama = FakeProvider(text="one two three", breaks_after=2)
    _use(monkeypatch, ollama=ollama)
    response = await _ask(client, await new_key(), stream=True)
    last = response.text.strip().split("\n\n")[-1]
    assert json.loads(last.removeprefix("data: "))["error"]["message"]
    log = await _last_log(db)
    assert log.status_code == 502
    assert log.usage_estimated is True


async def test_streamed_and_plain_replies_share_the_cache(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    key, messages = await new_key(), _question()
    await _ask(client, key, messages=messages, stream=True)
    plain = (await _ask(client, key, messages=messages)).json()
    events = _events(await _ask(client, key, messages=messages, stream=True))
    assert len(ollama.seen) == 1
    assert plain["choices"][0]["message"]["content"] == "hello there"
    assert events[0]["choices"][0]["delta"]["content"] == "hello there"
    assert events[0]["prism_metadata"]["cache_hit"] is True


async def _hang_up(
    key: str, model: str, *, after: int, say: str = "", stream: bool = True
) -> None:
    """Ask for a reply and leave after that many pieces of the response."""
    from prism.main import app

    # Same event loop as the app, so the database connections can be shared.
    sent: list[dict[str, Any]] = []
    hung_up = asyncio.Event()
    if not after:
        hung_up.set()
    messages = _question()
    messages[0]["content"] += say
    body = json.dumps({"model": model, "messages": messages, "stream": stream})
    incoming = iter(
        [{"type": "http.request", "body": body.encode(), "more_body": False}]
    )

    async def receive() -> dict[str, Any]:
        for message in incoming:
            return message
        await hung_up.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        if len(sent) == after:
            hung_up.set()

    headers = [
        (b"authorization", f"Bearer {key}".encode()),
        (b"content-type", b"application/json"),
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": headers,
        "client": ("test", 1),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), 5)


async def test_app_hanging_up_stops_a_free_model_at_once_and_is_logged(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow = FakeProvider(text=" ".join(["word"] * 500), delay_s=0.02)
    _use(monkeypatch, ollama=slow)
    await _hang_up(await new_key(), "fast", after=4)
    assert slow.closed
    log = await _last_log(db)
    assert log.status_code == 499
    assert log.usage_estimated is True


async def test_a_plain_request_runs_to_its_end_after_a_hang_up(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider(delay_s=0.1)
    _use(monkeypatch, ollama=ollama)
    await _hang_up(await new_key(), "fast", after=0, stream=False)
    log = await _last_log(db)
    assert log.status_code == 200
    assert log.completion_tokens == 100
    assert log.usage_estimated is False


async def test_hanging_up_while_claude_thinks_does_not_hide_the_cost(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat, "_CATCH_UP_S", 1)
    with serve(claude.create_app()) as address:
        provider = AnthropicProvider(claude.KEY, address)
        monkeypatch.setitem(PROVIDERS, "anthropic", provider)
        await _hang_up(await new_key(), OPUS, after=2, say=" [[think:4]]")
        await provider.close()
    log = await _last_log(db)
    assert log.status_code == 499
    assert log.usage_estimated is True
    # About a second of thinking, at 100 tokens a second.
    assert log.completion_tokens is not None
    assert 50 <= log.completion_tokens <= 150
    assert log.cost_usd is not None and log.cost_usd >= Decimal("0.001")


async def test_hanging_up_near_the_end_does_not_hide_the_cost(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The count, thinking included, only comes with the last event.
    paid = FakeProvider(text=" ".join(["word"] * 10), delay_s=0.02)
    _use(monkeypatch, anthropic=paid)
    await _hang_up(await new_key(), OPUS, after=4)
    log = await _last_log(db)
    assert log.status_code == 499
    assert log.cost_usd == OPUS_COST
    assert log.usage_estimated is False
    assert paid.closed


async def test_a_long_reply_is_not_read_to_the_end_for_nobody(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat, "_CATCH_UP_S", 0.1)
    paid = FakeProvider(text=" ".join(["word"] * 500), delay_s=0.02)
    _use(monkeypatch, anthropic=paid)
    await _hang_up(await new_key(), OPUS, after=4)
    log = await _last_log(db)
    assert log.status_code == 499
    assert log.usage_estimated is True
    assert log.cost_usd
    assert paid.closed


async def test_stopping_the_server_after_a_hang_up_still_logs_the_cost(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    paid = FakeProvider(text=" ".join(["word"] * 500), delay_s=0.02)
    _use(monkeypatch, anthropic=paid)
    key, others = await new_key(), asyncio.all_tasks()
    leaving = asyncio.create_task(_hang_up(key, OPUS, after=4))
    await asyncio.sleep(0.3)  # gone by now, and the rest is being read
    assert not leaving.done()
    stopped = asyncio.all_tasks() - others  # as when the event loop closes
    for task in stopped:
        task.cancel()
    await asyncio.wait_for(asyncio.gather(*stopped, return_exceptions=True), 3)
    log = await _last_log(db)
    assert log.status_code == 499
    assert log.cost_usd
    assert log.usage_estimated is True
    assert paid.closed


async def test_hanging_up_while_the_log_is_saved_still_saves_it(
    new_key: NewKey, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_key = await db.scalar(
        select(ApiKey)
        .options(joinedload(ApiKey.team))
        .where(ApiKey.key_hash == hash_key(await new_key()))
    )
    assert api_key is not None
    real, saving = chat.record, asyncio.Event()

    async def slow(*args: Any) -> None:
        saving.set()
        await asyncio.sleep(0.05)
        await real(*args)

    monkeypatch.setattr(chat, "record", slow)
    call = chat._Call(api_key, "hang-up-test", streamed=True)

    async def finish() -> None:
        await call.finish(200, "anthropic", model=OPUS, cost=Decimal("0.5"))

    async with anyio.create_task_group() as group:
        group.start_soon(finish)
        await saving.wait()
        group.cancel_scope.cancel()
    assert (await _last_log(db)).virtual_model == "hang-up-test"


# --- guardrails ---


async def test_too_much_text_is_413(client: AsyncClient, new_key: NewKey) -> None:
    messages = [{"role": "user", "content": "a " * 3_000_000}]
    response = await _ask(client, await new_key(), messages=messages)
    assert response.status_code == 413


async def test_personal_data_is_replaced_by_default(
    client: AsyncClient,
    new_key: NewKey,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    question = _question()[0]["content"] + " I'm Maria, maria@example.com"
    response = await _ask(
        client, await new_key(), messages=[{"role": "user", "content": question}]
    )
    assert response.status_code == 200
    assert response.json()["prism_metadata"]["redacted"] == ["EMAIL_ADDRESS"]
    sent = ollama.seen[0][0][0]["content"]
    assert "I'm Maria, <EMAIL_ADDRESS>" in sent
    assert (await _last_log(db)).guardrail_flag == "Redacted: EMAIL_ADDRESS"


async def test_guardrails_can_be_turned_off_for_a_key(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    messages = [{"role": "user", "content": _question()[0]["content"] + " a@b.com"}]
    key = await new_key(guardrail_mode="off")
    assert (await _ask(client, key, messages=messages)).status_code == 200
    assert ollama.seen[0][0] == messages


# --- Redis ---


async def test_requests_work_while_redis_is_down(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    ollama = FakeProvider()
    _use(monkeypatch, ollama=ollama)
    dead = redis_client.make_client("redis://127.0.0.1:9")
    monkeypatch.setattr(redis_client, "redis_client", dead)
    redis_client.redis_circuit.reset()
    try:
        key, messages = await new_key(rate_limit_rpm=3), _question()
        responses = [await _ask(client, key, messages=messages) for _ in range(4)]
        ready = await client.get("/readyz")
    finally:
        redis_client.redis_circuit.reset()
    # No cache, but the rate limit still holds.
    assert [r.status_code for r in responses] == [200, 200, 200, 429]
    assert len(ollama.seen) == 3
    assert ready.status_code == 200
    assert ready.json()["status"] == "degraded"


async def test_rate_limit_says_when_to_retry(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use(monkeypatch, ollama=FakeProvider())
    key = await new_key(rate_limit_rpm=1)
    await _ask(client, key)
    response = await _ask(client, key)
    assert response.status_code == 429
    assert 0 < int(response.headers["retry-after"]) <= 60
    assert response.json()["error"]["code"] == "rate_limit_exceeded"


# --- errors ---


async def test_errors_have_the_openai_shape(
    client: AsyncClient, new_key: NewKey
) -> None:
    unauthorized = await _ask(client, "prism_wrong")
    error = unauthorized.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert unauthorized.status_code == 401


# --- admin ---


@pytest.mark.parametrize("weak", ["", "change-me-in-production", "admin", "x" * 15])
async def test_admin_is_closed_until_it_has_a_real_password(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, weak: str
) -> None:
    monkeypatch.setattr(settings, "admin_secret", weak)
    headers = {"Authorization": f"Bearer {weak or 'x'}"}
    response = await client.get("/admin/providers", headers=headers)
    assert response.status_code == 503
    assert "ADMIN_SECRET" in response.json()["detail"]
    page = await client.get("/admin/dashboard", auth=("x", weak))
    assert page.status_code == 503


@pytest.mark.parametrize("says_its_size", [True, False])
async def test_a_huge_request_is_refused_before_it_is_read(
    client: AsyncClient, new_key: NewKey, says_its_size: bool
) -> None:
    sent = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b" " * 1_000_000

    headers = {"Authorization": f"Bearer {await new_key()}"}
    if says_its_size:
        headers["content-length"] = "100000000"
    response = await client.post(
        "/v1/chat/completions", content=body(), headers=headers
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert sent < 60


@pytest.mark.parametrize("key", [None, "prism_made_up"])
async def test_nothing_is_read_from_someone_without_a_key(
    client: AsyncClient, key: str | None
) -> None:
    sent = 0

    async def body() -> AsyncIterator[bytes]:
        nonlocal sent
        sent += 1
        yield b"{}"

    headers = {"Authorization": f"Bearer {key}"} if key else {}
    response = await client.post(
        "/v1/chat/completions", content=body(), headers=headers
    )
    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"
    assert sent == 0


async def test_a_slow_request_does_not_hold_a_database_connection(
    client: AsyncClient, new_key: NewKey, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prism.db.session import engine

    _use(monkeypatch, ollama=FakeProvider())
    in_use: list[int] = []

    async def body() -> AsyncIterator[bytes]:
        in_use.append(engine.pool.checkedout())  # type: ignore[attr-defined]
        yield json.dumps({"model": "fast", "messages": _question()}).encode()

    headers = {"Authorization": f"Bearer {await new_key()}"}
    response = await client.post(
        "/v1/chat/completions", content=body(), headers=headers
    )
    assert response.status_code == 200
    assert in_use == [0]


@pytest.mark.parametrize(
    "messages",
    [
        [0] * 500_000,
        [{"role": "user", "content": [0] * 500_000}],
    ],
)
async def test_a_million_mistakes_are_not_all_written_down(
    client: AsyncClient, new_key: NewKey, messages: list[Any]
) -> None:
    key = await new_key()
    tracemalloc.start()
    response = await _ask(client, key, messages=messages)
    _, most = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert response.status_code == 400
    assert most < 60_000_000


@pytest.mark.parametrize(
    "broken", [b"", b"{", b"\xff", b"[]", b"[" * 100_000, b'{"model": "fast"}']
)
async def test_a_body_that_makes_no_sense_is_the_apps_mistake(
    client: AsyncClient, new_key: NewKey, broken: bytes
) -> None:
    response = await client.post(
        "/v1/chat/completions",
        content=broken,
        headers={"Authorization": f"Bearer {await new_key()}"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


async def test_admin_can_see_which_providers_are_set_up(client: AsyncClient) -> None:
    response = await client.get("/admin/providers", headers=ADMIN_HEADERS)
    providers = {p["name"]: p["configured"] for p in response.json()["providers"]}
    assert providers["ollama"] is True
    assert providers["anthropic"] is False


async def test_key_settings_can_be_changed(
    client: AsyncClient, new_key: NewKey, db: AsyncSession
) -> None:
    await new_key()
    key_id = await db.scalar(
        text("SELECT id FROM api_keys ORDER BY created_at DESC LIMIT 1")
    )
    response = await client.patch(
        f"/admin/keys/{key_id}", json={"guardrail_mode": "block"}, headers=ADMIN_HEADERS
    )
    assert response.json()["guardrail_mode"] == "block"
    bad = await client.patch(
        f"/admin/keys/{key_id}", json={"guardrail_mode": "maybe"}, headers=ADMIN_HEADERS
    )
    assert bad.status_code == 422
