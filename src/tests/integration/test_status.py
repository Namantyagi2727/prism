"""The public status page, against a real Postgres and Redis."""

import asyncio
import base64
import hashlib
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import delete, func, insert, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from prism.config import settings
from prism.core import heartbeat, redis_client, status
from prism.core.circuit_breaker import circuit_breaker
from prism.db.models import ApiKey, Heartbeat, RequestLog, Team

pytestmark = pytest.mark.integration

# Long ago, so rows from the other tests never get in between.
NOW = datetime(2019, 3, 10, 12, 30, 20, tzinfo=UTC)
THIS_MINUTE = NOW.replace(second=0)
MINUTE = timedelta(minutes=1)
# Things in the database that nobody outside may see.
SECRETS = ["Acme Rockets", "prism_k3y", "777.25", "sk-upstream", "secret-model"]


@pytest.fixture(autouse=True)
async def own_time(
    monkeypatch: pytest.MonkeyPatch, db: AsyncSession
) -> AsyncIterator[None]:
    monkeypatch.setattr(status, "_now", lambda: NOW)
    monkeypatch.setattr(status, "board", status.StatusBoard())
    # Another test may have run the whole app, which writes minutes too.
    await db.execute(delete(Heartbeat))
    await db.commit()
    yield
    await db.execute(delete(Heartbeat))
    await db.execute(delete(RequestLog).where(RequestLog.created_at < NOW))
    await db.commit()


@pytest.fixture
async def api_key(db: AsyncSession) -> uuid.UUID:
    team = Team(name=SECRETS[0], monthly_budget_usd=Decimal(SECRETS[2]))
    db.add(team)
    await db.flush()
    key = ApiKey(team_id=team.id, key_hash=uuid.uuid4().hex, key_prefix=SECRETS[1])
    db.add(key)
    await db.commit()
    return key.id


async def _beats(db: AsyncSession, first: datetime, missing: set[datetime]) -> None:
    """Up from `first` until now, apart from the missing minutes."""
    count = int((THIS_MINUTE - first) / MINUTE) + 1
    minutes = [first + n * MINUTE for n in range(count)]
    await db.execute(
        insert(Heartbeat), [{"minute": m} for m in minutes if m not in missing]
    )
    await db.commit()


def _log(api_key: uuid.UUID, hours_ago: float = 1, **columns: Any) -> RequestLog:
    return RequestLog(
        **{
            "api_key_id": api_key,
            "virtual_model": "fast",
            "provider_used": "ollama",
            "status_code": 200,
            "latency_ms": 100,
            "cost_usd": Decimal(0),
            "created_at": NOW - timedelta(hours=hours_ago),
            **columns,
        }
    )


def _text(html: str) -> str:
    """What a reader sees, on one line."""
    body = re.sub(r"<(style|title)>.*?</\1>", " ", html, flags=re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", body).split())


async def test_the_minute_is_written_once_even_by_two_copies(
    db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(heartbeat, "_now", lambda: NOW)
    assert await asyncio.gather(heartbeat._beat(), heartbeat._beat()) == [None, None]
    assert (await db.scalars(select(Heartbeat.minute))).all() == [THIS_MINUTE]


async def test_prism_beats_while_it_runs_and_stops_with_it(
    db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from prism import main

    class NothingToClose:
        async def dispose(self) -> None: ...
        async def aclose(self) -> None: ...

    # The other tests still need the real ones.
    monkeypatch.setattr(main, "engine", NothingToClose())
    monkeypatch.setattr(main, "redis_client", NothingToClose())
    monkeypatch.setattr(main, "PROVIDERS", {})
    before = asyncio.all_tasks()
    async with main.lifespan(main.app):
        started = asyncio.all_tasks() - before
        async with asyncio.timeout(5):
            while not await db.scalar(select(func.count()).select_from(Heartbeat)):
                await asyncio.sleep(0.05)
    assert started and all(task.cancelled() for task in started)


async def test_five_minutes_old_and_no_requests(
    client: AsyncClient, db: AsyncSession
) -> None:
    await _beats(db, THIS_MINUTE - 5 * MINUTE, set())
    response = await client.get("/status")
    text = _text(response.text)
    assert response.status_code == 200
    assert "Prism is working" in text
    assert "100%" in text
    assert "No requests in the last 24 hours" in text
    assert "while Prism itself was down aren't counted" in text
    assert not re.search(r"\b0(\.0)? ?ms\b", text)
    assert "10 March 2019, 12:30 UTC" in text


async def test_before_the_first_minute_is_saved(client: AsyncClient) -> None:
    response = await client.get("/status")
    assert response.status_code == 200
    assert "only just started measuring" in _text(response.text)


async def test_gaps_lower_the_uptime_and_show_on_their_day(
    client: AsyncClient, db: AsyncSession
) -> None:
    launch = THIS_MINUTE - timedelta(days=4)
    gap = {datetime(2019, 3, 8, 9, 0, tzinfo=UTC) + n * MINUTE for n in range(42)}
    await _beats(db, launch, gap)

    figures = (await status.board.report()).figures
    assert figures and figures.uptime
    assert figures.uptime.minutes == 4 * 1440
    assert figures.uptime.missed == 42
    assert [d.missed for d in figures.uptime.days] == [0, 0, 42, 0, 0]

    text = _text((await client.get("/status")).text)
    assert "99.27%" in text
    assert "42 minutes" in text
    assert "8 March" in text
    assert "6 March 2019" in text  # since when


async def test_the_minute_that_is_still_going_on_is_not_down(db: AsyncSession) -> None:
    await _beats(db, THIS_MINUTE - 3 * MINUTE, {THIS_MINUTE})
    figures = (await status.board.report()).figures
    assert figures and figures.uptime
    assert (figures.uptime.minutes, figures.uptime.up) == (3, 3)


async def test_counts_requests_failures_times_and_cost(
    client: AsyncClient, db: AsyncSession, api_key: uuid.UUID
) -> None:
    await _beats(db, THIS_MINUTE - timedelta(days=3), set())
    price = Decimal("0.25")
    db.add_all(
        [
            _log(api_key, latency_ms=100),
            _log(api_key, latency_ms=200),
            _log(api_key, provider_used="openai", latency_ms=900, cost_usd=price),
            _log(api_key, provider_used="openai", latency_ms=900, cost_usd=None),
            _log(api_key, provider_used="mock-openai", latency_ms=1),
            # A repeat of a test reply is still a test reply.
            _log(api_key, provider_used="cache", virtual_model="mock-fast"),
            _log(api_key, provider_used="cache", latency_ms=2),
            # Turned away on purpose, so not a failure.
            _log(api_key, provider_used="blocked", status_code=400, latency_ms=1),
            _log(api_key, provider_used="none", status_code=429, latency_ms=1),
            _log(api_key, provider_used="none", status_code=503, latency_ms=9000),
            # Resume's own request costs money, but no app asked for it.
            _log(api_key, purpose="summary", latency_ms=50_000, cost_usd=price),
            _log(api_key, purpose="summary", status_code=502, cost_usd=None),
            # Yesterday, but within 24 hours: counted, and not today's money.
            _log(api_key, hours_ago=20, latency_ms=300, cost_usd=Decimal(8)),
            _log(api_key, hours_ago=48, status_code=502, cost_usd=Decimal(8)),
            _log(api_key, hours_ago=48),
            # From before the launch.
            _log(api_key, hours_ago=24 * 9),
        ]
    )
    await db.commit()

    figures = (await status.board.report()).figures
    assert figures
    assert (figures.last_day.total, figures.last_day.failed) == (11, 1)
    assert figures.since_launch
    assert (figures.since_launch.total, figures.since_launch.failed) == (13, 2)
    # Of 1, 100, 200, 300, 900 and 900 ms.
    assert figures.median_ms == 250
    assert figures.slow_ms == 900
    assert (figures.timed, figures.timed_tests) == (6, 1)
    assert figures.cost_today == Decimal("0.5")
    assert figures.unpriced_today == 1
    assert {s.name: s.answers for s in figures.answered_by} == {
        status.public_name("ollama"): 3,
        status.public_name("openai"): 2,
        status.TEST_REPLIES: 2,
        status.FROM_CACHE: 1,
    }

    text = _text((await client.get("/status")).text)
    assert "250 ms" in text and "900 ms" in text
    assert "$0.50" in text
    assert "1 answer has no known price" in text
    assert "not real AI" in text


async def test_nothing_from_before_the_launch_counts(
    client: AsyncClient, db: AsyncSession, api_key: uuid.UUID
) -> None:
    # A database can be older than the page, for example after an update.
    await _beats(db, THIS_MINUTE - 5 * MINUTE, set())
    old = {"provider_used": "openai", "cost_usd": Decimal(3), "latency_ms": 9000}
    db.add_all([_log(api_key, hours_ago=0.2, **old) for _ in range(20)])
    db.add_all([_log(api_key, hours_ago=0.2, status_code=502) for _ in range(20)])
    db.add(_log(api_key, hours_ago=0.05, cost_usd=Decimal("0.5")))
    await db.commit()

    figures = (await status.board.report()).figures
    assert figures
    assert figures.last_day == figures.since_launch == status.Requests(1, 0)
    assert figures.last_hour == status.Requests(1, 0)
    assert (figures.median_ms, figures.slow_ms, figures.timed) == (100, 100, 1)
    assert [s.answers for s in figures.answered_by] == [1]
    assert figures.cost_today == Decimal("0.5")
    assert "Prism is working" in _text((await client.get("/status")).text)


async def test_nothing_counts_until_the_first_minute_is_saved(
    client: AsyncClient, db: AsyncSession, api_key: uuid.UUID
) -> None:
    db.add(_log(api_key, cost_usd=Decimal(3)))
    await db.commit()
    figures = (await status.board.report()).figures
    assert figures and figures.last_day.total == 0 and figures.cost_today == 0


@pytest.mark.parametrize(
    ("hours_ago", "failed", "fine", "says"),
    [
        (0.5, 1, 9, "10% of the requests in the last hour failed"),
        (0.5, 2, 1, None),  # too few to say anything
        (0.5, 1, 19, None),  # 5% exactly
        (0.5, 2, 30, "6% of the requests in the last hour failed"),
        (5, 2, 18, "10% of the requests in the last 24 hours failed"),
        (30, 20, 0, None),
    ],
)
async def test_many_failures_change_the_headline(
    client: AsyncClient,
    db: AsyncSession,
    api_key: uuid.UUID,
    hours_ago: float,
    failed: int,
    fine: int,
    says: str | None,
) -> None:
    await _beats(db, THIS_MINUTE - timedelta(days=3), set())
    db.add_all([_log(api_key, hours_ago, status_code=503) for _ in range(failed)])
    db.add_all([_log(api_key, hours_ago) for _ in range(fine)])
    await db.commit()
    response = await client.get("/status")
    text = _text(response.text)
    assert response.status_code == 200  # it does answer
    assert ("Prism is working, but many requests fail" in text) == bool(says)
    assert ("many requests fail" in response.text.split("</title>")[0]) == bool(says)
    if says:
        assert says in text
        assert 'class="mark slow"' in response.text
        assert 'class="mark fine"' not in response.text
    else:
        assert 'class="mark fine"' in response.text


async def test_nothing_private_is_on_the_page(
    client: AsyncClient, db: AsyncSession, api_key: uuid.UUID
) -> None:
    private = {
        "virtual_model": SECRETS[4],
        "real_model": SECRETS[4],
        "error": f"401 from upstream with {SECRETS[3]}",
    }
    await _beats(db, THIS_MINUTE - timedelta(days=1), set())
    db.add_all(
        [
            _log(api_key, **private, provider_used="acme-gpu"),
            _log(api_key, **private, provider_used="none", status_code=503),
        ]
    )
    await db.commit()
    response = await client.get("/status")
    for secret in [*SECRETS, "acme", str(api_key), "Traceback", "uvicorn", "0.4.0"]:
        assert secret not in response.text, secret
        assert secret not in str(response.headers), secret
    assert "Another provider" in response.text


async def test_says_which_provider_is_being_skipped(
    client: AsyncClient, db: AsyncSession
) -> None:
    await _beats(db, THIS_MINUTE - 5 * MINUTE, set())
    for _ in range(3):
        circuit_breaker.record_failure("anthropic")
    response = await client.get("/status")
    assert response.status_code == 200
    text = _text(response.text)
    assert "One AI provider keeps failing" in text
    assert "Prism is skipping Anthropic" in text
    assert "No provider is being skipped" not in text


async def test_without_redis_it_works_but_says_so(
    client: AsyncClient, db: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _beats(db, THIS_MINUTE - 5 * MINUTE, set())
    nobody = redis_client.make_client("redis://127.0.0.1:9")
    monkeypatch.setattr(redis_client, "redis_client", nobody)
    response = await client.get("/status")
    await nobody.aclose()
    assert response.status_code == 200
    assert "Prism is working, but slower than usual" in _text(response.text)


def _break_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = create_async_engine("postgresql+asyncpg://prism:hunter2@127.0.0.1:9/prism")
    monkeypatch.setattr(status, "SideSession", async_sessionmaker(engine))


async def test_postgres_down_from_the_start(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    _break_postgres(monkeypatch)
    response = await client.get("/status")
    assert response.status_code == 503
    assert "can't answer requests right now" in _text(response.text)
    assert response.headers["cache-control"] == "no-store"
    assert "content-security-policy" in response.headers
    for private in ("hunter2", "127.0.0.1", "asyncpg"):
        assert private not in response.text
        assert private not in caplog.text


async def test_postgres_going_down_leaves_the_last_figures_with_their_time(
    client: AsyncClient,
    db: AsyncSession,
    api_key: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _beats(db, THIS_MINUTE - timedelta(days=1), {THIS_MINUTE - 9 * MINUTE})
    db.add(_log(api_key, latency_ms=4321))
    await db.commit()
    assert (await client.get("/status")).status_code == 200

    clock = status._clock() + 20
    monkeypatch.setattr(status, "_clock", lambda: clock)
    monkeypatch.setattr(status, "_now", lambda: NOW + 7 * MINUTE)
    _break_postgres(monkeypatch)
    response = await client.get("/status")
    text = _text(response.text)
    assert response.status_code == 503
    assert "4.3 s" in text
    assert "10 March 2019, 12:30 UTC" in text  # the figures
    assert "10 March 2019, 12:37 UTC" in text  # the check


class Freezer:
    """Stands between Prism and Postgres, and can make Postgres seem to hang."""

    def __init__(self) -> None:
        self.frozen = False
        self.connections = 0

    async def __call__(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        host, port = settings.postgres_host, settings.postgres_port
        there, back = await asyncio.open_connection(host, port)
        self.connections += 1
        async with asyncio.TaskGroup() as both:
            both.create_task(self._pass_on(reader, back))
            both.create_task(self._pass_on(there, writer))
        self.connections -= 1

    async def _pass_on(
        self, source: asyncio.StreamReader, target: asyncio.StreamWriter
    ) -> None:
        with suppress(OSError):
            while data := await source.read(65536):
                if not self.frozen:
                    target.write(data)
        target.close()


@pytest.mark.parametrize("halfway", [False, True])
async def test_a_database_that_hangs_holds_nobody_up(
    client: AsyncClient,
    db: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    halfway: bool,
) -> None:
    await _beats(db, THIS_MINUTE - 5 * MINUTE, set())
    freezer = Freezer()
    server = await asyncio.start_server(freezer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    engine = create_async_engine(
        f"postgresql+asyncpg://prism:prism@127.0.0.1:{port}/prism",
        poolclass=NullPool,
        connect_args={"connection_class": heartbeat._Connection},
    )
    sessions = async_sessionmaker(engine)
    monkeypatch.setattr(status, "SideSession", sessions)
    monkeypatch.setattr(heartbeat, "SideSession", sessions)
    assert (await client.get("/status")).status_code == 200

    if halfway:
        read_figures = status.read_figures

        async def freeze_first(db: AsyncSession, now: datetime) -> status.Figures:
            freezer.frozen = True
            return await read_figures(db, now)

        monkeypatch.setattr(status, "read_figures", freeze_first)
    else:
        freezer.frozen = True
    clock = status._clock() + 20
    monkeypatch.setattr(status, "_clock", lambda: clock)
    monkeypatch.setattr(status, "_LIMIT_S", 0.5)
    async with asyncio.timeout(5):
        # Halfway, it did answer a moment ago. The next check will know better.
        page = await client.get("/status")
        assert page.status_code == (200 if halfway else 503)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.5):
                await heartbeat._beat()
        while freezer.connections:  # none may be left open
            await asyncio.sleep(0.01)
    server.close()


async def test_an_outage_is_not_checked_again_for_every_visitor(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = 0

    def no_session() -> AsyncSession:
        nonlocal tries
        tries += 1
        raise OSError("down")

    monkeypatch.setattr(status, "SideSession", no_session)
    pages = await asyncio.gather(*(client.get("/status") for _ in range(20)))
    pages.append(await client.get("/status"))
    assert {page.status_code for page in pages} == {503}
    assert tries == 1


async def test_slow_figures_are_given_up_but_prism_still_counts_as_working(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slow(db: AsyncSession, now: datetime) -> status.Figures:
        await db.execute(select(func.pg_sleep(30)))
        raise AssertionError("not stopped")

    monkeypatch.setattr(status, "read_figures", slow)
    monkeypatch.setattr(status, "_LIMIT_S", 0.2)
    async with asyncio.timeout(5):
        response = await client.get("/status")
    assert response.status_code == 200
    text = _text(response.text)
    assert "Prism is working" in text
    assert "The figures couldn't be read" in text


async def test_headers_for_the_open_internet(client: AsyncClient) -> None:
    response = await client.get("/status")
    headers = response.headers
    assert headers["content-type"] == "text/html; charset=utf-8"
    assert headers["cache-control"] == "public, max-age=15"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "no-referrer"
    assert headers["x-frame-options"] == "DENY"
    assert "set-cookie" not in headers

    # The policy lets this one stylesheet in and nothing else.
    policy = headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe" not in policy
    styles = re.findall(r"<style>(.*?)</style>", response.text, re.S)
    assert len(styles) == 1
    digest = base64.b64encode(hashlib.sha256(styles[0].encode()).digest()).decode()
    assert f"style-src 'sha256-{digest}'" in policy
    assert not re.search(r"<script| style=| src=|<link|url\(", response.text)


async def test_head_and_nothing_else(client: AsyncClient) -> None:
    head = await client.head("/status")
    assert head.status_code == 200
    assert head.headers["cache-control"] == "public, max-age=15"
    assert (await client.post("/status")).status_code == 405
