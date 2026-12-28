"""What the public status page shows.

Anyone can open that page as often as they like, so the figures are worked out at
most once every 15 seconds and everybody gets the same ones. They only hold
totals: no team, key, model, error or address ever gets into them.
"""

import asyncio
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from redis.exceptions import RedisError
from sqlalchemy import ColumnElement, Date, and_, case, cast, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from prism.config import OPENAI_URL, settings
from prism.core import redis_client as store
from prism.core.circuit_breaker import circuit_breaker
from prism.core.heartbeat import SideSession
from prism.core.router import PROVIDERS
from prism.db.models import Heartbeat, RequestLog

logger = logging.getLogger(__name__)

DAYS_SHOWN = 30
FRESH_S = 15
# While new figures are being worked out, others get the last ones, unless those
# are older than this. Then they wait too.
_TOO_OLD_S = 60
_LIMIT_S: float = 5
# From here on failures belong in the headline. The same as in the alert.
_MANY_FAIL = 0.05
_ENOUGH_TO_TELL = 10  # one failure out of three requests says little

TEST_REPLIES = "Built-in test replies, not real AI"
FROM_CACHE = "Prism's own cache, for a repeated question"

# The same definitions as in core/analytics.py.
_ASKED_FOR = RequestLog.purpose == "chat"
_FAILED = RequestLog.status_code >= 500
_ANSWERED = RequestLog.status_code == 200
_REACHED_A_PROVIDER = and_(
    RequestLog.latency_ms.is_not(None),
    RequestLog.provider_used.notin_(["cache", "blocked", "none"]),
)
_TEST_REPLY = RequestLog.provider_used.startswith("mock-")


def _now() -> datetime:
    return datetime.now(UTC)


def _clock() -> float:
    return time.monotonic()


@dataclass(frozen=True, kw_only=True)
class _Span:
    minutes: int  # that have passed, since the launch
    up: int

    @property
    def missed(self) -> int:
        return self.minutes - self.up

    @property
    def percent(self) -> float:
        """Rounded down, so that 100 really means nothing was missed."""
        if not self.minutes:
            return 100
        return self.up * 10_000 // self.minutes / 100


@dataclass(frozen=True, kw_only=True)
class Day(_Span):
    date: date


@dataclass(frozen=True, kw_only=True)
class Uptime(_Span):
    launched: datetime
    days: tuple[Day, ...]  # the last ones, oldest first


@dataclass(frozen=True)
class Requests:
    total: int
    failed: int

    @property
    def many_fail(self) -> bool:
        return self.total >= _ENOUGH_TO_TELL and self.failed > self.total * _MANY_FAIL


@dataclass(frozen=True)
class Source:
    name: str
    answers: int


@dataclass(frozen=True)
class Figures:
    at: datetime
    # Nothing from before the launch is in any of these.
    uptime: Uptime | None  # None until the first minute is saved
    last_hour: Requests
    last_day: Requests
    since_launch: Requests | None
    # None when no request reached a provider.
    median_ms: float | None
    slow_ms: float | None
    timed: int
    timed_tests: int  # how many of those were test replies, which take no time
    answered_by: tuple[Source, ...]
    cost_today: Decimal | None  # None if no price is known
    unpriced_today: int


@dataclass(frozen=True)
class Report:
    checked_at: datetime
    postgres: bool
    redis: bool
    figures: Figures | None  # from an earlier check if this one got none
    skipped: tuple[str, ...] = ()

    @property
    def trouble(self) -> tuple[Requests, str] | None:
        """Where many requests failed, the shortest time first.

        A quiet server never has enough requests in an hour, and in a busy one a bad
        hour disappears in the day.
        """
        if self.figures:
            for requests, when in (
                (self.figures.last_hour, "last hour"),
                (self.figures.last_day, "last 24 hours"),
            ):
                if requests.many_fail:
                    return requests, when
        return None


def public_name(provider: str) -> str:
    if provider.startswith("mock-"):
        return TEST_REPLIES
    if provider == "openai" and settings.openai_base_url.rstrip("/") != OPENAI_URL:
        return "A service compatible with OpenAI"
    names = {
        "openai": "OpenAI",
        "anthropic": "Anthropic",
        "ollama": "Ollama, which runs open models",
        "cache": FROM_CACHE,
    }
    # Routes are the owner's to name, so a name from there could give away anything.
    return names.get(provider, "Another provider")


def measure(
    launched: datetime, now: datetime, up: int, up_by_day: Mapping[date, int]
) -> Uptime:
    """Compare the saved minutes with the ones that have passed.

    Both leave out the current minute, which isn't over yet.
    """
    end = now.replace(second=0, microsecond=0)

    def passed(start: datetime, stop: datetime) -> int:
        start, stop = max(start, launched), min(stop, end)
        return max(int((stop - start).total_seconds()) // 60, 0)

    today = end.replace(hour=0, minute=0)
    days = []
    for ago in reversed(range(DAYS_SHOWN)):
        start = today - timedelta(days=ago)
        if start.date() < launched.date():
            continue
        minutes = passed(start, start + timedelta(days=1))
        day_up = min(up_by_day.get(start.date(), 0), minutes)
        days.append(Day(date=start.date(), minutes=minutes, up=day_up))
    total = passed(launched, end)
    return Uptime(launched=launched, minutes=total, up=min(up, total), days=tuple(days))


async def read_figures(db: AsyncSession, now: datetime) -> Figures:
    uptime = await _read_uptime(db, now)
    # The log can be older than the launch, for example after an update.
    launch = uptime.launched if uptime else now
    hour_ago = max(now - timedelta(hours=1), launch)
    day_ago = max(now - timedelta(hours=24), launch)
    midnight = max(now.replace(hour=0, minute=0, second=0, microsecond=0), launch)

    in_the_last_hour = RequestLog.created_at >= hour_ago
    recent = (
        await db.execute(
            select(
                func.count().label("total"),
                func.count().filter(_FAILED).label("failed"),
                func.count().filter(in_the_last_hour).label("hour_total"),
                func.count().filter(in_the_last_hour, _FAILED).label("hour_failed"),
                func.count().filter(_REACHED_A_PROVIDER).label("timed"),
                func.count()
                .filter(_REACHED_A_PROVIDER, _TEST_REPLY)
                .label("timed_tests"),
                _percentile(0.5).label("median"),
                _percentile(0.95).label("slow"),
            ).where(_ASKED_FOR, *_between(day_ago, now))
        )
    ).one()

    # A repeat of a test reply comes from the cache, and is still a test reply.
    source = case(
        (
            and_(
                RequestLog.provider_used == "cache",
                RequestLog.virtual_model.startswith("mock-"),
            ),
            "mock-",
        ),
        else_=RequestLog.provider_used,
    ).label("source")
    answers: dict[str, int] = {}
    for row in await db.execute(
        select(source, func.count().label("n"))
        .where(_ASKED_FOR, _ANSWERED, *_between(day_ago, now))
        .group_by(source)
    ):
        name = public_name(row.source)
        answers[name] = answers.get(name, 0) + row.n

    # Summaries that Resume writes count here, because they cost money too.
    cost = (
        await db.execute(
            select(
                func.sum(RequestLog.cost_usd).label("known"),
                func.count()
                .filter(_ANSWERED, RequestLog.cost_usd.is_(None))
                .label("unpriced"),
            ).where(*_between(midnight, now))
        )
    ).one()

    since_launch = None
    if uptime:
        ever = (
            await db.execute(
                select(
                    func.count().label("total"),
                    func.count().filter(_FAILED).label("failed"),
                ).where(_ASKED_FOR, *_between(uptime.launched, now))
            )
        ).one()
        since_launch = Requests(ever.total, ever.failed)

    return Figures(
        at=now,
        uptime=uptime,
        last_hour=Requests(recent.hour_total, recent.hour_failed),
        last_day=Requests(recent.total, recent.failed),
        since_launch=since_launch,
        median_ms=recent.median,
        slow_ms=recent.slow,
        timed=recent.timed,
        timed_tests=recent.timed_tests,
        answered_by=tuple(
            Source(name, n) for name, n in sorted(answers.items(), key=lambda a: -a[1])
        ),
        cost_today=None
        if cost.known is None and cost.unpriced
        else cost.known or Decimal(0),
        unpriced_today=cost.unpriced,
    )


def _between(since: datetime, until: datetime) -> tuple[ColumnElement[bool], ...]:
    return RequestLog.created_at >= since, RequestLog.created_at < until


def _percentile(share: float) -> ColumnElement[float]:
    return (
        func.percentile_cont(share)
        .within_group(RequestLog.latency_ms)
        .filter(_REACHED_A_PROVIDER)
    )


async def _read_uptime(db: AsyncSession, now: datetime) -> Uptime | None:
    this_minute = now.replace(second=0, microsecond=0)
    launched = await db.scalar(select(func.min(Heartbeat.minute)))
    if launched is None:
        return None
    finished = select(func.count()).where(Heartbeat.minute < this_minute)
    up = await db.scalar(finished) or 0
    day = cast(func.timezone("UTC", Heartbeat.minute), Date).label("day")
    first_day = this_minute.replace(hour=0, minute=0) - timedelta(days=DAYS_SHOWN - 1)
    by_day = await db.execute(
        select(day, func.count().label("n"))
        .where(Heartbeat.minute >= first_day, Heartbeat.minute < this_minute)
        .group_by(day)
    )
    return measure(
        launched.astimezone(UTC), now, up, {row.day: row.n for row in by_day}
    )


async def _read_postgres(now: datetime) -> tuple[bool, Figures | None]:
    """Whether Postgres answers, and the figures if they came in time."""
    reachable = False
    try:
        async with asyncio.timeout(_LIMIT_S), SideSession() as db:
            # Has Postgres itself stop too, should Prism not get to tell it.
            milliseconds = int(_LIMIT_S * 1000)
            await db.execute(text(f"SET LOCAL statement_timeout = {milliseconds}"))
            reachable = True
            return True, await read_figures(db, now)
    except Exception as exc:
        logger.warning("no figures for the status page: %s", type(exc).__name__)
        if getattr(exc, "connection_invalidated", False):
            reachable = False  # it went away halfway through
        return reachable, None


async def _redis_answers() -> bool:
    try:
        await store.redis_client.ping()
    except (RedisError, OSError, TimeoutError):
        return False
    return True


async def _look(last: Figures | None) -> Report:
    now = _now()
    redis, (postgres, figures) = await asyncio.gather(
        _redis_answers(), _read_postgres(now)
    )
    skipped = {public_name(p) for p in PROVIDERS if circuit_breaker.is_open(p)}
    return Report(now, postgres, redis, figures or last, tuple(sorted(skipped)))


class StatusBoard:
    """Holds the last report, so that a crowd costs as much as one visitor."""

    def __init__(self) -> None:
        self._last: Report | None = None
        self._checked = 0.0
        self._checking: asyncio.Task[Report] | None = None

    async def report(self) -> Report:
        age = _clock() - self._checked
        if self._last and age < FRESH_S:
            return self._last
        if self._checking is None:
            self._checking = asyncio.create_task(self._check())
        elif self._last and age < _TOO_OLD_S:
            return self._last
        # Shielded, because others may be waiting for it too.
        return await asyncio.shield(self._checking)

    async def _check(self) -> Report:
        try:
            self._last = await _look(self._last.figures if self._last else None)
            self._checked = _clock()
            return self._last
        finally:
            self._checking = None


board = StatusBoard()
