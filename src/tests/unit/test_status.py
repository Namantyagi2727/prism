"""The arithmetic and wording of the status page, without a database."""

import asyncio
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from prism.api import status as page
from prism.config import settings
from prism.core import heartbeat, status
from prism.core.status import Day, Report, StatusBoard, Uptime, measure

LAUNCH = datetime(2019, 3, 1, 22, 0, tzinfo=UTC)


def _uptime(now: datetime, *missed: tuple[date, int]) -> Uptime:
    """What the page says at `now` if only these minutes are missing."""
    minutes = int((now - LAUNCH).total_seconds() // 60)
    up = minutes - sum(count for _, count in missed)
    by_day = {
        LAUNCH.date() + timedelta(days=n): 1440
        for n in range((now.date() - LAUNCH.date()).days + 1)
    }
    by_day[LAUNCH.date()] = 120
    by_day[now.date()] = int((now - now.replace(hour=0, minute=0)).seconds // 60)
    if now.date() == LAUNCH.date():
        by_day[now.date()] = minutes
    for day, count in missed:
        by_day[day] -= count
    return measure(LAUNCH, now, up, by_day)


def test_a_fresh_start_reads_100_percent() -> None:
    for seconds in (0, 1, 59, 60, 61, 300):
        uptime = _uptime(LAUNCH + timedelta(seconds=seconds))
        assert uptime.percent == 100
        assert uptime.missed == 0
        assert uptime.minutes == seconds // 60


def test_the_unfinished_minute_is_neither_up_nor_down() -> None:
    now = LAUNCH + timedelta(minutes=10, seconds=59)
    assert _uptime(now).minutes == 10
    assert _uptime(now).missed == 0


def test_first_and_current_day_only_count_the_minutes_they_had() -> None:
    now = LAUNCH + timedelta(hours=26, minutes=30)  # two days on, at 00:30
    days = _uptime(now).days
    assert [(d.date.day, d.minutes, d.missed) for d in days] == [
        (1, 120, 0),
        (2, 1440, 0),
        (3, 30, 0),
    ]


def test_a_day_without_any_minutes_is_shown_as_missed_whole() -> None:
    now = LAUNCH + timedelta(hours=26, minutes=30)
    uptime = measure(LAUNCH, now, 150, {date(2019, 3, 1): 120, date(2019, 3, 3): 30})
    assert uptime.days[1] == Day(date=date(2019, 3, 2), minutes=1440, up=0)
    assert uptime.missed == 1440


def test_only_the_last_30_days_are_drawn_but_all_of_them_count() -> None:
    now = LAUNCH + timedelta(days=100)
    uptime = _uptime(now, (date(2019, 3, 5), 60))
    assert len(uptime.days) == 30
    assert uptime.days[-1].date == now.date()
    assert uptime.missed == 60  # long before the days that are drawn
    assert all(day.missed == 0 for day in uptime.days)


def test_never_rounds_up_to_100_and_never_goes_above_it() -> None:
    now = LAUNCH + timedelta(days=400)
    assert _uptime(now, (date(2019, 3, 5), 1)).percent == 99.99
    # Two clocks that disagree could leave more minutes than have passed.
    assert measure(LAUNCH, now, 10**9, {}).percent == 100


async def test_waits_for_the_next_minute_after_a_beat_and_less_after_a_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    slept: list[float] = []
    outcomes = iter([None, OSError("postgres://prism:hunter2@db"), OSError(), None])

    async def write(minute: datetime) -> None:
        assert minute == LAUNCH
        if error := next(outcomes):
            raise error

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) == 4:
            raise asyncio.CancelledError

    monkeypatch.setattr(heartbeat, "_now", lambda: LAUNCH + timedelta(seconds=20))
    monkeypatch.setattr(heartbeat, "_write", write)
    monkeypatch.setattr(heartbeat, "_sleep", sleep)
    with caplog.at_level("INFO"), pytest.raises(asyncio.CancelledError):
        await heartbeat.keep_beating()

    assert slept == [40, 5, 5, 40]
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1  # not one every five seconds
    assert "hunter2" not in caplog.text


async def test_a_write_that_hangs_is_given_up(monkeypatch: pytest.MonkeyPatch) -> None:
    async def hang(minute: datetime) -> None:
        await asyncio.sleep(60)

    async def sleep(seconds: float) -> None:
        assert seconds == 5
        raise asyncio.CancelledError

    monkeypatch.setattr(heartbeat, "_write", hang)
    monkeypatch.setattr(heartbeat, "_WRITE_S", 0.01)
    monkeypatch.setattr(heartbeat, "_sleep", sleep)
    with pytest.raises(asyncio.CancelledError):
        await heartbeat.keep_beating()


def _report() -> Report:
    return Report(datetime.now(UTC), postgres=True, redis=True, figures=None)


async def test_a_crowd_causes_one_check_every_15_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = 0
    clock = 1000.0
    going_on = asyncio.Event()

    async def look(last: status.Figures | None) -> Report:
        nonlocal checks
        checks += 1
        await going_on.wait()
        return _report()

    monkeypatch.setattr(status, "_look", look)
    monkeypatch.setattr(status, "_clock", lambda: clock)
    board = StatusBoard()

    first = [asyncio.create_task(board.report()) for _ in range(50)]
    await asyncio.sleep(0)
    going_on.set()
    reports = await asyncio.gather(*first)
    assert checks == 1
    assert all(report is reports[0] for report in reports)

    clock += 14.9
    assert await board.report() is reports[0]
    assert checks == 1

    # One caller waits for the new check. The rest don't have to.
    clock += 0.2
    going_on.clear()
    waiting = asyncio.create_task(board.report())
    await asyncio.sleep(0)
    async with asyncio.timeout(1):
        assert await board.report() is reports[0]
    going_on.set()
    assert await waiting is not reports[0]
    assert checks == 2


async def test_nobody_gets_an_old_answer_after_a_quiet_night(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = 1000.0

    async def look(last: status.Figures | None) -> Report:
        await asyncio.sleep(0)
        return _report()

    monkeypatch.setattr(status, "_look", look)
    monkeypatch.setattr(status, "_clock", lambda: clock)
    board = StatusBoard()
    evening = await board.report()
    clock += 8 * 3600
    morning = await asyncio.gather(board.report(), board.report())
    assert evening not in morning


async def test_a_visitor_who_leaves_does_not_stop_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    going_on = asyncio.Event()

    async def look(last: status.Figures | None) -> Report:
        await going_on.wait()
        return _report()

    monkeypatch.setattr(status, "_look", look)
    board = StatusBoard()
    leaves = asyncio.create_task(board.report())
    stays = asyncio.create_task(board.report())
    await asyncio.sleep(0)
    leaves.cancel()
    going_on.set()
    assert (await stays).postgres


@pytest.mark.parametrize(
    ("ms", "words"),
    [(0.4, "under 1 ms"), (212.4, "212 ms"), (999.7, "1.0 s"), (64_000, "64 s")],
)
def test_response_times_in_words(ms: float, words: str) -> None:
    assert page.duration(ms) == words


@pytest.mark.parametrize(
    ("minutes", "words"),
    [(0, "0 minutes"), (1, "1 minute"), (59, "59 minutes"), (125, "2 h 5 min")]
    + [(120, "2 h"), (3 * 1440 + 65, "3 days 1 h")],
)
def test_lengths_of_time_in_words(minutes: int, words: str) -> None:
    assert page.length(minutes) == words


@pytest.mark.parametrize(
    ("cost", "words"),
    [("0", "$0.00"), ("0.0004", "under $0.01"), ("1234.567", "$1,234.57")],
)
def test_money_in_words(cost: str, words: str) -> None:
    assert page.dollars(Decimal(cost)) == words


@pytest.mark.parametrize(
    ("part", "whole", "words"),
    [(1, 1000, "under 1%"), (999, 1000, "over 99%"), (1, 3, "33%"), (5, 5, "100%")],
)
def test_a_small_share_is_not_rounded_away(part: int, whole: int, words: str) -> None:
    assert page.share(part, whole) == words


def test_providers_are_only_called_what_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "not real AI" in status.public_name("mock-openai")
    assert status.public_name("mock-openai") == status.public_name("mock-anthropic")
    # Someone's own name for a provider could say anything, so it isn't shown.
    assert status.public_name("acme-internal-gpu") == "Another provider"
    monkeypatch.setattr(settings, "openai_base_url", "https://api.openai.com/v1/")
    assert status.public_name("openai") == "OpenAI"
    monkeypatch.setattr(settings, "openai_base_url", "https://llm.acme.internal/v1")
    assert status.public_name("openai") == "A service compatible with OpenAI"
