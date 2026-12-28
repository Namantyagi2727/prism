"""Resume: a cheaper way back into a long chat the provider has forgotten.

Providers keep a chat's prompt for a while, five minutes for Claude, and charge
little to read it again. After that the next message pays for the whole history at
full price. For keys that ask for it, Prism then has a cheap model summarise the
old part, once, and from there on sends the summary and the recent messages
instead.

Nothing here may break a chat: whatever goes wrong, the app's own messages are
sent as they are.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import wraps
from typing import Any, Literal

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from prism.config import settings
from prism.core import resume
from prism.core.accounting import budget_of, cost_of, record, spent_this_month
from prism.core.circuit_breaker import circuit_breaker
from prism.core.cost import cache_lifetime_s
from prism.core.router import PROVIDERS, Route
from prism.core.summary import SummaryFailed, write_summary
from prism.core.tokens import count
from prism.db.models import ApiKey, ChatSummary, ChatVisit, RequestLog
from prism.db.session import AsyncSessionLocal
from prism.observability.metrics import cost_usd_total, resume_total
from prism.providers.base import Message, Usage

logger = logging.getLogger(__name__)

# on_return  write the summary when a cold chat comes back, while the app waits
# ahead      write it as soon as a long chat goes cold, whether or not it returns
ResumeMode = Literal["off", "on_return", "ahead"]

# Clocks differ, and taking a warm chat for a cold one costs money.
_MARGIN_S = 60
_KEEP_DAYS = 30
# How long a summary may take once the app has stopped waiting for it.
_GIVE_UP_S = 180
# Chats whose summary will be written ahead are held in memory until then.
_MOST_WAITING = 200


@dataclass(frozen=True)
class _Written:
    summary: ChatSummary | None  # None if it failed, which can still cost money
    cost: Decimal | None
    new: bool = True


_writing: dict[str, asyncio.Task[_Written]] = {}
_waiting: dict[str, asyncio.Task[None]] = {}


def _now() -> datetime:
    return datetime.now(UTC)


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


def summary_route() -> Route:
    provider, _, model = settings.resume_summary_model.partition("/")
    return Route(provider, model)


def _carry_on[**P, T](
    step: Callable[P, Awaitable[T]],
) -> Callable[P, Awaitable[T | None]]:
    """A problem in here gets logged, and the request goes on without Resume."""

    @wraps(step)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T | None:
        try:
            return await step(*args, **kwargs)
        except Exception:
            logger.exception("resume: %s failed", step.__name__)
            return None

    return wrapped


@dataclass
class Visit:
    """One request from a key that has Resume on."""

    team_id: uuid.UUID
    api_key_id: uuid.UUID
    mode: str
    guardrail_mode: str
    model: str
    messages: list[Message]  # everything, as the app sent it
    params: Mapping[str, Any]
    marks: list[str]  # marks[i] is the fingerprint of the first i messages
    previous: ChatVisit | None = None
    in_use: ChatSummary | None = None  # this chat was last sent with it
    ready: ChatSummary | None = None  # covers more, for when the chat is cold
    kept: ChatSummary | None = None  # not used just this once
    started: datetime = field(default_factory=lambda: _now())
    cold: bool = False
    refused: bool = False
    gave_up: bool = False  # on having it summarised
    skip: bool = False  # send everything this time
    route: Route | None = None  # who will probably answer
    late: bool = False  # a summary is still being written
    why: str = "this chat is new to Prism"
    new_summary: bool = False
    summary_cost: Decimal | None = Decimal(0)  # paid because of this request
    waited_ms: int = 0

    @property
    def sent(self) -> list[Message]:
        if self.in_use is None:
            return self.messages
        return resume.shorten(self.messages, self.in_use.cut, self.in_use.text)

    @property
    def sent_with(self) -> str | None:
        return self.in_use.covers if self.in_use else None

    def was_cached(self, usage: Usage) -> bool:
        """Whether the provider still had this chat, and not just its opening."""
        # If it was sent another way last time, a cache read is another branch's.
        if self.previous is None or self.previous.summary != self.sent_with:
            return False
        sent = self.sent
        before = sent[: len(sent) - (len(self.messages) - self.previous.messages)]
        return resume.was_cached(
            before, self.params, read=usage.cache_read_tokens, scale=self.scale
        )

    @property
    def scale(self) -> float:
        return self.previous.scale if self.previous else 1.0

    def tokens(self, messages: Sequence[Message], scale: float | None = None) -> int:
        """The whole prompt's size, going by the provider's last count."""
        return round(count(messages, self.params) * (scale or self.scale))


@_carry_on
async def recognise(
    api_key: ApiKey,
    model: str,
    messages: list[Message],
    params: Mapping[str, Any],
    routes: Sequence[Route],
    *,
    skip: bool = False,
) -> Visit:
    """Find out what's known about this chat. Changes nothing."""
    visit = Visit(
        team_id=api_key.team_id,
        api_key_id=api_key.id,
        mode=api_key.resume_mode,
        guardrail_mode=api_key.guardrail_mode,
        model=model,
        messages=messages,
        params=params,
        marks=resume.fingerprints(str(api_key.team_id), model, messages),
        route=_first_in_line(routes, messages, params),
    )
    async with AsyncSessionLocal() as db:
        visit.previous = await db.scalar(
            select(ChatVisit)
            .where(
                ChatVisit.fingerprint.in_(visit.marks),
                ChatVisit.team_id == visit.team_id,
            )
            .order_by(ChatVisit.messages.desc())
            .limit(1)
        )
        summaries = await _stored(db, visit)
    visit.gave_up = _gave_up(summaries)
    visit.refused = any(s.state == "refused" for s in summaries)
    usable = _usable(summaries, messages)
    # Other chats can start with the same messages. Until this one is cold, its
    # provider has it the way it was last sent, and so it stays that way.
    last = visit.previous.summary if visit.previous else None
    visit.in_use = next((s for s in usable if s.covers == last), None)
    if usable and usable[-1] is not visit.in_use:
        visit.ready = usable[-1]
    if visit.previous:
        _stop_waiting(visit.marks[visit.previous.messages - 1])
    if skip:
        visit.why = "it's turned off for this request"
    elif visit.route and cache_lifetime_s(visit.route.provider) is None:
        visit.why = "this provider doesn't charge for a cold chat"
    else:
        return visit
    visit.kept = visit.in_use
    visit.skip, visit.in_use, visit.ready = True, None, None
    return visit


async def _stored(db: AsyncSession, visit: Visit) -> Sequence[ChatSummary]:
    """Every summary of this chat, tried or written, the shortest part first."""
    found = await db.scalars(
        select(ChatSummary)
        .where(
            ChatSummary.covers.in_(visit.marks),
            ChatSummary.team_id == visit.team_id,
        )
        .order_by(ChatSummary.cut)
    )
    return found.all()


def _usable(
    summaries: Sequence[ChatSummary], messages: Sequence[Message]
) -> list[ChatSummary]:
    """Those that leave in what the user asked last, the shortest part first."""
    asked = resume.last_asked(messages)
    return [s for s in summaries if s.state in ("ready", "in use") and s.cut <= asked]


def _gave_up(summaries: Sequence[ChatSummary]) -> bool:
    """Whether today's summary model has shown that it can't do this chat."""
    return any(
        s.state == "gave up" and s.written_by == settings.resume_summary_model
        for s in summaries
    )


def _first_in_line(
    routes: Sequence[Route], messages: list[Message], params: Mapping[str, Any]
) -> Route | None:
    """The first one that's up and can take this request."""
    for route in routes:
        provider = PROVIDERS.get(route.provider)
        if (
            provider is None
            or not provider.configured
            or circuit_breaker.is_open(route.provider)
        ):
            continue
        try:
            provider.check(messages, route.model, params)
        except Exception:
            continue  # the router finds out why, and says so
        return route
    return None


# --- a cold chat comes back ---------------------------------------------------


@_carry_on
async def resume_if_cold(visit: Visit) -> None:
    """Swap the old part for a summary, if that's clearly cheaper."""
    previous, route = visit.previous, visit.route
    if previous is None or visit.skip:
        return
    # A cold cache at one provider says nothing about the others.
    last = (previous.provider, previous.real_model)
    if route is None or (route.provider, route.model) != last:
        visit.why = "another model comes first for this chat now"
        return
    lifetime = cache_lifetime_s(previous.provider)
    if lifetime is None:
        return
    away = (visit.started - previous.used_at).total_seconds()
    if away <= max(lifetime, previous.warm_gap_s) + _MARGIN_S:
        visit.why = "this chat is still in the provider's cache"
        return
    visit.cold = True
    if visit.ready is not None:
        await _use(visit, visit.ready)

    job = _plan(visit, route)
    if isinstance(job, str):
        visit.why = job
        if visit.in_use is None:
            resume_total.labels("not worth it").inc()
        return
    started = time.perf_counter()
    shared = job.covers in _writing  # another request is already paying for it
    task = _start(job)
    try:
        # Shielded, because a summary that comes late is still paid for and can
        # be used the next time this chat goes cold.
        async with asyncio.timeout(settings.resume_wait_s):
            written = await asyncio.shield(task)
    except TimeoutError:
        visit.why, visit.late = "the summary took too long", True
        resume_total.labels("too slow").inc()
        return
    finally:
        visit.waited_ms = int((time.perf_counter() - started) * 1000)
    if not shared:
        visit.summary_cost = written.cost
    if written.summary is None:
        visit.why = "the summary failed"
        resume_total.labels("failed").inc()
        return
    visit.new_summary = written.new and not shared
    await _use(visit, written.summary)


async def _use(visit: Visit, summary: ChatSummary) -> None:
    async with AsyncSessionLocal() as db:
        await db.execute(
            update(ChatSummary)
            .where(ChatSummary.covers == summary.covers)
            .values(state="in use", used_at=visit.started)
        )
        await db.commit()
    visit.in_use = summary
    resume_total.labels("resumed").inc()


@_carry_on
async def refuse(visit: Visit) -> None:
    """The provider took the whole chat but not the short one, so don't retry."""
    if visit.in_use is None:
        return
    async with AsyncSessionLocal() as db:
        await db.execute(
            update(ChatSummary)
            .where(ChatSummary.covers == visit.in_use.covers)
            .values(state="refused")
        )
        await db.commit()
    visit.in_use = None
    visit.why = "the provider refused the shorter chat"
    resume_total.labels("refused").inc()


@dataclass(frozen=True)
class _Job:
    """A summary worth writing."""

    covers: str
    cut: int
    old: list[Message]
    quotes: str
    team_id: uuid.UUID
    api_key_id: uuid.UUID
    model: str
    scale: float


def _plan(visit: Visit, route: Route) -> _Job | str:
    """The summary to write, or why there's no point."""
    if visit.refused:
        return "the provider refused the shorter chat"
    if visit.gave_up:
        return "summarising this chat failed before, so it wasn't tried again"
    writer = summary_route()
    provider = PROVIDERS.get(writer.provider)
    if provider is None or not provider.configured:
        return "no summary model is set up"
    if circuit_breaker.is_open(writer.provider):
        return "the summary model is down"
    sent = visit.sent
    full_tokens = visit.tokens(sent)
    if full_tokens < settings.resume_min_tokens:
        return "this chat is short enough to send again"
    cut = resume.find_cut(
        visit.messages,
        keep_tokens=settings.resume_keep_tokens,
        scale=visit.scale,
        after=visit.in_use.cut if visit.in_use else 0,
    )
    if cut is None:
        return "there's nothing old enough to summarise"
    # What was sent so far, up to the cut. It starts with the last summary, if
    # there is one. System messages stay word for word, so leave those out.
    old = sent[: len(sent) - (len(visit.messages) - cut)]
    old = [m for m in old if m["role"] not in ("system", "developer")]
    if not resume.can_summarise(old):
        return "the older messages hold images or files"
    # From the app's own messages, so they outlive the last summary.
    quotes = resume.quotes(
        visit.messages[:cut],
        budget_tokens=settings.resume_quote_tokens,
        scale=visit.scale,
    )
    choice = resume.compare(
        route,
        writer,
        full_tokens=full_tokens,
        old_tokens=round(count(old) * visit.scale),
        chunk_tokens=settings.resume_chunk_tokens,
        quote_tokens=round(len(quotes) / 4 * visit.scale),
    )
    if not choice.worth_it:
        return "a summary wouldn't save enough"
    return _Job(
        covers=visit.marks[cut],
        cut=cut,
        old=old,
        quotes=quotes,
        team_id=visit.team_id,
        api_key_id=visit.api_key_id,
        model=visit.model,
        scale=visit.scale,
    )


# --- writing summaries --------------------------------------------------------


def _start(job: _Job) -> asyncio.Task[_Written]:
    """Write it once, however many requests are waiting for it."""
    task = _writing.get(job.covers)
    if task is None:
        task = asyncio.create_task(_write(job))
        _writing[job.covers] = task
        task.add_done_callback(lambda _: _writing.pop(job.covers, None))
    return task


async def _write(job: _Job) -> _Written:
    async with AsyncSessionLocal() as db:
        # It may have been written while this chat was away, or refused.
        known = await db.get(ChatSummary, job.covers)
    if known is not None and (known.state != "gave up" or _gave_up([known])):
        usable = known if known.state in ("ready", "in use") else None
        return _Written(usable, Decimal(0), new=False)
    route = summary_route()
    started = time.perf_counter()
    text, error = "", None
    usage: Usage | None = None
    cost: Decimal | None = None
    estimated = repeats = False
    try:
        async with asyncio.timeout(_GIVE_UP_S):
            written = await write_summary(
                job.old,
                PROVIDERS[route.provider],
                route,
                chunk_tokens=settings.resume_chunk_tokens,
                scale=job.scale,
            )
        text, usage, cost = written.text, written.usage, written.cost
    except SummaryFailed as exc:
        usage, cost, error = exc.usage, exc.cost, str(exc)
        repeats = exc.repeats
    except TimeoutError:
        # It may still be charged, for reading the chat at least.
        usage, estimated = Usage(round(count(job.old) * job.scale), 0), True
        cost, error = cost_of(route, usage), "took too long"
    except Exception:
        logger.exception("unexpected error while writing a summary")
        error = "had an unexpected error"

    spent = cost or Decimal(0)
    cost_usd_total.labels(job.model, route.provider).inc(float(spent))
    log = RequestLog(
        api_key_id=job.api_key_id,
        virtual_model=job.model[:500],
        provider_used=route.provider,
        real_model=route.model,
        purpose="summary",
        prompt_tokens=usage.prompt_tokens if usage else None,
        completion_tokens=usage.completion_tokens if usage else None,
        cache_read_tokens=usage.cache_read_tokens if usage else None,
        cache_write_tokens=usage.cache_write_tokens if usage else None,
        usage_estimated=estimated,
        cost_usd=cost,
        latency_ms=int((time.perf_counter() - started) * 1000),
        status_code=502 if error else 200,
        error=error,
    )
    await record(log, job.team_id, spent)
    if error:
        # An outage passes, and says nothing about this chat. Trying again costs
        # little next to sending the whole chat each time.
        if repeats:
            await _save(job, "gave up", "", cost)
        return _Written(None, cost)

    if job.quotes:
        text = f"{text}\n\n{job.quotes}"
    return _Written(await _save(job, "ready", text, cost), cost)


async def _save(
    job: _Job, state: str, text: str, cost: Decimal | None
) -> ChatSummary | None:
    """Keep a summary, or a note that it failed. Returns what's stored now."""
    row = {
        "covers": job.covers,
        "team_id": job.team_id,
        "cut": job.cut,
        "text": text.replace("\x00", ""),  # Postgres can't store NUL
        "state": state,
        "written_by": settings.resume_summary_model,
        "cost_usd": cost,
        "used_at": _now(),
    }
    try:
        async with AsyncSessionLocal() as db:
            # Only a failure is ever replaced.
            await db.execute(
                insert(ChatSummary)
                .values(row)
                .on_conflict_do_update(
                    index_elements=[ChatSummary.covers],
                    set_=row,
                    where=ChatSummary.state == "gave up",
                )
            )
            await db.commit()
            return await db.get(ChatSummary, job.covers)
    except Exception:
        logger.exception("couldn't save a summary")
        return None


# --- after the reply ----------------------------------------------------------


@_carry_on
async def remember(visit: Visit, route: Route, usage: Usage, estimated: bool) -> None:
    """Note that the provider has just read this chat."""
    if cache_lifetime_s(route.provider) is None:
        return
    previous = visit.previous
    rough = count(visit.sent, visit.params)
    scale = visit.scale
    # Pictures and files cost tokens that the rough count doesn't see.
    if rough and not estimated and resume.can_summarise(visit.sent):
        scale = min(max(usage.prompt_tokens / rough, 0.25), 4.0)
    warm_gap = previous.warm_gap_s if previous else 0.0
    was_cached = visit.was_cached(usage)
    if previous and was_cached:
        # The provider knows better than our clock how long it keeps things.
        away = (visit.started - previous.used_at).total_seconds()
        warm_gap = max(warm_gap, away)
    go_on_with = visit.in_use or visit.kept
    follows = previous.fingerprint if previous else None
    if previous and follows == visit.marks[-1]:  # the same request again
        follows = previous.follows
    row = {
        "fingerprint": visit.marks[-1],
        "team_id": visit.team_id,
        "follows": follows,
        "messages": len(visit.messages),
        "summary": go_on_with.covers if go_on_with else None,
        "provider": route.provider,
        "real_model": route.model,
        "scale": scale,
        "warm_gap_s": warm_gap,
        "used_at": visit.started,
    }
    async with AsyncSessionLocal() as db:
        await db.execute(
            insert(ChatVisit)
            .values(row)
            .on_conflict_do_update(index_elements=[ChatVisit.fingerprint], set_=row)
        )
        if was_cached:
            # Reading a cache renews it, so what this chat grew from is warm too.
            await db.execute(
                update(ChatVisit)
                .where(
                    ChatVisit.fingerprint.in_(visit.marks),
                    ChatVisit.team_id == visit.team_id,
                    ChatVisit.provider == route.provider,
                    ChatVisit.real_model == route.model,
                    ChatVisit.summary.is_not_distinct_from(visit.sent_with),
                    ChatVisit.used_at < visit.started,
                )
                .values(used_at=visit.started)
            )
        if visit.in_use:
            await db.execute(
                update(ChatSummary)
                .where(ChatSummary.covers == visit.in_use.covers)
                .values(used_at=visit.started)
            )
        await db.commit()
    if visit.mode == "ahead" and not visit.skip:
        _prepare(replace(visit, previous=ChatVisit(**row), ready=None))


def describe(
    visit: Visit, route: Route, usage: Usage | None, cost: Decimal | None
) -> dict[str, Any]:
    """What Resume did, for the app and the log.

    What the whole chat would have cost is an estimate, since it wasn't sent. It
    uses the token count the provider gave for the part that was.
    """
    paid = visit.summary_cost
    out: dict[str, Any] = {"applied": visit.in_use is not None}
    if visit.waited_ms:
        out["waited_ms"] = visit.waited_ms
        known = paid is not None and not visit.late
        out["summary_cost_usd"] = float(paid or 0) if known else None
    if visit.in_use is None:
        return {**out, "why": visit.why}
    cut = visit.in_use.cut
    kept = [m for m in visit.messages[:cut] if m["role"] in ("system", "developer")]
    out |= {
        "new_summary": visit.new_summary,
        "messages_summarised": cut - len(kept),
        "messages_kept": len(visit.messages) - cut + len(kept),
    }
    if usage is None or not (rough := count(visit.sent, visit.params)):
        return out
    scale = visit.scale
    if resume.can_summarise(visit.sent):
        scale = usage.prompt_tokens / rough
    removed = count(visit.messages, visit.params) - rough
    whole = usage.prompt_tokens + round(removed * scale)
    # A warm chat would have been cheap without Resume too.
    warm = 0
    if visit.previous and not visit.cold:
        warm = visit.tokens(visit.messages[: visit.previous.messages], scale)
        warm = min(warm, whole)
    before = cost_of(
        route, Usage(whole, usage.completion_tokens, warm, max(whole - warm, 0))
    )
    after = None if cost is None or paid is None else cost + paid
    return {
        **out,
        "tokens_before": whole,
        "tokens_after": usage.prompt_tokens,
        "cost_before_usd": None if before is None else float(before),
        "cost_after_usd": None if after is None else float(after),
    }


async def keep_tidy() -> None:
    """Runs as long as Prism does, whether or not anyone uses Resume."""
    while True:
        await _sleep(3600)
        await _tidy()


@_carry_on
async def _tidy() -> None:
    """Forget chats nobody has come back to."""
    old = _now() - timedelta(days=_KEEP_DAYS)
    async with AsyncSessionLocal() as db:
        await db.execute(delete(ChatVisit).where(ChatVisit.used_at < old))
        await db.execute(delete(ChatSummary).where(ChatSummary.used_at < old))
        await db.commit()


async def note_visit(
    team_id: uuid.UUID,
    model: str,
    messages: list[Message],
    *,
    provider: str,
    real_model: str,
    prompt_tokens: int,
    at: datetime,
) -> None:
    """Record a visit without calling a provider. For tests and measurements."""
    row = ChatVisit(
        fingerprint=resume.fingerprints(str(team_id), model, messages)[-1],
        team_id=team_id,
        messages=len(messages),
        provider=provider,
        real_model=real_model,
        scale=prompt_tokens / max(count(messages), 1),
        warm_gap_s=0,
        used_at=at,
    )
    async with AsyncSessionLocal() as db:
        await db.merge(row)
        await db.commit()


# --- summaries written ahead --------------------------------------------------


def _stop_waiting(mark: str) -> None:
    if task := _waiting.pop(mark, None):
        task.cancel()


def _prepare(visit: Visit) -> None:
    """Write a summary once this chat goes cold, unless it goes on before that."""
    # Without the last message, so that rewording it replaces the earlier plan.
    mark = visit.marks[-2]
    _stop_waiting(mark)
    if (
        len(_waiting) >= _MOST_WAITING
        or visit.tokens(visit.sent) < settings.resume_min_tokens
    ):
        return
    task = asyncio.create_task(_write_when_cold(visit))
    _waiting[mark] = task

    def done(finished: asyncio.Task[None]) -> None:
        if _waiting.get(mark) is finished:
            del _waiting[mark]
        if not finished.cancelled() and finished.exception():
            logger.error("couldn't prepare a summary", exc_info=finished.exception())

    task.add_done_callback(done)


async def _write_when_cold(visit: Visit) -> None:
    previous = visit.previous
    assert previous is not None
    lifetime = cache_lifetime_s(previous.provider) or 0
    cold_at = previous.used_at + timedelta(
        seconds=max(lifetime, previous.warm_gap_s) + _MARGIN_S
    )
    await _sleep(max((cold_at - _now()).total_seconds(), 0))
    async with AsyncSessionLocal() as db:
        # Another Prism process may have seen the chat go on, and an owner may
        # have changed their mind.
        went_on = await db.scalar(
            select(ChatVisit.fingerprint)
            .where(ChatVisit.follows == previous.fingerprint)
            .limit(1)
        )
        key = await db.get(ApiKey, visit.api_key_id, options=[joinedload(ApiKey.team)])
        if went_on or key is None or not key.is_active or key.resume_mode != "ahead":
            return
        if key.guardrail_mode != visit.guardrail_mode:
            return  # these messages were cleaned by the old rules
        budget = budget_of(key.team)
        spent = await spent_this_month(db, visit.team_id)
        if budget is not None and spent >= budget:
            return
        # It may have failed since this chat was last seen, and another branch may
        # have a summary to build on, as it would when the chat returns.
        summaries = await _stored(db, visit)
        visit.gave_up = _gave_up(summaries)
        if usable := _usable(summaries, visit.messages):
            visit.in_use = usable[-1]
    job = _plan(visit, Route(previous.provider, previous.real_model))
    if isinstance(job, _Job):
        await asyncio.shield(_start(job))


async def close() -> None:
    """Called once, at shutdown. A summary that's nearly done may finish."""
    for waiting in _waiting.values():
        waiting.cancel()
    writing = list(_writing.values())
    if writing:
        _, late = await asyncio.wait(writing, timeout=5)
        for task in late:
            task.cancel()
        await asyncio.gather(*late, return_exceptions=True)
