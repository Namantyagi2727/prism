import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Annotated, Any, NoReturn

import anyio
from fastapi import APIRouter, Depends, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, FailFast, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.types import Receive, Scope, Send

from prism.api.errors import ApiError, error_body
from prism.core import chats
from prism.core.accounting import (
    STANDARD_TIERS,
    Hold,
    budget_of,
    cost_of,
    hold,
    let_go,
    record,
    spent_this_month,
)
from prism.core.auth import validate_api_key
from prism.core.cache import exact_cache_key, get_exact, set_exact
from prism.core.cost import is_free, provider_for_model
from prism.core.guardrails import TooMuchText, check_messages_for, guardrail_label
from prism.core.router import (
    PROVIDERS,
    Answer,
    Attempt,
    Route,
    RoutingFailed,
    open_stream,
    route,
)
from prism.core.streaming import ReplyBuilder, reply_to_chunks
from prism.core.tokens import at_most, count
from prism.db.models import ApiKey, ModelRoute, RequestLog
from prism.db.session import get_db
from prism.observability.metrics import (
    cache_hits_total,
    cache_misses_total,
    cost_usd_total,
    guardrail_blocks_total,
    guardrail_redactions_total,
    request_counter,
    request_latency,
    unpriced_requests_total,
)
from prism.providers.anthropic_format import DEFAULT_MAX_TOKENS
from prism.providers.base import Chunk, ProviderError, Usage
from prism.providers.openai_compatible import usage_from_openai

router = APIRouter(tags=["gateway"])

# Anything else, such as a filtered reply, might go better the next time.
_CACHEABLE = {"stop", "tool_calls", "length"}
# Claude's reasons that arrive as "length" but mean the reply went wrong.
_NOT_CACHEABLE = {"schema_enforcement_failed", "pause_turn"}
_WENT_ELSEWHERE = "the shorter chat failed, so another model got all of it"
_HUNG_UP = 499  # what nginx logs when a client leaves before the reply is done
# How long to keep reading a paid reply after the app has left. Providers say
# what it cost at the very end, and leaving early mustn't be a way to hide that.
_CATCH_UP_S = 15
# For replies Prism stopped waiting for. Claude Opus 5.6 wrote about this many
# tokens a second on 2026-12-24, measured over 416 replies. Others will differ.
_TOKENS_PER_SECOND = 100


# Stops at the first mistake in a list. Describing every one of a million takes more
# memory than a server has.
type _List[T] = Annotated[list[T], FailFast()]


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str
    content: str | _List[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    """Only what Prism itself uses. Other fields go to the provider as they are,
    and the provider refuses what it can't honour."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: _List[Message] = Field(min_length=1)
    stream: bool | None = False
    stream_options: dict[str, Any] | None = None


@dataclass
class _Call:
    """One request on its way through, and how it gets logged."""

    api_key: ApiKey
    model: str
    streamed: bool
    label: str = "unknown"  # for metrics, where any app's typo would add a series
    redacted: tuple[str, ...] = ()
    # Paid attempts that timed out may still be charged, so they're estimated.
    timed_out: bool = False
    lost: Decimal = Decimal(0)
    hold: Hold | None = None  # money set aside until the real cost is known
    visit: chats.Visit | None = None  # if the key has Resume on
    resume: dict[str, Any] | None = None  # what Resume did, once it's known
    started: float = field(default_factory=time.perf_counter)

    @property
    def latency_ms(self) -> int:
        return int((time.perf_counter() - self.started) * 1000)

    async def finish(
        self,
        status: int,
        provider: str,
        *,
        model: str | None = None,
        attempts: Sequence[Attempt] = (),
        usage: Usage | None = None,
        estimated: bool = False,
        cost: Decimal | None = None,
        error: str | None = None,
        blocked: str | None = None,
    ) -> None:
        cached = provider == "cache"
        # What's known gets counted, even if the rest of the price isn't.
        spent = (cost or Decimal(0)) + self.lost
        cost = None if cost is None else spent
        estimated = estimated or self.timed_out
        request_counter.labels(self.label, provider, str(status)).inc()
        if status == 200:
            request_latency.labels(self.label, provider).observe(self.latency_ms / 1000)
        if cached:
            cache_hits_total.labels(self.label).inc()
        elif model is not None:
            cache_misses_total.labels(self.label).inc()
            if cost is None:
                unpriced_requests_total.labels(self.label, provider).inc()
            cost_usd_total.labels(self.label, provider).inc(float(spent))
        if self.visit and model is not None and not cached:
            route = Route(provider, model)
            self.resume = chats.describe(self.visit, route, usage, cost)
        flag = blocked
        if self.redacted and not blocked:
            flag = f"Redacted: {', '.join(self.redacted)}"
        log = RequestLog(
            api_key_id=self.api_key.id,
            virtual_model=_storable(self.model),
            provider_used=provider,
            real_model=model,
            fallback_triggered=len(attempts) > 1,
            cache_hit=cached,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            cache_read_tokens=usage.cache_read_tokens if usage else None,
            cache_write_tokens=usage.cache_write_tokens if usage else None,
            usage_estimated=estimated,
            cost_usd=cost,
            streamed=self.streamed,
            latency_ms=self.latency_ms,
            status_code=status,
            guardrail_flag=flag,
            error=_storable(error) if error else None,
            attempts=[{**asdict(a), "outcome": _storable(a.outcome)} for a in attempts]
            or None,
            resume=self.resume,
        )
        # The money is spent, so this has to be saved even if the app hangs up now.
        with anyio.CancelScope(shield=True):
            await record(log, self.api_key.team_id, spent)
            if self.hold:
                await let_go(self.api_key.team_id, self.hold)
            if self.visit and self.resume and model is not None and usage:
                await chats.remember(
                    self.visit, Route(provider, model), usage, estimated
                )

    def metadata(self, provider: str, model: str, **more: Any) -> dict[str, Any]:
        return {
            "provider_used": provider,
            "model": model,
            "cache_hit": provider == "cache",
            "fallback_triggered": False,
            "redacted": list(self.redacted),
            **more,
        }

    def answer_metadata(self, answer: Answer[Any]) -> dict[str, Any]:
        return self.metadata(
            answer.route.provider,
            answer.route.model,
            fallback_triggered=answer.fallback_triggered,
            ignored_params=list(answer.ignored),
        )

    def totals(self, cost: Decimal | None, usage: Usage | None) -> dict[str, Any]:
        """The part of the metadata that's only known at the end."""
        # A summary has a log line of its own, but this request is why it was paid.
        summary = self.visit.summary_cost if self.visit else Decimal(0)
        if summary is None:
            cost = None
        totals: dict[str, Any] = {
            "cost_usd": None
            if cost is None
            else float(cost + self.lost + (summary or 0)),
            "latency_ms": self.latency_ms,
        }
        if self.resume:
            totals["resume"] = self.resume
        if cost is None:
            totals["cost_note"] = "price unknown" if usage else "token count unknown"
        elif self.timed_out:
            totals["cost_note"] = "includes an estimate for an attempt that timed out"
        return totals


def _storable(text: str) -> str:
    return text.replace("\x00", "")[:500]  # Postgres can't store NUL


async def _read_body(
    request: Request,
    _: ApiKey = Depends(validate_api_key),
    db: AsyncSession = Depends(get_db),
) -> ChatRequest:
    """The request, read only once the key has been checked.

    FastAPI reads a body before anything else, so with an ordinary parameter
    anyone could make Prism hold and parse as much as it accepts.
    """
    await db.close()  # the rest may take a while to arrive
    try:
        given = await request.json()
    except (ValueError, RecursionError) as exc:
        problem = {"loc": ("body",), "msg": "This isn't valid JSON"}
        raise RequestValidationError([problem]) from exc
    try:
        return ChatRequest.model_validate(given)
    except ValidationError as exc:
        problems = [{**e, "loc": ("body", *e["loc"])} for e in exc.errors()]
        raise RequestValidationError(problems) from exc


# For /docs, which can't see what _read_body does.
_BODY_DOCS = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["model", "messages"],
                    "properties": {
                        "model": {"type": "string"},
                        "messages": {"type": "array", "items": {"type": "object"}},
                        "stream": {"type": "boolean", "default": False},
                    },
                }
            }
        },
    }
}


@router.post("/v1/chat/completions", response_model=None, openapi_extra=_BODY_DOCS)
async def chat_completions(
    body: ChatRequest = Depends(_read_body),
    api_key: ApiKey = Depends(validate_api_key),
    db: AsyncSession = Depends(get_db),
    x_prism_resume: str | None = Header(None),
) -> Response:
    given = body.model_dump(exclude_unset=True)
    messages: list[dict[str, Any]] = given.pop("messages")
    options = given.pop("stream_options", None) or {}
    params = {
        k: v for k, v in given.items() if k not in ("model", "stream") and v is not None
    }
    _refuse_unsendable(given, messages)
    call = _Call(api_key, body.model, streamed=bool(body.stream))

    routes = await _routes_for(db, body.model)
    spent = await spent_this_month(db, api_key.team_id)
    # Don't hold a database connection while a model takes its time.
    await db.close()

    if not routes:
        message = f"No routes configured for model '{body.model}'"
        await call.finish(404, "none", error=message)
        raise ApiError(404, message, "model_not_found", "model")
    call.label = body.model

    budget = budget_of(api_key.team)
    if budget is not None and spent >= budget:
        await _refuse_used_up(call, budget)
    if budget is not None and params.get("service_tier") not in STANDARD_TIERS:
        # Its price isn't known, so it would never count towards the budget.
        message = "A team with a budget can only use the default service_tier"
        await call.finish(400, "none", error=message)
        raise ApiError(400, message, param="service_tier")
    if budget is not None:
        # The same goes for a route without a known price.
        routes = [r for r in routes if cost_of(r, Usage(0, 0)) is not None]
        if not routes:
            message = (
                f"Prism doesn't know the price of '{body.model}', "
                "so a team with a budget can't use it. Remove the budget to allow it"
            )
            await call.finish(400, "none", error=message)
            raise ApiError(400, message, param="model")

    try:
        checked = await check_messages_for(
            str(api_key.team_id), messages, api_key.guardrail_mode, params
        )
    except TooMuchText as exc:
        await call.finish(413, "none", error=str(exc))
        raise ApiError(413, str(exc), "request_too_large") from exc
    if checked.blocked_reason:
        reason = checked.blocked_reason
        guardrail_blocks_total.labels(guardrail_label(reason)).inc()
        await call.finish(400, "blocked", blocked=reason)
        raise ApiError(
            400, f"Request blocked by guardrail: {reason}", "guardrail_blocked"
        )
    messages, params = checked.messages, checked.params
    call.redacted = checked.redacted
    for kind in checked.redacted:
        guardrail_redactions_total.labels(kind).inc()

    everything = messages
    if api_key.resume_mode != "off":
        call.visit = await chats.recognise(
            api_key, body.model, messages, params, routes, skip=x_prism_resume == "off"
        )
        messages = call.visit.sent if call.visit else messages

    # Made from what's really sent, so an answer to a shortened chat never goes to
    # someone who sent all of it.
    cache_key = exact_cache_key(str(api_key.team_id), body.model, messages, params)
    if entry := await get_exact(cache_key):
        await call.finish(200, "cache", model=entry["model"], cost=Decimal(0))
        metadata = {
            **call.metadata("cache", entry["model"], cached_from=entry["provider"]),
            **call.totals(Decimal(0), None),
        }
        if call.visit:
            metadata["resume"] = {"applied": call.visit.in_use is not None}
        if not body.stream:
            return JSONResponse({**entry["reply"], "prism_metadata": metadata})
        chunks = _replay(entry["reply"], metadata, _wants_usage(options))
        return StreamingResponse(chunks, media_type="text/event-stream")

    if budget is not None:
        await _set_aside(call, budget, routes, messages, params)

    if call.visit:
        await chats.resume_if_cold(call.visit)
        messages = call.visit.sent

    ask: Callable[..., Awaitable[Answer[Any]]] = open_stream if body.stream else route
    try:
        try:
            answer = await ask(routes, PROVIDERS, messages, params)
        except RoutingFailed as exc:
            # Sending more won't help with a provider that's down or was skipped.
            if not exc.said_no or messages is everything or not call.visit:
                raise
            _count_timed_out(call, exc.attempts, messages, params)
            messages = everything
            answer = await ask(routes, PROVIDERS, messages, params)
            if (answer.route.provider, answer.route.model) in exc.said_no:
                await chats.refuse(call.visit)
            else:
                # Nobody has shown that the summary was the problem, so keep it.
                call.visit.kept, call.visit.in_use = call.visit.in_use, None
                call.visit.skip = True
                call.visit.why = _WENT_ELSEWHERE
    except RoutingFailed as exc:
        lost = _count_timed_out(call, exc.attempts, messages, params)
        last = lost[-1][0] if lost else None
        known = lost and all(cost is not None for _, cost in lost)
        await call.finish(
            exc.status,
            last.provider if last else "none",
            model=last.model if last else None,
            attempts=exc.attempts,
            cost=Decimal(0) if known else None,
            error=str(exc),
        )
        what = "No provider can take this request" if exc.status == 400 else ""
        what = what or "All providers failed"
        raise ApiError(exc.status, f"{what}: {exc}", param=exc.field) from exc

    _count_timed_out(call, answer.attempts, messages, params)
    cache_key = exact_cache_key(str(api_key.team_id), body.model, messages, params)
    if body.stream:
        wants_usage = _wants_usage(options)
        events = _relay(call, answer, messages, params, cache_key, wants_usage)
        # Started here so that it always gets to log, even if the app is gone.
        return _EventStream(await anext(events), events)

    usage = answer.value.usage
    tier = answer.value.raw.get("service_tier") or params.get("service_tier")
    cost = cost_of(answer.route, usage, tier)
    await call.finish(
        200,
        answer.route.provider,
        model=answer.route.model,
        attempts=answer.attempts,
        usage=usage,
        cost=cost,
    )
    await _remember(cache_key, answer.value.raw, answer.route)
    metadata = {**call.answer_metadata(answer), **call.totals(cost, usage)}
    return JSONResponse({**answer.value.raw, "prism_metadata": metadata})


def _refuse_unsendable(*parts: Any) -> None:
    """JSON can carry things no provider will take: NaN, and half an emoji.

    Caught here, it's the app's mistake. Caught while sending, it would look
    like the provider had failed.
    """
    try:
        json.dumps(parts, allow_nan=False, ensure_ascii=False).encode()
    except ValueError as exc:
        what = "broken text" if isinstance(exc, UnicodeError) else "NaN or Infinity"
        raise ApiError(400, f"The request contains {what}") from exc


async def _refuse_used_up(call: _Call, budget: Decimal) -> NoReturn:
    message = f"This team has used its monthly budget of ${budget.normalize():f}"
    await call.finish(429, "none", error=message)
    # Trying again won't help until someone raises it or the month ends.
    stop = {"x-should-retry": "false"}
    raise ApiError(429, message, "insufficient_quota", headers=stop)


async def _set_aside(
    call: _Call,
    budget: Decimal,
    routes: list[Route],
    messages: list[dict[str, Any]],
    params: dict[str, Any],
) -> None:
    """Count this request against the budget before it's paid for.

    Otherwise many requests at once would each see the same money left.
    """
    limit = params.get("max_completion_tokens") or params.get("max_tokens")
    written = DEFAULT_MAX_TOKENS
    if isinstance(limit, int | float) and limit > 0:
        written = int(limit)
    answers = params.get("n")
    if isinstance(answers, int) and answers > 0:
        written *= answers
    usage = Usage(at_most(messages, params), written)
    # All of them, because one that times out may charge before the next is asked.
    estimate = sum((cost_of(r, usage) or Decimal(0) for r in routes), Decimal(0))
    if not estimate:
        return
    call.hold, spent = await hold(call.api_key.team_id, budget, estimate)
    if call.hold:
        return
    if spent >= budget:
        await _refuse_used_up(call, budget)
    message = (
        "This team's requests that are still running may use up what's left of its "
        "budget. Try again when they're done"
    )
    await call.finish(429, "none", error=message)
    raise ApiError(429, message, "rate_limit_exceeded", headers={"Retry-After": "5"})


def _count_timed_out(
    call: _Call,
    attempts: Sequence[Attempt],
    messages: list[dict[str, Any]],
    params: dict[str, Any],
) -> list[tuple[Attempt, Decimal | None]]:
    """Add roughly what paid attempts that timed out cost: the prompt, and what
    the provider could write in that time."""
    abandoned = [a for a in attempts if a.abandoned and not is_free(a.provider)]
    if not abandoned:
        return []
    prompt = count(messages, params)
    lost = [
        (a, cost_of(Route(a.provider, a.model), Usage(prompt, written)))
        for a in abandoned
        # A stream that timed out never got to its first word.
        for written in [0 if call.streamed else _written_unseen(a, params)]
    ]
    call.timed_out = True
    call.lost += sum((cost or Decimal(0) for _, cost in lost), Decimal(0))
    return lost


def _written_unseen(attempt: Attempt, params: dict[str, Any]) -> int:
    written = attempt.latency_ms * _TOKENS_PER_SECOND // 1000
    limit = params.get("max_completion_tokens") or params.get("max_tokens")
    if isinstance(limit, int) and limit > 0:
        return min(written, limit)
    if attempt.provider == "anthropic":
        return min(written, DEFAULT_MAX_TOKENS)
    return written


async def _routes_for(db: AsyncSession, model: str) -> list[Route]:
    rows = await db.scalars(
        select(ModelRoute)
        .where(ModelRoute.virtual_model == model)
        .order_by(ModelRoute.priority)
    )
    routes = [Route(r.provider, r.real_model, r.timeout_ms) for r in rows]
    if not routes and (provider := provider_for_model(model)):
        routes = [Route(provider, model)]
    return routes


async def _remember(key: str, reply: dict[str, Any], answered_by: Route) -> None:
    if all(
        c.get("finish_reason") in _CACHEABLE
        and c.get("native_finish_reason") not in _NOT_CACHEABLE
        for c in reply["choices"]
    ):
        entry = {
            "reply": reply,
            "provider": answered_by.provider,
            "model": answered_by.model,
        }
        await set_exact(key, entry)


# --- streaming ----------------------------------------------------------------


def _wants_usage(options: dict[str, Any]) -> bool:
    return bool(options.get("include_usage"))


def _event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


_DONE = "data: [DONE]\n\n"


class _EventStream(StreamingResponse):
    """Closes its source whatever happens, so the provider stops too."""

    def __init__(self, first: str, rest: AsyncIterator[str]) -> None:
        async def everything() -> AsyncIterator[str]:
            yield first
            async for event in rest:
                yield event

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        super().__init__(everything(), media_type="text/event-stream", headers=headers)
        self._rest = rest

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await _close(self._rest)


async def _close(source: AsyncIterator[Any]) -> None:
    aclose = getattr(source, "aclose", None)
    if aclose is not None:
        with anyio.CancelScope(shield=True):
            await aclose()


class _Reader:
    """Reads a provider's stream one chunk at a time.

    When the app leaves, whatever it was waiting for gets cancelled. Each read
    is a task of its own, so that the provider's stream survives and can be read
    on to the end.
    """

    def __init__(self, source: AsyncIterator[Chunk]) -> None:
        self._source = source
        self._reading: asyncio.Task[Chunk | None] | None = None

    def __aiter__(self) -> AsyncIterator[Chunk]:
        return self

    async def _next(self) -> Chunk | None:
        return await anext(self._source, None)

    async def __anext__(self) -> Chunk:
        self._reading = self._reading or asyncio.create_task(self._next())
        chunk = await asyncio.shield(self._reading)
        if chunk is None:
            raise StopAsyncIteration
        self._reading = None
        return chunk

    async def aclose(self) -> None:
        if self._reading is not None:
            self._reading.cancel()
            await asyncio.gather(self._reading, return_exceptions=True)
        await _close(self._source)


async def _catch_up(reader: _Reader, built: ReplyBuilder) -> bool:
    """Read what's left for its token count. True if that got to the end."""
    try:
        async with asyncio.timeout(_CATCH_UP_S):
            async for chunk in reader:
                built.add(chunk)
    except (ProviderError, TimeoutError):
        return False
    return True


def _shape(chunk: Chunk, wants_usage: bool) -> Chunk:
    """OpenAI sends usage only on request, and then null on all but the last."""
    out = {k: v for k, v in chunk.items() if k != "usage"}
    return {**out, "usage": None} if wants_usage else out


async def _replay(
    reply: dict[str, Any], metadata: dict[str, Any], wants_usage: bool
) -> AsyncIterator[str]:
    for chunk in reply_to_chunks(reply):
        if chunk["choices"]:
            shaped = _shape(chunk, wants_usage)
            yield _event({**shaped, "prism_metadata": metadata})
        elif wants_usage:
            yield _event(chunk)
    yield _DONE


async def _relay(
    call: _Call,
    answer: Answer[AsyncIterator[Chunk]],
    messages: list[dict[str, Any]],
    params: dict[str, Any],
    cache_key: str,
    wants_usage: bool,
) -> AsyncIterator[str]:
    built = ReplyBuilder()
    reader = _Reader(answer.value)
    tier = params.get("service_tier")
    logged = False

    async def finish(
        status: int,
        usage: Usage | None,
        cost: Decimal | None,
        error: str | None,
        estimated: bool = False,
    ) -> None:
        nonlocal logged
        logged = True
        await call.finish(
            status,
            answer.route.provider,
            model=answer.route.model,
            attempts=answer.attempts,
            usage=usage,
            estimated=estimated,
            cost=cost,
            error=error,
        )

    async def finish_early(status: int, error: str, counted: bool = False) -> None:
        said = usage_from_openai(built.usage) if counted else None
        usage = said or _estimate(built, messages, params)
        cost = cost_of(answer.route, usage, built.service_tier or tier)
        await finish(status, usage, cost, error, estimated=said is None)

    metadata: dict[str, Any] | None = call.answer_metadata(answer)
    last: Chunk | None = None  # held back until the cost is known
    try:
        async for chunk in reader:
            built.add(chunk)
            if not chunk.get("choices"):
                continue
            out = _shape(chunk, wants_usage)
            if metadata:
                out["prism_metadata"], metadata = metadata, None
            if last:
                yield _event(last)
                last = None
            if any(c.get("finish_reason") for c in chunk["choices"]):
                last = out
            else:
                yield _event(out)

        usage = usage_from_openai(built.usage)
        cost = cost_of(answer.route, usage, built.service_tier or tier)
        await finish(200, usage, cost, None)
        if reply := built.reply():
            await _remember(cache_key, reply, answer.route)
        if last:
            totals = {**call.answer_metadata(answer), **call.totals(cost, usage)}
            yield _event({**last, "prism_metadata": totals})
        if wants_usage and built.usage:
            base = {k: v for k, v in (last or {}).items() if k != "prism_metadata"}
            yield _event({**base, "choices": [], "usage": built.usage})
        yield _DONE
    except ProviderError as exc:
        message = f"{answer.route.provider} {exc}"
        await finish_early(502, message)
        yield _event({"error": error_body(502, message)})
    finally:
        with anyio.CancelScope(shield=True):
            left, counted = not logged, False
            # Stopping the server can cut any of these short, but never the log.
            try:
                if left and not is_free(answer.route.provider):
                    counted = await _catch_up(reader, built)
            finally:
                try:
                    await reader.aclose()
                finally:
                    if left:
                        why = "the app hung up before the end"
                        await finish_early(_HUNG_UP, why, counted)


def _estimate(
    built: ReplyBuilder, messages: list[dict[str, Any]], params: dict[str, Any]
) -> Usage:
    """Roughly four characters a token, where the provider hasn't said."""
    written = built.characters // 4 + built.thinking_tokens
    said = usage_from_openai(built.usage)
    if said is None:
        return Usage(count(messages, params), written)
    return Usage(
        said.prompt_tokens,
        max(said.completion_tokens, written),
        said.cache_read_tokens,
        said.cache_write_tokens,
    )
