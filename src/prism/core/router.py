"""Tries each provider for a model in order until one answers."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Set
from dataclasses import dataclass
from typing import Any

from prism.config import settings
from prism.core.circuit_breaker import CircuitBreaker, circuit_breaker
from prism.observability.metrics import circuit_breaker_open
from prism.providers.anthropic_provider import AnthropicProvider
from prism.providers.base import (
    BaseProvider,
    ChatResult,
    Chunk,
    Message,
    ProviderError,
    UnsupportedFeature,
)
from prism.providers.mock_provider import MockProvider
from prism.providers.openai_compatible import OllamaProvider, OpenAICompatibleProvider

logger = logging.getLogger(__name__)

PROVIDERS: dict[str, BaseProvider] = {
    "ollama": OllamaProvider("ollama", f"{settings.ollama_base_url}/v1"),
    "openai": OpenAICompatibleProvider(
        "openai", settings.openai_base_url, settings.openai_api_key.get_secret_value()
    ),
    "anthropic": AnthropicProvider(
        settings.anthropic_api_key.get_secret_value(), settings.anthropic_base_url
    ),
    # Only the mock-* models route here.
    "mock-openai": MockProvider("mock-openai"),
    "mock-anthropic": MockProvider("mock-anthropic"),
}


# How long a stream may go quiet once it has started. Claude can think for
# minutes without sending anything the app would see, and by then it's too late
# to switch providers anyway.
_QUIET_LIMIT_S = 600


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    # For a whole reply, or when streaming, for the reply to start.
    timeout_ms: int = 600_000


@dataclass(frozen=True)
class Attempt:
    provider: str
    model: str
    outcome: str  # "answered", or what went wrong, in words an app can show
    latency_ms: int = 0
    abandoned: bool = False  # Prism stopped waiting, but it may still be charged


@dataclass(frozen=True)
class Answer[T]:
    value: T
    route: Route
    attempts: list[Attempt]
    ignored: tuple[str, ...]  # labels this provider has no place for

    @property
    def fallback_triggered(self) -> bool:
        return len(self.attempts) > 1


class RoutingFailed(Exception):
    def __init__(
        self,
        status: int,
        attempts: list[Attempt],
        field: str | None = None,
        said_no: Set[tuple[str, str]] = frozenset(),
    ) -> None:
        self.status = status
        # The providers and models that were called and refused the request. One
        # that Prism skipped never saw it, so it isn't here.
        self.said_no = said_no
        self.attempts = attempts
        self.field = field
        reasons = "; ".join(f"{a.provider} {a.outcome}" for a in attempts)
        super().__init__(reasons)


async def route(
    routes: list[Route],
    providers: Mapping[str, BaseProvider],
    messages: list[Message],
    params: Mapping[str, Any],
    cb: CircuitBreaker = circuit_breaker,
) -> Answer[ChatResult]:
    async def call(provider: BaseProvider, r: Route) -> ChatResult:
        try:
            async with asyncio.timeout(r.timeout_ms / 1000):
                return await provider.chat(messages, r.model, **params)
        except TimeoutError as exc:
            # Not `down`: it may just be a long reply, and one app asking for
            # those mustn't get the provider switched off for everyone.
            raise ProviderError("took too long to answer", abandoned=True) from exc

    answer = await _first_answer(routes, providers, messages, params, cb, call)
    cb.record_success(answer.route.provider)
    _show_circuit(answer.route.provider, cb)
    return answer


async def open_stream(
    routes: list[Route],
    providers: Mapping[str, BaseProvider],
    messages: list[Message],
    params: Mapping[str, Any],
    cb: CircuitBreaker = circuit_breaker,
) -> Answer[AsyncIterator[Chunk]]:
    """Wait for the first chunk, so there's still time to try someone else.

    The stream has to be read or closed. Its end tells the circuit breaker how
    the provider did.
    """

    async def call(provider: BaseProvider, r: Route) -> AsyncIterator[Chunk]:
        chunks = provider.stream(messages, r.model, **params)
        try:
            async with asyncio.timeout(r.timeout_ms / 1000):
                first = await anext(chunks)
        except StopAsyncIteration:
            raise ProviderError("sent an empty reply", down=True) from None
        except TimeoutError as exc:
            raise ProviderError(
                "took too long to start", down=True, abandoned=True
            ) from exc
        cb.record_start(r.provider)
        return _relay(first, chunks, r, cb)

    return await _first_answer(routes, providers, messages, params, cb, call)


async def _first_answer[T](
    routes: list[Route],
    providers: Mapping[str, BaseProvider],
    messages: list[Message],
    params: Mapping[str, Any],
    cb: CircuitBreaker,
    call: Callable[[BaseProvider, Route], Awaitable[T]],
) -> Answer[T]:
    attempts: list[Attempt] = []
    refused_field: str | None = None
    refused = unavailable = False
    said_no: set[tuple[str, str]] = set()

    for r in routes:
        started = time.perf_counter()

        def note(
            outcome: str,
            abandoned: bool = False,
            r: Route = r,
            started: float = started,
        ) -> None:
            ms = int((time.perf_counter() - started) * 1000)
            attempts.append(Attempt(r.provider, r.model, outcome, ms, abandoned))

        provider = providers.get(r.provider)
        if provider is None:
            note("isn't a provider Prism knows")
            continue
        if not provider.configured:
            note("has no API key set")
            continue
        try:
            ignored = provider.check(messages, r.model, params)
        except UnsupportedFeature as exc:
            refused, refused_field = True, refused_field or exc.field
            note(str(exc))
            continue
        except (KeyError, TypeError, AttributeError, ValueError):
            refused = True
            note("can't make sense of the request")
            continue
        if not cb.allow(r.provider):
            unavailable = True
            note("is being left alone after repeated failures")
            continue
        testing = cb.is_testing(r.provider)

        try:
            value = await call(provider, r)
        except ProviderError as exc:
            if exc.down:
                cb.record_failure(r.provider)
            elif exc.rejected:
                cb.record_success(r.provider)  # it's up, it just said no
            elif testing:
                cb.release(r.provider)
            if exc.rejected:
                refused = True
                said_no.add((r.provider, r.model))
            unavailable = unavailable or not exc.rejected
            note(str(exc), exc.abandoned)
        except Exception:
            # A bug in Prism, set off by this request. It says nothing about the
            # provider, so other apps should still get to use it.
            logger.exception("unexpected error from %s", r.provider)
            if testing:
                cb.release(r.provider)
            unavailable = True
            note("had an unexpected error")
        except BaseException:  # the app hung up, so nothing was learned
            if testing:
                cb.release(r.provider)
            raise
        else:
            note("answered")
            return Answer(value, r, attempts, ignored)
        finally:
            _show_circuit(r.provider, cb)

    # The app can fix a refused request. It can't fix a provider being down.
    status = 400 if refused and not unavailable else 503
    field = refused_field if status == 400 else None
    raise RoutingFailed(status, attempts, field, said_no)


async def _relay(
    first: Chunk, rest: AsyncIterator[Chunk], r: Route, cb: CircuitBreaker
) -> AsyncIterator[Chunk]:
    """Pass chunks on, making sure the reply really finishes."""
    chunk, finished = first, False
    try:
        while True:
            finished = finished or any(
                c.get("finish_reason") for c in chunk.get("choices") or []
            )
            yield chunk
            try:
                async with asyncio.timeout(_QUIET_LIMIT_S):
                    chunk = await anext(rest)
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise ProviderError("went quiet partway through", down=True) from exc
        if not finished:
            raise ProviderError("stopped before finishing its reply", down=True)
        cb.record_success(r.provider)
    except ProviderError as exc:
        if exc.down:
            cb.record_failure(r.provider)
        raise
    except Exception as exc:
        logger.exception("unexpected error in a stream from %s", r.provider)
        raise ProviderError("had an unexpected error") from exc
    finally:
        _show_circuit(r.provider, cb)
        close = getattr(rest, "aclose", None)
        if close is not None:
            await close()


def _show_circuit(provider: str, cb: CircuitBreaker) -> None:
    circuit_breaker_open.labels(provider=provider).set(float(cb.is_open(provider)))
