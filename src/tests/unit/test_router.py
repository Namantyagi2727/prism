import asyncio
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest
from prometheus_client import REGISTRY

from prism.core.circuit_breaker import CircuitBreaker
from prism.core.router import Route, RoutingFailed, open_stream, route
from prism.providers.base import (
    BaseProvider,
    ChatResult,
    Chunk,
    Message,
    ProviderError,
    UnsupportedFeature,
    Usage,
)

MESSAGES = [{"role": "user", "content": "hi"}]


def _chunk(text: str = "", finish: str | None = None) -> Chunk:
    return {
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}]
    }


class _Provider(BaseProvider):
    """Answers, or fails with `error`, before or partway through a stream."""

    def __init__(
        self,
        error: BaseException | None = None,
        *,
        chunks: list[Chunk] | None = None,
        delay_s: float = 0,
        lacks: str = "",
        configured: bool = True,
    ) -> None:
        self.name = "test"
        self.error = error
        self.chunks = (
            [_chunk("ok"), _chunk(finish="stop")] if chunks is None else chunks
        )
        self.delay_s = delay_s
        self.lacks = lacks
        self.calls = 0
        self._is_configured = configured

    @property
    def configured(self) -> bool:
        return self._is_configured

    def check(
        self, messages: list[Message], model: str, params: Mapping[str, Any]
    ) -> tuple[str, ...]:
        if self.lacks in params:
            raise UnsupportedFeature(self.name, self.lacks)
        return ()

    async def chat(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> ChatResult:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        if self.error:
            raise self.error
        raw = {"choices": [{"message": {"content": "ok"}}]}
        return ChatResult(raw=raw, usage=Usage(5, 3))

    async def stream(
        self, messages: list[Message], model: str, /, **params: Any
    ) -> AsyncIterator[Chunk]:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        if self.error and not self.chunks:
            raise self.error
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error


DOWN = ProviderError("couldn't be reached", down=True)
REFUSED = ProviderError("refused the request: too long", rejected=True)
ROUTES = [Route("a", "model-a"), Route("b", "model-b")]


async def _route(
    a: _Provider,
    b: _Provider,
    params: dict[str, Any] | None = None,
    cb: CircuitBreaker | None = None,
) -> Any:
    return await route(
        ROUTES, {"a": a, "b": b}, MESSAGES, params or {}, cb or CircuitBreaker()
    )


async def test_uses_first_provider_when_healthy() -> None:
    answer = await _route(_Provider(), _Provider())
    assert answer.route.provider == "a"
    assert answer.fallback_triggered is False


@pytest.mark.parametrize("error", [DOWN, REFUSED, RuntimeError("a bug")])
async def test_falls_back_on_failure(error: Exception) -> None:
    answer = await _route(_Provider(error), _Provider())
    assert answer.route.provider == "b"
    assert answer.fallback_triggered is True
    assert [a.provider for a in answer.attempts] == ["a", "b"]


async def test_503_when_all_fail_says_why() -> None:
    with pytest.raises(RoutingFailed) as exc:
        await _route(
            _Provider(DOWN), _Provider(ProviderError("is overloaded", down=True))
        )
    assert exc.value.status == 503
    assert "a couldn't be reached" in str(exc.value)
    assert "b is overloaded" in str(exc.value)


async def test_an_unexpected_error_does_not_leak_its_text() -> None:
    with pytest.raises(RoutingFailed) as exc:
        await _route(_Provider(RuntimeError("secret detail")), _Provider(DOWN))
    assert "secret detail" not in str(exc.value)


async def test_a_provider_that_cannot_honour_a_field_is_skipped_untouched() -> None:
    a = _Provider(lacks="seed")
    answer = await _route(a, _Provider(), {"seed": 1})
    assert answer.route.provider == "b"
    assert a.calls == 0


async def test_400_naming_the_field_when_nobody_can_honour_it() -> None:
    b = _Provider(configured=False)
    with pytest.raises(RoutingFailed) as exc:
        await _route(_Provider(lacks="seed"), b, {"seed": 1})
    assert (exc.value.status, exc.value.field) == (400, "seed")


async def test_refused_requests_do_not_open_the_circuit() -> None:
    a, cb = _Provider(REFUSED), CircuitBreaker()
    for _ in range(5):
        await _route(a, _Provider(), cb=cb)
    assert a.calls == 5


async def test_skips_open_circuit() -> None:
    a, cb = _Provider(DOWN), CircuitBreaker()
    for _ in range(5):
        assert (await _route(a, _Provider(), cb=cb)).fallback_triggered
    assert a.calls == 3


async def test_half_open_sends_one_request_even_under_load() -> None:
    cb = CircuitBreaker(open_duration_s=0.05)
    for _ in range(3):
        cb.record_failure("a")
    await asyncio.sleep(0.06)
    a = _Provider(delay_s=0.02)
    answers = await asyncio.gather(*(_route(a, _Provider(), cb=cb) for _ in range(10)))
    assert a.calls == 1
    assert sorted(x.route.provider for x in answers) == ["a"] + ["b"] * 9


async def test_a_cancelled_test_request_gives_its_slot_back() -> None:
    cb = CircuitBreaker(open_duration_s=0.01)
    for _ in range(3):
        cb.record_failure("a")
    await asyncio.sleep(0.02)
    task = asyncio.create_task(_route(_Provider(delay_s=5), _Provider(), cb=cb))
    await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert cb.allow("a") is True


async def test_each_route_has_its_own_time_limit() -> None:
    routes = [Route("a", "m", timeout_ms=30), Route("b", "m", timeout_ms=5000)]
    providers = {"a": _Provider(delay_s=5), "b": _Provider(delay_s=0.05)}
    start = time.perf_counter()
    answer = await route(routes, providers, MESSAGES, {}, CircuitBreaker())
    assert answer.route.provider == "b"
    assert answer.attempts[0].outcome == "took too long to answer"
    assert time.perf_counter() - start < 1


# --- streaming ---


async def _open(a: _Provider, b: _Provider, cb: CircuitBreaker | None = None) -> Any:
    return await open_stream(
        ROUTES, {"a": a, "b": b}, MESSAGES, {}, cb or CircuitBreaker()
    )


async def test_stream_falls_back_until_the_first_chunk() -> None:
    answer = await _open(_Provider(DOWN, chunks=[]), _Provider())
    assert answer.route.provider == "b"
    assert [c async for c in answer.value] == [_chunk("ok"), _chunk(finish="stop")]


async def test_stream_that_breaks_partway_raises_and_counts_as_a_failure() -> None:
    cb = CircuitBreaker(failure_threshold=1)
    answer = await _open(_Provider(DOWN, chunks=[_chunk("part")]), _Provider(), cb)
    with pytest.raises(ProviderError):
        [c async for c in answer.value]
    assert cb.is_open("a")


async def test_stream_that_just_stops_is_an_error_not_a_short_answer() -> None:
    answer = await _open(_Provider(chunks=[_chunk("part")]), _Provider())
    with pytest.raises(ProviderError):
        [c async for c in answer.value]


async def test_empty_stream_falls_back() -> None:
    answer = await _open(_Provider(chunks=[]), _Provider())
    assert answer.route.provider == "b"


async def test_a_provider_that_breaks_every_stream_gets_skipped() -> None:
    cb, a = CircuitBreaker(), _Provider(DOWN, chunks=[_chunk("part")])
    for _ in range(3):
        answer = await _open(a, _Provider(), cb)
        with pytest.raises(ProviderError):
            [c async for c in answer.value]
    assert (await _open(a, _Provider(), cb)).route.provider == "b"


async def test_a_slow_reader_does_not_keep_a_recovered_provider_off() -> None:
    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.01)
    cb.record_failure("a")
    await asyncio.sleep(0.02)
    reading = await _open(_Provider(), _Provider(), cb)
    await anext(reading.value)  # and then nothing, but the app stays connected
    others = [await _open(_Provider(), _Provider(), cb) for _ in range(3)]
    assert {x.route.provider for x in [reading, *others]} == {"a"}


async def test_hanging_up_on_an_older_stream_leaves_the_test_slot_alone() -> None:
    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    older = await _open(_Provider(), _Provider(), cb)
    await anext(older.value)
    cb.record_failure("a")
    await asyncio.sleep(0.06)
    assert cb.allow("a") is True  # someone else's test request
    await older.value.aclose()
    assert cb.allow("a") is False


async def test_giving_up_on_an_older_request_leaves_the_test_slot_alone() -> None:
    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    older = asyncio.create_task(_route(_Provider(delay_s=5), _Provider(), cb=cb))
    await asyncio.sleep(0.01)
    cb.record_failure("a")
    await asyncio.sleep(0.06)
    assert cb.allow("a") is True
    older.cancel()
    await asyncio.gather(older, return_exceptions=True)
    assert cb.allow("a") is False


async def test_a_pause_inside_a_stream_is_not_a_timeout() -> None:
    # Claude can think for minutes after its first event without sending text.
    class Thinker(_Provider):
        async def stream(
            self, messages: list[Message], model: str, /, **params: Any
        ) -> AsyncIterator[Chunk]:
            yield _chunk("")
            await asyncio.sleep(0.1)
            yield _chunk("ok", "stop")

    routes = [Route("a", "m", timeout_ms=30)]
    answer = await open_stream(routes, {"a": Thinker()}, MESSAGES, {}, CircuitBreaker())
    assert len([c async for c in answer.value]) == 2


async def test_an_unexpected_error_inside_a_stream_is_a_provider_error() -> None:
    bug = RuntimeError("secret detail")
    answer = await _open(_Provider(bug, chunks=[_chunk("part")]), _Provider())
    with pytest.raises(ProviderError) as exc:
        [c async for c in answer.value]
    assert "secret detail" not in str(exc.value)


async def test_a_long_reply_does_not_block_the_provider_for_others() -> None:
    cb = CircuitBreaker(failure_threshold=1)
    routes = [Route("a", "m", timeout_ms=20)]
    with pytest.raises(RoutingFailed):
        await route(routes, {"a": _Provider(delay_s=5)}, MESSAGES, {}, cb)
    assert cb.allow("a") is True


async def test_a_bug_in_prism_does_not_block_the_provider_for_others() -> None:
    # An odd request can trip Prism itself. That says nothing about the provider.
    cb = CircuitBreaker(failure_threshold=1)
    await _route(_Provider(RuntimeError("bug")), _Provider(), cb=cb)
    answer = await _open(
        _Provider(RuntimeError("bug"), chunks=[_chunk("part")]), _Provider(), cb
    )
    with pytest.raises(ProviderError):
        [c async for c in answer.value]
    assert cb.allow("a") is True


@pytest.mark.parametrize("opens", [route, open_stream])
async def test_a_request_prism_gave_up_on_is_marked(opens: Any) -> None:
    # The provider may still charge for it.
    routes = [Route("a", "m", timeout_ms=20), Route("b", "m")]
    providers = {"a": _Provider(delay_s=5), "b": _Provider()}
    answer = await opens(routes, providers, MESSAGES, {}, CircuitBreaker())
    assert [x.abandoned for x in answer.attempts] == [True, False]


@pytest.mark.parametrize("opens", [route, open_stream])
@pytest.mark.parametrize(
    ("error", "said_no", "status"),
    [
        (REFUSED, {("a", "model-a")}, 400),
        (DOWN, set(), 503),
        (RuntimeError("a bug"), set(), 503),
    ],
)
async def test_only_a_provider_that_was_called_counts_as_saying_no(
    opens: Any, error: Exception, said_no: set[tuple[str, str]], status: int
) -> None:
    b = _Provider(lacks="seed")  # skipped, so it never saw the messages
    providers = {"a": _Provider(error, chunks=[]), "b": b}
    with pytest.raises(RoutingFailed) as exc:
        await opens(ROUTES, providers, MESSAGES, {"seed": 1}, CircuitBreaker())
    assert exc.value.said_no == said_no
    assert exc.value.status == status
    assert b.calls == 0


async def test_an_unknown_provider_never_claims_the_test_slot() -> None:
    cb = CircuitBreaker(open_duration_s=0.01)
    for _ in range(3):
        cb.record_failure("missing")
    await asyncio.sleep(0.02)
    routes = [Route("missing", "m"), Route("b", "m")]
    answer = await route(routes, {"b": _Provider()}, MESSAGES, {}, cb)
    assert answer.route.provider == "b"
    assert cb.allow("missing") is True


async def test_the_open_circuit_metric_follows_the_circuit() -> None:
    def metric() -> float | None:
        return REGISTRY.get_sample_value(
            "prism_circuit_breaker_open", {"provider": "metered"}
        )

    async def ask(provider: _Provider) -> None:
        routes = [Route("metered", "m"), Route("b", "m")]
        await route(routes, {"metered": provider, "b": _Provider()}, MESSAGES, {}, cb)

    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    await ask(_Provider(ProviderError("couldn't be reached", down=True)))
    assert metric() == 1
    await ask(_Provider())  # skipped, still open
    assert metric() == 1
    await asyncio.sleep(0.06)
    await ask(_Provider())
    assert metric() == 0
