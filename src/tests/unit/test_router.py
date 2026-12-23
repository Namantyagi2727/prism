import asyncio

import pytest
from prometheus_client import REGISTRY

from prism.core.circuit_breaker import CircuitBreaker
from prism.core.router import route
from prism.providers.base import BaseProvider, ChatResult


class _AlwaysFailProvider(BaseProvider):
    async def chat(
        self, messages: list[dict[str, str]], model: str, **kwargs: object
    ) -> ChatResult:
        raise RuntimeError("provider down")


class _SucceedProvider(BaseProvider):
    async def chat(
        self, messages: list[dict[str, str]], model: str, **kwargs: object
    ) -> ChatResult:
        return ChatResult(
            content="ok",
            prompt_tokens=5,
            completion_tokens=3,
            raw={"choices": [{"message": {"content": "ok"}}]},
        )


@pytest.mark.asyncio
async def test_uses_first_provider_when_healthy() -> None:
    providers = {"succeed": _SucceedProvider()}
    routes = [("succeed", "model-a", 1)]
    result, provider, model, fallback = await route(
        routes,
        providers,
        [{"role": "user", "content": "hi"}],
        0.7,
        cb=CircuitBreaker(),
    )
    assert provider == "succeed"
    assert fallback is False


@pytest.mark.asyncio
async def test_falls_back_on_failure() -> None:
    providers: dict[str, BaseProvider] = {
        "fail": _AlwaysFailProvider(),
        "succeed": _SucceedProvider(),
    }
    routes = [("fail", "model-a", 1), ("succeed", "model-b", 2)]
    result, provider, model, fallback = await route(
        routes,
        providers,
        [{"role": "user", "content": "hi"}],
        0.7,
        cb=CircuitBreaker(),
    )
    assert provider == "succeed"
    assert fallback is True


@pytest.mark.asyncio
async def test_raises_503_when_all_fail() -> None:
    from fastapi import HTTPException

    providers: dict[str, BaseProvider] = {"fail": _AlwaysFailProvider()}
    routes = [("fail", "model-a", 1)]
    with pytest.raises(HTTPException) as exc_info:
        await route(
            routes,
            providers,
            [{"role": "user", "content": "hi"}],
            0.7,
            cb=CircuitBreaker(),
        )
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_skips_open_circuit() -> None:
    cb = CircuitBreaker()
    for _ in range(3):
        cb.record_failure("fail")

    providers: dict[str, BaseProvider] = {
        "fail": _AlwaysFailProvider(),
        "succeed": _SucceedProvider(),
    }
    routes = [("fail", "model-a", 1), ("succeed", "model-b", 2)]
    result, provider, model, fallback = await route(
        routes,
        providers,
        [{"role": "user", "content": "hi"}],
        0.7,
        cb=cb,
    )
    assert provider == "succeed"
    assert fallback is True


class _SlowProvider(_SucceedProvider):
    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.calls = 0

    async def chat(
        self, messages: list[dict[str, str]], model: str, **kwargs: object
    ) -> ChatResult:
        self.calls += 1
        await asyncio.sleep(self.delay_s)
        return await super().chat(messages, model, **kwargs)


async def _ask(first: BaseProvider, cb: CircuitBreaker) -> str:
    """Route to `first`, then to a healthy backup. Returns who answered."""
    providers = {"first": first, "backup": _SucceedProvider()}
    routes = [("first", "model-a", 1), ("backup", "model-b", 2)]
    _, provider, _, _ = await route(
        routes, providers, [{"role": "user", "content": "hi"}], 0.7, cb=cb
    )
    return provider


async def _half_open(name: str = "first") -> CircuitBreaker:
    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    cb.record_failure(name)
    await asyncio.sleep(0.06)
    return cb


async def test_half_open_sends_one_of_many_requests_to_the_provider() -> None:
    cb = await _half_open()
    first = _SlowProvider(delay_s=0.02)
    answered = await asyncio.gather(*(_ask(first, cb) for _ in range(10)))
    assert first.calls == 1
    assert sorted(answered) == ["backup"] * 9 + ["first"]
    assert await _ask(first, cb) == "first"  # the test worked, so it's closed


async def test_cancelled_test_request_frees_the_slot() -> None:
    cb = await _half_open()
    first = _SlowProvider(delay_s=5)
    test_request = asyncio.create_task(_ask(first, cb))
    await asyncio.sleep(0.01)
    assert first.calls == 1
    assert cb.allow("first") is False  # the slot is taken

    test_request.cancel()
    await asyncio.gather(test_request, return_exceptions=True)
    assert cb.allow("first") is True


async def test_cancelling_an_older_request_leaves_the_slot_alone() -> None:
    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    older = asyncio.create_task(_ask(_SlowProvider(delay_s=5), cb))
    await asyncio.sleep(0.01)
    cb.record_failure("first")
    await asyncio.sleep(0.06)
    assert cb.allow("first") is True  # someone else's test request

    older.cancel()
    await asyncio.gather(older, return_exceptions=True)
    assert cb.allow("first") is False


async def test_unknown_provider_does_not_claim_the_test_slot() -> None:
    cb = await _half_open("missing")
    routes = [("missing", "model-a", 1), ("backup", "model-b", 2)]
    _, provider, _, fallback = await route(
        routes, {"backup": _SucceedProvider()}, [], 0.7, cb=cb
    )
    assert (provider, fallback) == ("backup", True)
    assert cb.allow("missing") is True


async def test_open_metric_follows_the_circuit() -> None:
    def metric() -> float | None:
        return REGISTRY.get_sample_value(
            "prism_circuit_breaker_open", {"provider": "first"}
        )

    cb = CircuitBreaker(failure_threshold=1, open_duration_s=0.05)
    await _ask(_AlwaysFailProvider(), cb)
    assert metric() == 1
    await _ask(_SucceedProvider(), cb)  # skipped, still open
    assert metric() == 1
    await asyncio.sleep(0.06)
    assert cb.allow("first") is True
    await _ask(_SucceedProvider(), cb)  # skipped, the test isn't back yet
    assert metric() == 1
    cb.release("first")
    await _ask(_SucceedProvider(), cb)
    assert metric() == 0
