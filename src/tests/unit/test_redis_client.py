import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from prism.core import redis_client


async def test_returns_none_and_stops_asking_while_redis_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def fail() -> str:
        nonlocal calls
        calls += 1
        raise RedisConnectionError("down")

    redis_client.redis_circuit.reset()
    assert [await redis_client.try_redis(fail) for _ in range(5)] == [None] * 5
    assert calls == 1
    redis_client.redis_circuit.reset()


async def test_other_errors_are_not_hidden() -> None:
    async def bug() -> str:
        raise ValueError("a bug")

    with pytest.raises(ValueError):
        await redis_client.try_redis(bug)


async def test_an_unreachable_redis_is_noticed_quickly() -> None:
    # 10.255.255.1 never answers, which is slower to notice than a refusal.
    client = redis_client.make_client("redis://10.255.255.1:6379")
    redis_client.redis_circuit.reset()
    start = time.perf_counter()
    assert await redis_client.try_redis(client.ping) is None
    assert time.perf_counter() - start < 2
    redis_client.redis_circuit.reset()
    await client.aclose()
