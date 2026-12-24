"""Redis makes Prism faster. A request must never fail because it's down."""

import logging
from collections.abc import Awaitable, Callable

import redis.asyncio as aioredis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from prism.config import settings
from prism.core.circuit_breaker import CircuitBreaker

logger = logging.getLogger(__name__)


def make_client(url: str) -> aioredis.Redis:
    client: aioredis.Redis = aioredis.from_url(
        url,
        decode_responses=True,
        socket_connect_timeout=0.25,
        socket_timeout=0.5,
        # One more try, in case a pooled connection had gone stale.
        retry=Retry(NoBackoff(), 1),
    )
    return client


redis_client = make_client(settings.redis_url)

# After a failure, leave Redis alone for a few seconds, so that an outage
# doesn't add a timeout to every request.
redis_circuit = CircuitBreaker(failure_threshold=1, open_duration_s=5)


async def try_redis[T](call: Callable[[], Awaitable[T]]) -> T | None:
    """The result, or None if Redis isn't usable right now."""
    if not redis_circuit.allow("redis"):
        return None
    try:
        result = await call()
    except (RedisError, OSError, TimeoutError) as exc:
        redis_circuit.record_failure("redis")
        logger.warning("carrying on without Redis: %s", type(exc).__name__)
        return None
    except BaseException:
        redis_circuit.release("redis")
        raise
    redis_circuit.record_success("redis")
    return result
