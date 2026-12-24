import time
import uuid

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from prism.api.errors import ApiError
from prism.core import redis_client as store
from prism.core.security import hash_key
from prism.db.models import ApiKey
from prism.db.session import get_db

_bearer = HTTPBearer()

# Counts for the current minute, used only while Redis is down. Each Prism
# process then keeps its own count.
_local_counts: dict[str, int] = {}


def rate_limit_key(api_key_id: uuid.UUID, minute: int) -> str:
    return f"rl:{api_key_id}:{minute}"


async def _count_request(api_key_id: uuid.UUID, minute: int) -> int:
    key = rate_limit_key(api_key_id, minute)

    async def count() -> int:
        async with store.redis_client.pipeline() as pipe:
            pipe.incr(key)
            pipe.expire(key, 60)
            results = await pipe.execute()
        return int(results[0])

    counted = await store.try_redis(count)
    if counted is not None:
        return counted
    for old in [k for k in _local_counts if not k.endswith(f":{minute}")]:
        del _local_counts[old]
    _local_counts[key] = _local_counts.get(key, 0) + 1
    return _local_counts[key]


async def validate_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    db: AsyncSession = Depends(get_db),
) -> ApiKey:
    result = await db.execute(
        select(ApiKey)
        .options(joinedload(ApiKey.team))
        .where(
            ApiKey.key_hash == hash_key(credentials.credentials),
            ApiKey.is_active.is_(True),
        )
    )
    api_key = result.scalar_one_or_none()
    if api_key is None:
        raise ApiError(401, "Invalid or revoked API key", "invalid_api_key")

    now = time.time()
    if await _count_request(api_key.id, int(now // 60)) > api_key.rate_limit_rpm:
        raise ApiError(
            429,
            f"Rate limit exceeded: {api_key.rate_limit_rpm} requests a minute",
            "rate_limit_exceeded",
            headers={"Retry-After": str(60 - int(now % 60))},
        )
    return api_key
