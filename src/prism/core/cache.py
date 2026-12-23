import hashlib
import json

from prism.core.redis_client import redis_client


def exact_cache_key(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def get_exact(key: str) -> str | None:
    value = await redis_client.get(f"cache:exact:{key}")
    return str(value) if value is not None else None


async def set_exact(key: str, response: str, ttl_s: int = 3600) -> None:
    await redis_client.set(f"cache:exact:{key}", response, ex=ttl_s)
