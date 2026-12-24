"""Answers an identical request again without calling a provider."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from prism.core import redis_client as store

_TTL_S = 3600


def exact_cache_key(
    team_id: str,
    model: str,
    messages: list[dict[str, Any]],
    params: Mapping[str, Any],
) -> str:
    """Covers everything that can change the reply. Teams never share entries."""
    payload = json.dumps([team_id, model, messages, params], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


async def get_exact(key: str) -> dict[str, Any] | None:
    value = await store.try_redis(lambda: store.redis_client.get(f"cache:exact:{key}"))
    return None if value is None else dict(json.loads(value))


async def set_exact(key: str, entry: dict[str, Any]) -> None:
    value = json.dumps(entry)
    await store.try_redis(
        lambda: store.redis_client.set(f"cache:exact:{key}", value, ex=_TTL_S)
    )
