import asyncio
import logging

from fastapi import APIRouter, HTTPException
from redis.exceptions import RedisError
from sqlalchemy import text

from prism.core import redis_client as store
from prism.db.session import engine

logger = logging.getLogger(__name__)
router = APIRouter(tags=["operational"])


@router.get("/healthz")
async def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readiness() -> dict[str, str]:
    try:
        async with asyncio.timeout(5), engine.connect() as db:
            await db.execute(text("SELECT 1"))
    except Exception as exc:
        # Anyone can ask, so the details only go to the log.
        logger.warning("can't reach postgres: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail={"errors": ["postgres: unreachable"]}
        ) from exc

    try:
        await store.redis_client.ping()
    except (RedisError, OSError):
        # Still able to serve, without the cache and with a looser rate limit.
        return {"status": "degraded", "postgres": "ok", "redis": "down"}

    return {"status": "ready", "postgres": "ok", "redis": "ok"}
