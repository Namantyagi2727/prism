"""Writes down every minute in which Prism is up.

The minutes go through Postgres, which Prism can't serve without. So a minute that
isn't there is one in which Prism couldn't have answered anyone.
"""

import asyncio
import logging
from datetime import UTC, datetime

import asyncpg
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from prism.config import settings
from prism.db.models import Heartbeat

logger = logging.getLogger(__name__)


class _Connection(asyncpg.Connection):  # type: ignore[misc]  # it has no types
    """Hangs up without saying goodbye.

    The usual way waits for Postgres to answer, also after a time limit has run
    out. So when Postgres hangs, a limit on its own wouldn't end anything.
    """

    async def close(self, *, timeout: float | None = None) -> None:
        self.terminate()


# For this and the status page. They open a connection each time and share none
# with the requests, so nothing that goes wrong here can use up theirs.
SideSession = async_sessionmaker(
    create_async_engine(
        settings.sqlalchemy_url,
        poolclass=NullPool,
        hide_parameters=True,
        connect_args={"connection_class": _Connection},
    )
)

# Short enough for several tries before a minute counts as missed.
_WRITE_S: float = 10
_RETRY_S = 5


def _now() -> datetime:
    return datetime.now(UTC)


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def keep_beating() -> None:
    """Runs as long as Prism does, through restarts and outages of Postgres."""
    failing = False
    while True:
        try:
            async with asyncio.timeout(_WRITE_S):
                await _beat()
        except Exception as exc:
            # Said once per outage, and without details that could name a host.
            if not failing:
                logger.warning(
                    "can't save that Prism is up, still trying: %s", type(exc).__name__
                )
            failing = True
            await _sleep(_RETRY_S)
            continue
        if failing:
            logger.info("saving that Prism is up works again")
        failing = False
        now = _now()
        await _sleep(60 - now.second - now.microsecond / 1_000_000)


async def _beat() -> None:
    await _write(_now().replace(second=0, microsecond=0))


async def _write(minute: datetime) -> None:
    async with SideSession() as db:
        # During a release two copies of Prism run, and both write this minute.
        await db.execute(
            insert(Heartbeat).values(minute=minute).on_conflict_do_nothing()
        )
        await db.commit()
