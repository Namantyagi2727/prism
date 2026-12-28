"""What requests cost, and what each team has spent this month."""

import asyncio
import logging
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from prism.config import OPENAI_URL, settings
from prism.core.cost import calculate_cost, is_free
from prism.core.router import Route
from prism.db.models import RequestLog, Team, TeamSpend
from prism.db.session import AsyncSessionLocal
from prism.observability.metrics import spent_this_month_usd
from prism.providers.base import Usage

logger = logging.getLogger(__name__)


# What OpenAI calls its normal service. Its others cost more or less than that,
# and prices.toml only has the normal prices.
STANDARD_TIERS = (None, "auto", "default")


def cost_of(
    route: Route, usage: Usage | None, tier: str | None = None
) -> Decimal | None:
    """In US dollars, or None when the price or the token count isn't known."""
    if is_free(route.provider):
        return Decimal(0)
    if usage is None or tier not in STANDARD_TIERS:
        return None
    # Another service can use the same model names and charge something else.
    if (
        route.provider == "openai"
        and settings.openai_base_url.rstrip("/") != OPENAI_URL
    ):
        return None
    return calculate_cost(
        route.provider,
        route.model,
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
    )


def budget_of(team: Team) -> Decimal | None:
    """What the team may spend in a month, or None for no limit."""
    limits = (team.monthly_budget_usd, settings.max_team_budget_usd)
    return min((limit for limit in limits if limit is not None), default=None)


def _this_month() -> date:
    return datetime.now(UTC).date().replace(day=1)


async def spent_this_month(db: AsyncSession, team_id: uuid.UUID) -> Decimal:
    spent = await db.scalar(
        select(TeamSpend.spent_usd).where(
            TeamSpend.team_id == team_id, TeamSpend.month == _this_month()
        )
    )
    return spent or Decimal(0)


async def record(log: RequestLog, team_id: uuid.UUID, spent: Decimal) -> None:
    """Save the log line and add to what the team has spent, both or neither."""
    try:
        async with AsyncSessionLocal() as db:
            db.add(log)
            if spent:
                row = insert(TeamSpend).values(
                    team_id=team_id, month=_this_month(), spent_usd=spent
                )
                await db.execute(
                    row.on_conflict_do_update(
                        index_elements=[TeamSpend.team_id, TeamSpend.month],
                        set_={
                            "spent_usd": TeamSpend.spent_usd + row.excluded.spent_usd
                        },
                    )
                )
            await db.commit()
    except Exception:
        # The reply is already paid for, so the app should still get it.
        logger.exception("couldn't save a request log")


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def note_spending() -> None:
    async with AsyncSessionLocal() as db:
        spent = await db.scalar(
            select(func.sum(TeamSpend.spent_usd)).where(
                TeamSpend.month == _this_month()
            )
        )
    spent_this_month_usd.set(float(spent or 0))


async def keep_noting_spending() -> None:
    """For the alert. The counters start again with Prism, and this one doesn't."""
    while True:
        try:
            await note_spending()
        except Exception as exc:
            logger.warning("can't read what was spent: %s", type(exc).__name__)
        await _sleep(60)
