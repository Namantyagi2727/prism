"""What requests cost, and what each team has spent this month."""

import asyncio
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from weakref import WeakKeyDictionary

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


class Hold:
    """Money set aside for a request that's still running.

    Counts for as long as someone holds on to it. So if a request ever ends without
    letting go, its team isn't locked out for good.
    """


@dataclass
class _Tab:
    """What a team owes that the database doesn't know about."""

    held: WeakKeyDictionary[Hold, Decimal] = field(default_factory=WeakKeyDictionary)
    # By month, and still counted while another attempt to save it is running.
    unsaved: defaultdict[date, Decimal] = field(
        default_factory=lambda: defaultdict(Decimal)
    )
    saving: list[dict[date, Decimal]] = field(default_factory=list)
    # Between reading what was spent and setting more aside, no request may finish.
    # It would be in neither of the two.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def owed(self, month: date) -> Decimal:
        amounts = (part.get(month, Decimal(0)) for part in (self.unsaved, *self.saving))
        return sum(amounts, Decimal(0))


_tabs: defaultdict[uuid.UUID, _Tab] = defaultdict(_Tab)


async def hold(
    team_id: uuid.UUID, budget: Decimal, estimate: Decimal
) -> tuple[Hold | None, Decimal]:
    """Set the estimate aside, or None if the team's running requests may already
    use up the budget. Also says what's been spent.

    A request on its own only needs something to be left, since nobody knows
    beforehand what it costs.
    """
    tab = _tabs[team_id]
    async with tab.lock:
        async with AsyncSessionLocal() as db:
            spent = await spent_this_month(db, team_id)
        held = sum(tab.held.values(), Decimal(0))
        if spent >= budget or (held and spent + held + estimate > budget):
            return None, spent
        mine = Hold()
        tab.held[mine] = estimate
        return mine, spent


async def let_go(team_id: uuid.UUID, mine: Hold) -> None:
    """Called once the real cost is saved."""
    tab = _tabs[team_id]
    async with tab.lock:
        tab.held.pop(mine, None)


async def spent_this_month(db: AsyncSession, team_id: uuid.UUID) -> Decimal:
    month = _this_month()
    # Read first. If it's saved meanwhile, it counts twice for a moment and not
    # never.
    owed = _tabs[team_id].owed(month)
    spent = await db.scalar(
        select(TeamSpend.spent_usd).where(
            TeamSpend.team_id == team_id, TeamSpend.month == month
        )
    )
    return (spent or Decimal(0)) + owed


async def record(log: RequestLog, team_id: uuid.UUID, spent: Decimal) -> None:
    """Save the log line and add to what the team has spent, both or neither."""
    # Together with what couldn't be saved before.
    tab = _tabs[team_id]
    before = dict(tab.unsaved)
    tab.unsaved.clear()
    tab.saving.append(before)
    amounts = {**before, _this_month(): spent + before.get(_this_month(), Decimal(0))}
    saved = False
    try:
        async with AsyncSessionLocal() as db:
            db.add(log)
            for month, amount in sorted(amounts.items()):
                if not amount:
                    continue
                row = insert(TeamSpend).values(
                    team_id=team_id, month=month, spent_usd=amount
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
        saved = True
    except Exception:
        # The reply is already paid for, so the app should still get it.
        logger.exception("couldn't save a request log")
    finally:
        # The money goes on counting, or a full disk would mean no limit at all.
        if not saved:
            for month, amount in amounts.items():
                tab.unsaved[month] += amount
        tab.saving.remove(before)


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
