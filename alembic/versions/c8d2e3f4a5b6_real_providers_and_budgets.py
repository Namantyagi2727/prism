"""real providers, enforced budgets and fuller request logs

Revision ID: c8d2e3f4a5b6
Revises: b7c1d2e3f4a5
Create Date: 2026-12-22 20:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c8d2e3f4a5b6"
down_revision: str | None = "b7c1d2e3f4a5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "api_keys",
        sa.Column(
            "guardrail_mode", sa.String(), nullable=False, server_default="redact"
        ),
    )
    op.alter_column(
        "teams", "monthly_budget_usd", type_=sa.Numeric(12, 4), nullable=True
    )
    # 0 used to mean "no budget set". Now that budgets are enforced it would stop
    # every request, so those teams keep having no limit.
    op.execute(
        "UPDATE teams SET monthly_budget_usd = NULL WHERE monthly_budget_usd = 0"
    )

    op.alter_column("request_log", "cost_usd", type_=sa.Numeric(16, 10))
    op.add_column("request_log", sa.Column("real_model", sa.String()))
    op.add_column("request_log", sa.Column("cache_read_tokens", sa.Integer()))
    op.add_column("request_log", sa.Column("cache_write_tokens", sa.Integer()))
    op.add_column("request_log", sa.Column("error", sa.String()))
    op.add_column("request_log", sa.Column("attempts", postgresql.JSONB()))
    for name in ("streamed", "usage_estimated"):
        op.add_column(
            "request_log",
            sa.Column(name, sa.Boolean(), nullable=False, server_default=sa.false()),
        )

    op.create_table(
        "team_spend",
        sa.Column("team_id", sa.UUID(), sa.ForeignKey("teams.id"), primary_key=True),
        sa.Column("month", sa.Date(), primary_key=True),
        sa.Column("spent_usd", sa.Numeric(16, 10), nullable=False),
    )

    # Until now "openai" and "anthropic" were mocks, so what they logged was
    # never spent. Nothing real has to be carried over into team_spend.
    op.execute(
        "UPDATE request_log SET provider_used = 'mock-' || provider_used, cost_usd = 0 "
        "WHERE provider_used IN ('openai', 'anthropic')"
    )
    op.execute(
        "UPDATE model_routes SET provider = 'mock-openai', real_model = 'mock' "
        "WHERE virtual_model = 'mock-fast'"
    )
    # Real models need longer than mocks did, and Ollama may have to load first.
    op.execute(
        "UPDATE model_routes SET timeout_ms = 60000 WHERE virtual_model = 'fast'"
    )
    op.execute(
        "UPDATE model_routes SET real_model = 'claude-haiku-5-5' "
        "WHERE virtual_model = 'fast' AND provider = 'anthropic'"
    )


def _refuse_to_lose_anything() -> None:
    """The older tables have no place for these, and upgrading again would treat
    real spend as if it came from a mock and $0 budgets as no limit."""
    has = {
        "what teams have spent": "SELECT 1 FROM team_spend",
        "budgets of $0 or with fractions of a cent": (
            "SELECT 1 FROM teams WHERE monthly_budget_usd = 0 "
            "OR monthly_budget_usd <> round(monthly_budget_usd, 2)"
        ),
        "how each key treats personal data": (
            "SELECT 1 FROM api_keys WHERE guardrail_mode <> 'redact'"
        ),
    }
    db = op.get_bind()
    lost = [what for what, query in has.items() if db.scalar(sa.text(query))]
    if lost:
        raise RuntimeError(
            f"Going back would lose {', '.join(lost)}. "
            "Restore a backup from before the upgrade instead."
        )


def downgrade() -> None:
    _refuse_to_lose_anything()
    op.execute(
        "UPDATE model_routes SET real_model = 'claude-haiku-4-5-20251001' "
        "WHERE virtual_model = 'fast' AND provider = 'anthropic'"
    )
    op.execute(
        "UPDATE model_routes SET provider = 'openai', real_model = 'gpt-4o-mini' "
        "WHERE virtual_model = 'mock-fast'"
    )
    op.drop_table("team_spend")
    for name in (
        "usage_estimated",
        "streamed",
        "attempts",
        "error",
        "cache_write_tokens",
        "cache_read_tokens",
        "real_model",
    ):
        op.drop_column("request_log", name)
    op.alter_column("request_log", "cost_usd", type_=sa.Numeric(10, 6))
    op.execute(
        "UPDATE teams SET monthly_budget_usd = 0 WHERE monthly_budget_usd IS NULL"
    )
    op.alter_column(
        "teams", "monthly_budget_usd", type_=sa.Numeric(10, 2), nullable=False
    )
    op.drop_column("api_keys", "guardrail_mode")
