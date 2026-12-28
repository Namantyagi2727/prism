"""note every minute Prism is up, for the status page

Revision ID: f5a6b7c8d9e0
Revises: e4f5a6b7c8d9
Create Date: 2026-12-28 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f5a6b7c8d9e0"
down_revision: str | None = "e4f5a6b7c8d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "heartbeats",
        sa.Column("minute", sa.DateTime(timezone=True), primary_key=True),
    )
    # The page asks about the last day all the time. Without this, each time
    # would mean reading the whole log.
    op.create_index("ix_request_log_created_at", "request_log", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_request_log_created_at", "request_log")
    # The uptime so far is lost, and counting starts again.
    op.drop_table("heartbeats")
