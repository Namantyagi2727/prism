"""resume cold chats from a summary

Revision ID: d3e4f5a6b7c8
Revises: c8d2e3f4a5b6
Create Date: 2026-12-23 15:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d3e4f5a6b7c8"
down_revision: str | None = "c8d2e3f4a5b6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "api_keys",
        sa.Column("resume_mode", sa.String(), nullable=False, server_default="off"),
    )
    op.add_column(
        "request_log",
        sa.Column("purpose", sa.String(), nullable=False, server_default="chat"),
    )
    op.add_column("request_log", sa.Column("resume", postgresql.JSONB()))

    op.create_table(
        "chat_visits",
        sa.Column("fingerprint", sa.String(), primary_key=True),
        sa.Column("team_id", sa.UUID(), sa.ForeignKey("teams.id"), nullable=False),
        sa.Column("follows", sa.String()),
        sa.Column("messages", sa.Integer(), nullable=False),
        sa.Column("provider", sa.String(), nullable=False),
        sa.Column("real_model", sa.String(), nullable=False),
        sa.Column("scale", sa.Float(), nullable=False),
        sa.Column("warm_gap_s", sa.Float(), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chat_visits_used_at", "chat_visits", ["used_at"])
    op.create_table(
        "chat_summaries",
        sa.Column("covers", sa.String(), primary_key=True),
        sa.Column("team_id", sa.UUID(), sa.ForeignKey("teams.id"), nullable=False),
        sa.Column("cut", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("written_by", sa.String(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(16, 10)),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chat_summaries_used_at", "chat_summaries", ["used_at"])


def downgrade() -> None:
    # Nothing here can't be written again. Chats go back to being sent whole.
    op.drop_table("chat_summaries")
    op.drop_table("chat_visits")
    op.drop_column("request_log", "resume")
    op.drop_column("request_log", "purpose")
    op.drop_column("api_keys", "resume_mode")
