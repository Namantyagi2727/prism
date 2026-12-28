"""note which summary a chat was last sent with

Revision ID: e4f5a6b7c8d9
Revises: d3e4f5a6b7c8
Create Date: 2026-12-27 23:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e4f5a6b7c8d9"
down_revision: str | None = "d3e4f5a6b7c8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Empty means sent whole. A chat resumed before this is sent whole until it
    # goes cold again, and then gets its summary back.
    op.add_column("chat_visits", sa.Column("summary", sa.String()))


def downgrade() -> None:
    op.drop_column("chat_visits", "summary")
