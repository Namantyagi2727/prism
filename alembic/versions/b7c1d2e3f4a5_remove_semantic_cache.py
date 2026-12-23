"""remove the semantic cache

Revision ID: b7c1d2e3f4a5
Revises: 5ed93aa332ed
Create Date: 2026-12-22 19:10:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7c1d2e3f4a5"
down_revision: str | None = "5ed93aa332ed"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A similar question isn't the same question, so a cache that matches on
    # similarity can return the wrong answer. Neither exists on new databases.
    op.execute("DROP TABLE IF EXISTS prompt_cache")
    op.execute("DROP EXTENSION IF EXISTS vector")


def downgrade() -> None:
    pass  # the cache was never used, so there is nothing to bring back
