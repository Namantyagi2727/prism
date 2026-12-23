"""add prompt cache table (since removed)

This used to create a table for a semantic cache, which needed the pgvector
extension. The cache is gone, so on a new database there is nothing to do.
Databases that already ran the original are cleaned up by b7c1d2e3f4a5.

Revision ID: 8f1e83c1f053
Revises: 32feb0b2b4ed
Create Date: 2026-07-12 12:41:58.553596

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "8f1e83c1f053"
down_revision: str | None = "32feb0b2b4ed"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
