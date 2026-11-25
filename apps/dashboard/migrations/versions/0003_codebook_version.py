"""annotations.codebook_version

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-22
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Rows saved before codebook versions existed were made with version 1.
    with op.batch_alter_table("annotations") as batch:
        batch.add_column(
            sa.Column("codebook_version", sa.Integer(), server_default=sa.text("1"), nullable=False)
        )


def downgrade() -> None:
    with op.batch_alter_table("annotations") as batch:
        batch.drop_column("codebook_version")
