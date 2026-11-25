"""annotations and annotation_skips

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMP = sa.String(length=32)
FALSE = sa.text("0")


def upgrade() -> None:
    op.create_table(
        "annotations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("target_type", sa.String(16), nullable=False),
        sa.Column("target_id", sa.Integer(), nullable=False),
        sa.Column("appid", sa.Integer(), nullable=False),
        sa.Column("annotator", sa.String(64), server_default=sa.text("'owner'"), nullable=False),
        sa.Column("round", sa.Integer(), nullable=False),
        sa.Column("attributes", sa.JSON(), server_default=sa.text("'{}'"), nullable=False),
        sa.Column("visual_age_direct", sa.String(8), nullable=True),
        sa.Column("uncertain", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("recognized", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("edits", sa.Integer(), server_default=FALSE, nullable=False),
        sa.Column("created_at", TIMESTAMP, nullable=False),
        sa.Column("updated_at", TIMESTAMP, nullable=False),
        sa.ForeignKeyConstraint(["appid"], ["games.appid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "target_type", "target_id", "annotator", "round", name="uq_annotations_target"
        ),
    )
    op.create_index("ix_annotations_appid_round", "annotations", ["appid", "round"])

    op.create_table(
        "annotation_skips",
        sa.Column("annotator", sa.String(64), nullable=False),
        sa.Column("round", sa.Integer(), nullable=False),
        sa.Column("appid", sa.Integer(), nullable=False),
        sa.Column("skipped_at", TIMESTAMP, nullable=False),
        sa.ForeignKeyConstraint(["appid"], ["games.appid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("annotator", "round", "appid"),
    )


def downgrade() -> None:
    op.drop_table("annotation_skips")
    op.drop_table("annotations")
