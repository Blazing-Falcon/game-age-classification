"""baseline: games, screenshots, jobs, job_items, job_events, settings_kv

Revision ID: 0001
Revises:
Create Date: 2026-09-30

Timestamps are ISO 8601 UTC text (app.db.UTCDateTime stores them as VARCHAR(32)).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TIMESTAMP = sa.String(length=32)
FALSE = sa.text("0")
EMPTY_LIST = sa.text("'[]'")


def upgrade() -> None:
    op.create_table(
        "jobs",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(16), server_default=sa.text("'scrape'"), nullable=False),
        sa.Column("params", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), server_default=sa.text("'queued'"), nullable=False),
        sa.Column("requested_action", sa.String(8), nullable=True),
        sa.Column("stage", sa.String(16), nullable=True),
        sa.Column("progress", sa.JSON(), nullable=True),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", TIMESTAMP, nullable=False),
        sa.Column("started_at", TIMESTAMP, nullable=True),
        sa.Column("finished_at", TIMESTAMP, nullable=True),
        sa.Column("heartbeat_at", TIMESTAMP, nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_jobs_status", "jobs", ["status"])

    op.create_table(
        "settings_kv",
        sa.Column("key", sa.String(64), nullable=False),
        sa.Column("value", sa.JSON(), nullable=False),
        sa.Column("updated_at", TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("key"),
    )

    op.create_table(
        "games",
        sa.Column("appid", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("canonical_appid", sa.Integer(), nullable=True),
        sa.Column("name", sa.Text(), nullable=True),
        sa.Column("type", sa.String(32), nullable=True),
        sa.Column(
            "fetch_status", sa.String(16), server_default=sa.text("'pending'"), nullable=False
        ),
        sa.Column("fetch_error", sa.Text(), nullable=True),
        sa.Column("first_seen_at", TIMESTAMP, nullable=False),
        sa.Column("last_fetched_at", TIMESTAMP, nullable=True),
        sa.Column("last_job_id", sa.Integer(), nullable=True),
        sa.Column("steamspy_rank", sa.Integer(), nullable=True),
        sa.Column("steamspy_owners", sa.String(64), nullable=True),
        sa.Column("developers", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("publishers", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("genres", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("release_date_text", sa.String(64), nullable=True),
        sa.Column("release_date", sa.Date(), nullable=True),
        sa.Column("required_age", sa.Integer(), nullable=True),
        sa.Column("ratings_raw", sa.JSON(), nullable=True),
        sa.Column("pegi_rating", sa.String(16), nullable=True),
        sa.Column("pegi_descriptors", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("esrb_rating", sa.String(16), nullable=True),
        sa.Column("esrb_descriptors", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("esrb_interactive", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("igrs_steam_rating", sa.String(16), nullable=True),
        sa.Column("igrs_steam_descriptors", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("content_ids", sa.JSON(), server_default=EMPTY_LIST, nullable=False),
        sa.Column("content_notes", sa.Text(), nullable=True),
        sa.Column("is_explicit", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("is_blurred", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("label", sa.String(8), nullable=True),
        sa.Column("label_source", sa.String(8), nullable=True),
        sa.Column("label_conflict", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("label_status", sa.String(16), nullable=True),
        sa.Column("esrb_pending", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("n_screenshots_available", sa.Integer(), server_default=FALSE, nullable=False),
        sa.Column("n_screenshots_valid", sa.Integer(), server_default=FALSE, nullable=False),
        sa.Column("dev_group", sa.String(200), nullable=True),
        sa.Column("edition_group", sa.Integer(), nullable=True),
        sa.Column("duplicate_of", sa.Integer(), nullable=True),
        sa.Column("cv_group", sa.String(200), nullable=True),
        sa.Column("eligible_for_download", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("in_dataset", sa.Boolean(), server_default=FALSE, nullable=False),
        sa.Column("exclusion_reason", sa.String(32), nullable=True),
        sa.ForeignKeyConstraint(["last_job_id"], ["jobs.id"]),
        sa.PrimaryKeyConstraint("appid"),
    )
    for column in (
        "fetch_status",
        "in_dataset",
        "label",
        "label_conflict",
        "label_source",
        "name",
        "steamspy_rank",
    ):
        op.create_index(f"ix_games_{column}", "games", [column])

    op.create_table(
        "job_events",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("ts", TIMESTAMP, nullable=False),
        sa.Column("level", sa.String(8), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_job_events_job_id", "job_events", ["job_id", "id"])

    op.create_table(
        "job_items",
        sa.Column("job_id", sa.Integer(), nullable=False),
        sa.Column("appid", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column(
            "details_status", sa.String(16), server_default=sa.text("'pending'"), nullable=False
        ),
        sa.Column("attempts", sa.Integer(), server_default=FALSE, nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("job_id", "appid"),
    )
    op.create_index("ix_job_items_job_position", "job_items", ["job_id", "position"])
    op.create_index("ix_job_items_job_status", "job_items", ["job_id", "details_status"])

    op.create_table(
        "screenshots",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("appid", sa.Integer(), nullable=False),
        sa.Column("order_idx", sa.Integer(), nullable=False),
        sa.Column("steam_id", sa.Integer(), nullable=True),
        sa.Column("url_thumb", sa.Text(), nullable=False),
        sa.Column("url_full", sa.Text(), nullable=True),
        sa.Column(
            "download_status",
            sa.String(16),
            server_default=sa.text("'not_requested'"),
            nullable=False,
        ),
        sa.Column("download_error", sa.Text(), nullable=True),
        sa.Column("local_path", sa.Text(), nullable=True),
        sa.Column("bytes", sa.Integer(), nullable=True),
        sa.Column("downloaded_at", TIMESTAMP, nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("gray_std", sa.Float(), nullable=True),
        sa.Column("phash", sa.String(16), nullable=True),
        sa.Column("qa_status", sa.String(24), nullable=True),
        sa.ForeignKeyConstraint(["appid"], ["games.appid"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("appid", "order_idx", name="uq_screenshots_appid_order"),
    )
    op.create_index("ix_screenshots_appid", "screenshots", ["appid"])
    op.create_index("ix_screenshots_download_status", "screenshots", ["download_status"])
    op.create_index("ix_screenshots_qa_status", "screenshots", ["qa_status"])


def downgrade() -> None:
    op.drop_table("screenshots")
    op.drop_table("job_items")
    op.drop_table("job_events")
    op.drop_table("games")
    op.drop_table("settings_kv")
    op.drop_table("jobs")
