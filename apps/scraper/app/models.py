"""SQLAlchemy models for the tables in SPEC section 9."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Date,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.db import UTCDateTime

FALSE = text("0")
ZERO = text("0")
EMPTY_LIST = text("'[]'")


class Base(DeclarativeBase):
    pass


class Game(Base):
    __tablename__ = "games"

    appid: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    canonical_appid: Mapped[int | None] = mapped_column(Integer)
    name: Mapped[str | None] = mapped_column(Text)
    type: Mapped[str | None] = mapped_column(String(32))

    # pending | ok | unavailable | failed
    fetch_status: Mapped[str] = mapped_column(String(16), server_default=text("'pending'"))
    fetch_error: Mapped[str | None] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(UTCDateTime)
    last_fetched_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    last_job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id"))

    steamspy_rank: Mapped[int | None] = mapped_column(Integer)
    steamspy_owners: Mapped[str | None] = mapped_column(String(64))

    developers: Mapped[list[str]] = mapped_column(JSON, server_default=EMPTY_LIST, default=list)
    publishers: Mapped[list[str]] = mapped_column(JSON, server_default=EMPTY_LIST, default=list)
    genres: Mapped[list[str]] = mapped_column(JSON, server_default=EMPTY_LIST, default=list)
    release_date_text: Mapped[str | None] = mapped_column(String(64))
    release_date: Mapped[date | None] = mapped_column(Date)
    required_age: Mapped[int | None] = mapped_column(Integer)

    ratings_raw: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    pegi_rating: Mapped[str | None] = mapped_column(String(16))
    pegi_descriptors: Mapped[list[str]] = mapped_column(
        JSON, server_default=EMPTY_LIST, default=list
    )
    esrb_rating: Mapped[str | None] = mapped_column(String(16))
    esrb_descriptors: Mapped[list[str]] = mapped_column(
        JSON, server_default=EMPTY_LIST, default=list
    )
    esrb_interactive: Mapped[list[str]] = mapped_column(
        JSON, server_default=EMPTY_LIST, default=list
    )
    igrs_steam_rating: Mapped[str | None] = mapped_column(String(16))
    igrs_steam_descriptors: Mapped[list[str]] = mapped_column(
        JSON, server_default=EMPTY_LIST, default=list
    )

    content_ids: Mapped[list[int]] = mapped_column(JSON, server_default=EMPTY_LIST, default=list)
    content_notes: Mapped[str | None] = mapped_column(Text)
    is_explicit: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    is_blurred: Mapped[bool] = mapped_column(server_default=FALSE, default=False)

    label: Mapped[str | None] = mapped_column(String(8))  # anak | remaja | dewasa
    label_source: Mapped[str | None] = mapped_column(String(8))  # PEGI | ESRB
    label_conflict: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    label_status: Mapped[str | None] = mapped_column(String(16))
    esrb_pending: Mapped[bool] = mapped_column(server_default=FALSE, default=False)

    n_screenshots_available: Mapped[int] = mapped_column(server_default=ZERO, default=0)
    n_screenshots_valid: Mapped[int] = mapped_column(server_default=ZERO, default=0)

    dev_group: Mapped[str | None] = mapped_column(String(200))
    edition_group: Mapped[int | None] = mapped_column(Integer)  # representative's appid
    duplicate_of: Mapped[int | None] = mapped_column(Integer)
    cv_group: Mapped[str | None] = mapped_column(String(200))

    eligible_for_download: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    in_dataset: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    exclusion_reason: Mapped[str | None] = mapped_column(String(32))

    __table_args__ = (
        Index("ix_games_label", "label"),
        Index("ix_games_label_source", "label_source"),
        Index("ix_games_label_conflict", "label_conflict"),
        Index("ix_games_in_dataset", "in_dataset"),
        Index("ix_games_fetch_status", "fetch_status"),
        Index("ix_games_steamspy_rank", "steamspy_rank"),
        Index("ix_games_name", "name"),
    )


class Screenshot(Base):
    __tablename__ = "screenshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    appid: Mapped[int] = mapped_column(ForeignKey("games.appid", ondelete="CASCADE"))
    order_idx: Mapped[int] = mapped_column(Integer)  # 0-based store order
    steam_id: Mapped[int | None] = mapped_column(Integer)
    url_thumb: Mapped[str] = mapped_column(Text)
    url_full: Mapped[str | None] = mapped_column(Text)

    # not_requested | pending | downloading | downloaded | failed
    download_status: Mapped[str] = mapped_column(
        String(16), server_default=text("'not_requested'"), default="not_requested"
    )
    download_error: Mapped[str | None] = mapped_column(Text)
    local_path: Mapped[str | None] = mapped_column(Text)  # relative to images_dir
    bytes: Mapped[int | None] = mapped_column(Integer)
    downloaded_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    gray_std: Mapped[float | None] = mapped_column(Float)
    phash: Mapped[str | None] = mapped_column(String(16))
    # ok | blank | broken | duplicate_in_game
    qa_status: Mapped[str | None] = mapped_column(String(24))

    __table_args__ = (
        UniqueConstraint("appid", "order_idx", name="uq_screenshots_appid_order"),
        Index("ix_screenshots_appid", "appid"),
        Index("ix_screenshots_download_status", "download_status"),
        Index("ix_screenshots_qa_status", "qa_status"),
    )


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), server_default=text("'scrape'"))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    # queued | running | paused | cancelling | cancelled | failed | done
    status: Mapped[str] = mapped_column(String(16), server_default=text("'queued'"))
    requested_action: Mapped[str | None] = mapped_column(String(8))  # pause | resume | cancel
    # candidates | details | screenshots | finalize
    stage: Mapped[str | None] = mapped_column(String(16))
    progress: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    heartbeat_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    __table_args__ = (Index("ix_jobs_status", "status"),)


class JobItem(Base):
    __tablename__ = "job_items"

    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    appid: Mapped[int] = mapped_column(Integer, primary_key=True)
    position: Mapped[int] = mapped_column(Integer)
    # pending | in_progress | done | skipped | failed
    details_status: Mapped[str] = mapped_column(String(16), server_default=text("'pending'"))
    attempts: Mapped[int] = mapped_column(server_default=ZERO, default=0)
    last_error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (
        Index("ix_job_items_job_position", "job_id", "position"),
        Index("ix_job_items_job_status", "job_id", "details_status"),
    )


class JobEvent(Base):
    __tablename__ = "job_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    ts: Mapped[datetime] = mapped_column(UTCDateTime)
    level: Mapped[str] = mapped_column(String(8))
    message: Mapped[str] = mapped_column(Text)

    __table_args__ = (Index("ix_job_events_job_id", "job_id", "id"),)


class SettingKV(Base):
    __tablename__ = "settings_kv"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[Any] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)


class Annotation(Base):
    """One row per annotated game and one per annotated screenshot, for each round."""

    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    target_type: Mapped[str] = mapped_column(String(16))  # game | screenshot
    target_id: Mapped[int] = mapped_column(Integer)  # app ID or screenshot ID
    appid: Mapped[int] = mapped_column(ForeignKey("games.appid", ondelete="CASCADE"))
    annotator: Mapped[str] = mapped_column(
        String(64), server_default=text("'owner'"), default="owner"
    )
    round: Mapped[int] = mapped_column(Integer)  # 1 main, 2 re-label
    # Screenshot rows: aspect → level for every aspect in the codebook at the time.
    attributes: Mapped[dict[str, str]] = mapped_column(
        JSON, server_default=text("'{}'"), default=dict
    )
    visual_age_direct: Mapped[str | None] = mapped_column(String(8))  # game rows: the call
    uncertain: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    recognized: Mapped[bool] = mapped_column(server_default=FALSE, default=False)
    notes: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[int | None] = mapped_column(Integer)  # game rows: active time, first save
    edits: Mapped[int] = mapped_column(server_default=ZERO, default=0)  # saves that changed it
    # annotation.codebook_version at the first save, or at the last save that changed the row.
    codebook_version: Mapped[int] = mapped_column(server_default=text("1"))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime)

    __table_args__ = (
        UniqueConstraint(
            "target_type", "target_id", "annotator", "round", name="uq_annotations_target"
        ),
        Index("ix_annotations_appid_round", "appid", "round"),
    )


class AnnotationSkip(Base):
    """Games skipped on the annotate page; they come back after every other game."""

    __tablename__ = "annotation_skips"

    annotator: Mapped[str] = mapped_column(String(64), primary_key=True)
    round: Mapped[int] = mapped_column(Integer, primary_key=True)
    appid: Mapped[int] = mapped_column(
        ForeignKey("games.appid", ondelete="CASCADE"), primary_key=True
    )
    skipped_at: Mapped[datetime] = mapped_column(UTCDateTime)
