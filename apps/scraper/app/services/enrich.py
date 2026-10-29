"""Enrichment: download more screenshots for dataset games of chosen age groups."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.labels import AGE_GROUPS
from app.models import Game, Screenshot

# The download statuses a job with a higher cap requests again (see _queue_downloads).
REQUESTABLE = ("not_requested", "failed")


@dataclass(frozen=True)
class LabelCoverage:
    label: str
    selected: bool
    games: int  # dataset games with this label
    images: int  # valid downloaded screenshots now
    downloads: int  # screenshots below the cap the job would request
    games_topped_up: int  # games that get at least one download
    bytes_per_image: float  # average size of the screenshots already downloaded

    @property
    def images_after(self) -> int:
        """An upper bound: a new screenshot can still turn out blank or a duplicate."""
        return self.images + (self.downloads if self.selected else 0)

    @property
    def per_game_now(self) -> float:
        return self.images / self.games if self.games else 0.0

    @property
    def per_game_after(self) -> float:
        return self.images_after / self.games if self.games else 0.0


@dataclass(frozen=True)
class Preview:
    cap: int
    rows: list[LabelCoverage]

    @property
    def downloads(self) -> int:
        return sum(row.downloads for row in self.rows if row.selected)

    @property
    def games_topped_up(self) -> int:
        return sum(row.games_topped_up for row in self.rows if row.selected)

    @property
    def bytes(self) -> float:
        return sum(row.downloads * row.bytes_per_image for row in self.rows if row.selected)

    @property
    def images_now(self) -> int:
        return sum(row.images for row in self.rows)

    @property
    def images_after(self) -> int:
        return sum(row.images_after for row in self.rows)

    def share_now(self, row: LabelCoverage) -> float:
        return row.images / self.images_now if self.images_now else 0.0

    def share_after(self, row: LabelCoverage) -> float:
        return row.images_after / self.images_after if self.images_after else 0.0


def preview(session: Session, labels: Sequence[str], cap: int) -> Preview:
    """Per age group: what the dataset holds now and what a job with `cap` would download."""
    requestable = (Screenshot.order_idx < cap) & Screenshot.download_status.in_(REQUESTABLE)
    downloaded = Screenshot.download_status == "downloaded"
    per_game = (
        select(
            Game.label,
            Screenshot.appid,
            func.count().filter(downloaded & (Screenshot.qa_status == "ok")).label("images"),
            func.count().filter(requestable).label("downloads"),
            func.count().filter(downloaded).label("downloaded"),
            func.coalesce(func.sum(case((downloaded, Screenshot.bytes), else_=0)), 0).label(
                "bytes"
            ),
        )
        .join(Game, Game.appid == Screenshot.appid)
        .where(Game.in_dataset.is_(True))
        .group_by(Screenshot.appid)
        .subquery()
    )
    totals = {
        label: (games, images, downloads, topped_up, downloaded, total_bytes)
        for label, games, images, downloads, topped_up, downloaded, total_bytes in session.execute(
            select(
                per_game.c.label,
                func.count(),
                func.sum(per_game.c.images),
                func.sum(per_game.c.downloads),
                func.count().filter(per_game.c.downloads > 0),
                func.sum(per_game.c.downloaded),
                func.sum(per_game.c.bytes),
            ).group_by(per_game.c.label)
        )
    }
    rows = []
    for label in AGE_GROUPS:
        games, images, downloads, topped_up, downloaded, total_bytes = totals.get(
            label, (0, 0, 0, 0, 0, 0)
        )
        rows.append(
            LabelCoverage(
                label=label,
                selected=label in labels,
                games=games,
                images=images,
                downloads=downloads,
                games_topped_up=topped_up,
                bytes_per_image=total_bytes / downloaded if downloaded else 0.0,
            )
        )
    return Preview(cap=cap, rows=rows)


def dataset_appids(session: Session, labels: Sequence[str]) -> list[int]:
    """Dataset games with these labels, in SteamSpy rank order like the export."""
    return list(
        session.scalars(
            select(Game.appid)
            .where(Game.in_dataset.is_(True), Game.label.in_(labels))
            .order_by(Game.steamspy_rank.is_(None), Game.steamspy_rank, Game.appid)
        )
    )
