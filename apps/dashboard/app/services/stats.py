"""Dashboard and funnel queries."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Game, Screenshot

AWAITING_FINALIZE = "awaiting_finalize"

# Funnel step → exclusion reasons that remove games at that step.
FUNNEL_STEPS: list[tuple[str, tuple[str, ...]]] = [
    ("scraped app IDs", ()),
    ("fetched", ("unavailable", "fetch_failed", "not_fetched", "alias")),
    ("games", ("not_game",)),
    ("labeled", ("no_rating", "invalid_rating")),
    ("age group", ("unmapped_rating",)),
    ("eligible", ("explicit_content",)),
    ("in dataset", ("too_few_screenshots", "duplicate_edition", AWAITING_FINALIZE)),
]


@dataclass(frozen=True)
class FunnelStep:
    step: str
    remaining: int
    removed: int
    reasons: dict[str, int]

    @property
    def reason_text(self) -> str:
        return ", ".join(f"{reason} {count}" for reason, count in self.reasons.items() if count)


def funnel(session: Session) -> list[FunnelStep]:
    """All-time funnel from stored exclusion reasons; eligible games that finalize has not
    looked at yet are shown as awaiting finalize."""
    total = session.scalar(select(func.count()).select_from(Game)) or 0
    reasons = dict(
        session.execute(
            select(Game.exclusion_reason, func.count())
            .where(Game.exclusion_reason.is_not(None))
            .group_by(Game.exclusion_reason)
        ).all()
    )
    reasons[AWAITING_FINALIZE] = (
        session.scalar(
            select(func.count()).where(Game.exclusion_reason.is_(None), Game.in_dataset.is_(False))
        )
        or 0
    )
    steps = []
    remaining = total
    for step, lost in FUNNEL_STEPS:
        removed = {reason: reasons.get(reason, 0) for reason in lost}
        remaining -= sum(removed.values())
        steps.append(FunnelStep(step, remaining, sum(removed.values()), removed))
    return steps


def label_counts(session: Session, in_dataset_only: bool = True) -> dict[str, int]:
    query = select(Game.label, func.count()).where(Game.label.is_not(None))
    if in_dataset_only:
        query = query.where(Game.in_dataset.is_(True))
    return dict(session.execute(query.group_by(Game.label)).all())


def label_source_counts(session: Session) -> dict[str, int]:
    return dict(
        session.execute(
            select(Game.label_source, func.count())
            .where(Game.in_dataset.is_(True))
            .group_by(Game.label_source)
        ).all()
    )


def flag_counts(session: Session) -> dict[str, int]:
    in_dataset = Game.in_dataset.is_(True)
    return {
        "conflicts": session.scalar(
            select(func.count()).where(in_dataset, Game.label_conflict.is_(True))
        )
        or 0,
        "esrb_pending": session.scalar(
            select(func.count()).where(in_dataset, Game.esrb_pending.is_(True))
        )
        or 0,
    }


def screenshot_totals(session: Session) -> dict[str, int]:
    downloads = dict(
        session.execute(
            select(Screenshot.download_status, func.count()).group_by(Screenshot.download_status)
        ).all()
    )
    qa = dict(
        session.execute(
            select(Screenshot.qa_status, func.count())
            .where(Screenshot.qa_status.is_not(None))
            .group_by(Screenshot.qa_status)
        ).all()
    )
    in_dataset_ok = session.scalar(
        select(func.count())
        .select_from(Screenshot)
        .join(Game, Game.appid == Screenshot.appid)
        .where(Game.in_dataset.is_(True), Screenshot.qa_status == "ok")
    )
    return {
        "known": sum(downloads.values()),
        "downloaded": downloads.get("downloaded", 0),
        "failed": downloads.get("failed", 0),
        "pending": downloads.get("pending", 0) + downloads.get("downloading", 0),
        "ok": qa.get("ok", 0),
        "blank": qa.get("blank", 0),
        "broken": qa.get("broken", 0),
        "duplicate_in_game": qa.get("duplicate_in_game", 0),
        "ok_in_dataset": in_dataset_ok or 0,
    }
