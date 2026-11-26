"""Quality page: failed fetches, invalid ratings, conflicts, bad screenshots, edition groups."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.orm import Session

from app.models import Game, Screenshot
from app.web.deps import cached, db_of, render, settings_of

router = APIRouter()
ROWS_SHOWN = 500  # per section; counts always cover everything


def _games(session: Session, *conditions: ColumnElement[bool]) -> tuple[int, list[Game]]:
    count = session.scalar(select(func.count()).select_from(Game).where(*conditions)) or 0
    rows = list(
        session.scalars(
            select(Game)
            .where(*conditions)
            .order_by(Game.steamspy_rank.is_(None), Game.steamspy_rank, Game.appid)
            .limit(ROWS_SHOWN)
        )
    )
    return count, rows


def _shots(
    session: Session, *conditions: ColumnElement[bool]
) -> tuple[int, list[tuple[Screenshot, Game]]]:
    count = session.scalar(select(func.count()).select_from(Screenshot).where(*conditions)) or 0
    rows = list(
        session.execute(
            select(Screenshot, Game)
            .join(Game, Game.appid == Screenshot.appid)
            .where(*conditions)
            .order_by(Screenshot.appid, Screenshot.order_idx)
            .limit(ROWS_SHOWN)
        )
    )
    return count, rows


@router.get("/quality", response_class=HTMLResponse)
def quality(request: Request) -> HTMLResponse:
    sections, editions = cached(request, "quality", None, lambda: _findings(request), size=1)
    return render(
        request,
        "quality.html",
        active="quality",
        sections=sections,
        editions=editions,
        labels=settings_of(request).labels,
        rows_shown=ROWS_SHOWN,
    )


def _findings(request: Request) -> tuple[dict[str, Any], list[tuple[int, list[Game]]]]:
    with db_of(request).read() as session:
        sections = {
            "fetch_problems": _games(session, Game.fetch_status.in_(("unavailable", "failed"))),
            "invalid_ratings": _games(session, Game.label_status == "invalid_rating"),
            "esrb_pending": _games(session, Game.esrb_pending.is_(True)),
            "conflicts": _games(session, Game.label_conflict.is_(True)),
            "failed_downloads": _shots(session, Screenshot.download_status == "failed"),
            "bad_screenshots": _shots(
                session, Screenshot.qa_status.in_(("blank", "broken", "duplicate_in_game"))
            ),
        }
        members = list(
            session.scalars(
                select(Game).where(Game.edition_group.is_not(None)).order_by(Game.appid)
            )
        )
    editions: dict[int, list[Game]] = defaultdict(list)
    for game in members:
        editions[game.edition_group].append(game)  # type: ignore[index]
    return sections, sorted(editions.items())
