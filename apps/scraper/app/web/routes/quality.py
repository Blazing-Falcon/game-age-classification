"""Quality page: failed fetches, invalid ratings, conflicts, bad screenshots, edition groups."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import func, select

from app.models import Game, Screenshot
from app.scraper.jobs import create_job, validate_params
from app.web.deps import db_of, render, settings_of

router = APIRouter()
ROWS_SHOWN = 500  # per section; counts always cover everything


def _games(session: Any, *conditions: Any) -> tuple[int, list[Game]]:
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


def _shots(session: Any, *conditions: Any) -> tuple[int, list[tuple[Screenshot, Game]]]:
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
        failed_fetches = session.scalar(
            select(func.count()).select_from(Game).where(Game.fetch_status == "failed")
        )
    editions: dict[int, list[Game]] = defaultdict(list)
    for game in members:
        editions[game.edition_group].append(game)  # type: ignore[index]
    return render(
        request,
        "quality.html",
        active="Quality",
        sections=sections,
        editions=sorted(editions.items()),
        failed_fetches=failed_fetches,
        labels=settings_of(request).labels,
        rows_shown=ROWS_SHOWN,
    )


def _queue_retry(request: Request, appids: list[int]) -> RedirectResponse:
    if not appids:
        return RedirectResponse("/quality", status_code=303)
    params = validate_params(
        {"source": "appids", "preset": "appids", "appids": appids}, settings_of(request)
    )
    job_id = create_job(db_of(request), params)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)


@router.post("/quality/retry-fetches")
def retry_fetches(request: Request) -> RedirectResponse:
    """Games whose fetch failed are not `ok`, so a `skip` job fetches them again."""
    with db_of(request).read() as session:
        appids = list(session.scalars(select(Game.appid).where(Game.fetch_status == "failed")))
    return _queue_retry(request, appids)


@router.post("/quality/retry-downloads")
def retry_downloads(request: Request) -> RedirectResponse:
    """A `skip` job re-requests failed screenshots within the cap without refetching details."""
    with db_of(request).read() as session:
        appids = list(
            session.scalars(
                select(Screenshot.appid).where(Screenshot.download_status == "failed").distinct()
            )
        )
    return _queue_retry(request, appids)
