"""Jobs history, job view with live progress and controls, and the navigation badge."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import utcnow
from app.models import Game, Job, JobEvent, Screenshot
from app.scraper.jobs import FINISHED_STATUSES, InvalidAction, request_action
from app.web.deps import db_of, render, settings_of

router = APIRouter()

STAGES = ("candidates", "details", "screenshots", "finalize")
LOG_TAIL = 50
PRESET_NAMES = {
    "test": "Test preset",
    "top_1000": "Top 1,000",
    "top_5000": "Top 5,000",
    "top_10000": "Top 10,000",
}
POLICY_NAMES = {
    "skip": "skip fetched games",
    "refresh_details": "refresh details",
    "refresh_all": "refresh details and screenshots",
}
SCOPE_NAMES = {"rated_only": "rated games only", "all": "all games"}


def describe_params(params: dict[str, Any]) -> str:
    preset = params.get("preset")
    if preset == "appids":
        what = f"{len(params.get('appids', [])):,} app IDs"
    elif preset == "custom" and params.get("top_n"):
        what = f"Top {params['top_n']:,}"
    elif preset == "custom" and params.get("pages"):
        start, end = params["pages"]
        what = f"SteamSpy pages {start}-{end}"
    else:
        what = PRESET_NAMES.get(str(preset), str(preset))
    return " · ".join(
        [
            what,
            f"{params.get('screenshot_cap')} screenshots per game",
            SCOPE_NAMES.get(params.get("download_scope", ""), ""),
            POLICY_NAMES.get(params.get("existing_policy", ""), ""),
        ]
    )


@dataclass(frozen=True)
class StageRow:
    key: str
    title: str
    state: str  # waiting | active | paused | done | stopped
    done: int
    total: int
    note: str


def stage_rows(job: Job) -> list[StageRow]:
    progress = job.progress or {}
    current = STAGES.index(job.stage) if job.stage in STAGES else -1
    candidates = progress.get("candidates", {})
    details = progress.get("details", {})
    shots = progress.get("screenshots", {})

    def state(index: int) -> str:
        if job.status == "done" or index < current:
            return "done"
        if index > current:
            return "waiting"
        if job.status == "running" or job.status == "cancelling":
            return "active"
        return "paused" if job.status in ("paused", "queued") else "stopped"

    details_state = state(1)
    shots_state = state(2)
    if details_state == "active" and shots.get("total"):
        shots_state = "active"  # screenshots download while details are still running
    rate = details.get("rate_per_min")
    skipped = details.get("skipped", 0)
    details_note = ", ".join(
        part
        for part in (
            f"{rate:g}/min" if rate else "",
            f"{skipped:,} skipped" if skipped else "",
            f"{details.get('failed', 0):,} failed" if details.get("failed") else "",
        )
        if part
    )
    shots_note = ", ".join(
        part
        for part in (
            f"{shots.get('failed', 0):,} failed" if shots.get("failed") else "",
            f"{shots.get('blank', 0):,} blank" if shots.get("blank") else "",
            f"{shots.get('duplicate_in_game', 0):,} duplicate"
            if shots.get("duplicate_in_game")
            else "",
        )
        if part
    )
    return [
        StageRow(
            "candidates",
            "Candidates",
            state(0),
            candidates.get("done", 0),
            candidates.get("total", 0),
            "",
        ),
        StageRow(
            "details",
            "Details",
            details_state,
            details.get("done", 0) + details.get("failed", 0) + skipped,
            details.get("total", 0),
            details_note,
        ),
        StageRow(
            "screenshots",
            "Screenshots",
            shots_state,
            shots.get("done", 0) + shots.get("failed", 0),
            shots.get("total", 0),
            shots_note,
        ),
        StageRow("finalize", "Finalize", state(3), int(state(3) == "done"), 1, ""),
    ]


def percent_done(job: Job) -> int:
    progress = job.progress or {}
    if job.stage == "screenshots":
        part = progress.get("screenshots", {})
        handled, total = part.get("done", 0) + part.get("failed", 0), part.get("total", 0)
    else:
        part = progress.get("details", {})
        handled = part.get("done", 0) + part.get("failed", 0) + part.get("skipped", 0)
        total = part.get("total", 0)
    if job.stage == "finalize":
        return 100
    return int(100 * handled / total) if total else 0


def elapsed_seconds(job: Job, now: datetime) -> float | None:
    if job.started_at is None:
        return None
    return ((job.finished_at or now) - job.started_at).total_seconds()


def latest_games(session: Session, appids: list[int]) -> list[dict[str, Any]]:
    if not appids:
        return []
    games = {g.appid: g for g in session.scalars(select(Game).where(Game.appid.in_(appids)))}
    first_ok = dict(
        session.execute(
            select(Screenshot.appid, func.min(Screenshot.order_idx))
            .where(Screenshot.appid.in_(appids), Screenshot.qa_status == "ok")
            .group_by(Screenshot.appid)
        ).all()
    )
    return [
        {
            "game": games[appid],
            "thumb": f"{appid}/{appid}_{first_ok[appid]}.jpg" if appid in first_ok else None,
        }
        for appid in appids
        if appid in games
    ]


def _job_or_404(session: Session, job_id: int) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return job


def job_context(request: Request, job_id: int) -> dict[str, Any]:
    settings = settings_of(request)
    now = utcnow()
    with db_of(request).read() as session:
        job = _job_or_404(session, job_id)
        latest = latest_games(session, (job.progress or {}).get("latest_appids", []))
    heartbeat_age = (now - job.heartbeat_at).total_seconds() if job.heartbeat_at else None
    return {
        "job": job,
        "summary": describe_params(job.params),
        "progress": job.progress or {},
        "stages": stage_rows(job),
        "latest": latest,
        "elapsed_s": elapsed_seconds(job, now),
        "heartbeat_age": heartbeat_age,
        "stale": job.status in ("running", "cancelling")
        and heartbeat_age is not None
        and heartbeat_age > 2 * settings.rate_limits.http_timeout_s,
        "live": job.status not in FINISHED_STATUSES,
        "poll_s": settings.ui.progress_poll_s,
    }


def events_context(request: Request, job_id: int) -> dict[str, Any]:
    with db_of(request).read() as session:
        job = _job_or_404(session, job_id)
        events = list(
            session.scalars(
                select(JobEvent)
                .where(JobEvent.job_id == job_id)
                .order_by(JobEvent.id.desc())
                .limit(LOG_TAIL)
            )
        )
    return {
        "job": job,
        "events": events,
        "live": job.status not in FINISHED_STATUSES,
        "poll_s": settings_of(request).ui.progress_poll_s,
    }


@router.get("/jobs", response_class=HTMLResponse)
def jobs_list(request: Request) -> HTMLResponse:
    now = utcnow()
    with db_of(request).read() as session:
        jobs = list(session.scalars(select(Job).order_by(Job.id.desc())))
    rows = []
    for job in jobs:
        numbers = job.result or job.progress or {}
        rows.append(
            {
                "job": job,
                "summary": describe_params(job.params),
                "duration_s": elapsed_seconds(job, now),
                "games_fetched": numbers.get("details", {}).get("done"),
                "screenshots": numbers.get("screenshots", {}).get("done"),
            }
        )
    return render(request, "jobs.html", active="Jobs", rows=rows)


@router.get("/jobs/badge", response_class=HTMLResponse)
def job_badge(request: Request) -> HTMLResponse:
    with db_of(request).read() as session:
        job = session.scalars(
            select(Job)
            .where(Job.status.in_(("running", "cancelling", "queued", "paused")))
            .order_by(
                (Job.status.in_(("running", "cancelling"))).desc(),
                Job.id,
            )
            .limit(1)
        ).first()
    return render(
        request,
        "partials/job_badge.html",
        job=job,
        percent=percent_done(job) if job else 0,
    )


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: int) -> HTMLResponse:
    return render(
        request,
        "job.html",
        active="Jobs",
        **job_context(request, job_id),
        events=events_context(request, job_id)["events"],
    )


@router.get("/jobs/{job_id}/progress", response_class=HTMLResponse)
def job_progress(request: Request, job_id: int) -> HTMLResponse:
    return render(request, "partials/job_progress.html", **job_context(request, job_id))


@router.get("/jobs/{job_id}/events", response_class=HTMLResponse)
def job_events(request: Request, job_id: int) -> HTMLResponse:
    return render(request, "partials/job_events.html", **events_context(request, job_id))


@router.post("/jobs/{job_id}/{action}", response_model=None)
def job_action(request: Request, job_id: int, action: str) -> Response:
    if action not in ("pause", "resume", "cancel"):
        raise HTTPException(status_code=404, detail=f"unknown action {action}")
    error = None
    try:
        request_action(db_of(request), job_id, action)
    except InvalidAction as exc:
        error = str(exc)
    if request.headers.get("HX-Request"):
        return render(
            request,
            "partials/job_progress.html",
            action_error=error,
            **job_context(request, job_id),
        )
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)
