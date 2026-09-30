"""Dashboard: all-time funnel, label distribution, screenshot totals, recent jobs."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.core.labels import AGE_GROUPS
from app.models import Job
from app.services import stats
from app.web.deps import db_of, render
from app.web.routes.jobs import describe_params, percent_done

router = APIRouter()
RECENT_JOBS = 5


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    with db_of(request).read() as session:
        funnel = stats.funnel(session)
        labels = stats.label_counts(session)
        sources = stats.label_source_counts(session)
        flags = stats.flag_counts(session)
        shots = stats.screenshot_totals(session)
        recent = list(session.scalars(select(Job).order_by(Job.id.desc()).limit(RECENT_JOBS)))
    in_dataset = funnel[-1].remaining if funnel else 0
    total = funnel[0].remaining if funnel else 0
    age_rows = [
        {"group": group, "count": labels.get(group, 0), "share": labels.get(group, 0) / in_dataset}
        for group in AGE_GROUPS
        if in_dataset
    ]
    active = next((job for job in recent if job.status in ("running", "cancelling")), None)
    return render(
        request,
        "dashboard.html",
        active="Dashboard",
        funnel=funnel,
        total=total,
        in_dataset=in_dataset,
        age_rows=age_rows,
        sources=sources,
        flags=flags,
        shots=shots,
        recent=[{"job": job, "summary": describe_params(job.params)} for job in recent],
        active_job=active,
        active_percent=percent_done(active) if active else 0,
    )
