"""Dashboard: all-time funnel, label distribution, screenshot totals, recent jobs."""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.web.deps import render

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    return render(request, "dashboard.html", active="Dashboard")
