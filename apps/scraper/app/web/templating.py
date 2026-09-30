"""Jinja2 environment with display filters (local time, numbers, durations)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.templating import Jinja2Templates
from jinja2 import Undefined

from app.config import Settings

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

NAV = [
    ("/", "Dashboard"),
    ("/scrape/new", "Scrape"),
    ("/jobs", "Jobs"),
    ("/games", "Games"),
    ("/quality", "Quality"),
    ("/export", "Export"),
]


def build(settings: Settings) -> Jinja2Templates:
    templates = Jinja2Templates(directory=TEMPLATES_DIR)
    env = templates.env
    tz = settings.ui.tz

    def localtime(value: datetime | None, fmt: str = "%Y-%m-%d %H:%M") -> str:
        return "" if value is None else value.astimezone(tz).strftime(fmt)

    env.filters["localtime"] = localtime
    env.filters["num"] = format_number
    env.filters["duration"] = format_duration
    env.filters["pct"] = format_percent
    env.globals["nav"] = NAV
    env.globals["settings"] = settings
    env.globals["tz_name"] = settings.ui.timezone
    return templates


def format_number(value: float | int | None) -> str:
    if value is None or isinstance(value, Undefined):
        return "–"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.1f}"
    return f"{int(value):,}"


def format_duration(seconds: float | None) -> str:
    if seconds is None or isinstance(seconds, Undefined):
        return "–"
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_percent(part: float | int | None, total: float | int | None) -> str:
    if not total or part is None:
        return "–"
    return f"{100 * part / total:.1f}%"
