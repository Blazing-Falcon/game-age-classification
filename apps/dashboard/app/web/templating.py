"""Jinja2 globals and filters for the current request language."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import yaml
from fastapi import Request
from fastapi.templating import Jinja2Templates
from jinja2 import Undefined, pass_context
from jinja2.runtime import Context

from app.config import Settings
from app.core.numbers import format_number

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
LANGUAGES = ("id", "en")
NAV = (
    ("/", "dashboard"),
    ("/predict", "predict"),
    ("/research", "research"),
    ("/dataset", "dataset"),
)
TABS = (
    ("/dataset", "overview"),
    ("/games", "games"),
    ("/gallery", "gallery"),
    ("/annotations", "annotations"),
    ("/quality", "quality"),
    ("/dataset#download", "download"),
)


def build(settings: Settings) -> Jinja2Templates:
    templates = Jinja2Templates(directory=WEB_DIR / "templates")
    env = templates.env
    catalogs = {
        lang: yaml.safe_load((WEB_DIR / "locales" / f"{lang}.yaml").read_text(encoding="utf-8"))
        for lang in LANGUAGES
    }
    tz = settings.ui.tz

    @pass_context
    def t(context: Context, key: str, **params: Any) -> str:
        text = catalogs[context["request"].state.language]
        for part in key.split("."):
            text = text[part]
        return text.format(**params)

    @pass_context
    def num(
        context: Context,
        value: int | float | None,
        digits: int | None = 0,
        *,
        scientific: bool = False,
        grouped: bool = True,
        signed: bool = False,
    ) -> str:
        return format_number(
            None if isinstance(value, Undefined) else value,
            context["request"].state.language,
            digits,
            scientific=scientific,
            grouped=grouped,
            signed=signed,
        )

    @pass_context
    def pct(
        context: Context, part: int | float | None, total: int | float, digits: int | None = 1
    ) -> str:
        value = part / total if total and part is not None else None
        return format_number(value, context["request"].state.language, digits, percent=True)

    @pass_context
    def localdate(context: Context, value: date | None, time: bool = False) -> str:
        if value is None:
            return "–"
        local = value.astimezone(tz) if isinstance(value, datetime) else value
        date_text = f"{local.day} {t(context, f'months.m{local.month}')} {local.year}"
        return f"{date_text}, {local:%H:%M}" if time else date_text

    @pass_context
    def duration(context: Context, value: float | None) -> str:
        if value is None:
            return "–"
        minutes, seconds = divmod(round(value), 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return t(context, "common.hours", hours=num(context, hours), minutes=f"{minutes:02d}")
        if minutes:
            return t(
                context, "common.minutes", minutes=num(context, minutes), seconds=f"{seconds:02d}"
            )
        return t(context, "common.seconds", seconds=num(context, seconds))

    env.globals.update(
        t=t, static=static_url, language_url=language_url, languages=LANGUAGES, nav=NAV, tabs=TABS
    )
    env.filters.update(num=num, pct=pct, localdate=localdate, duration=duration)
    return templates


def language_url(request: Request, language: str) -> str:
    params = [(key, value) for key, value in request.query_params.multi_items() if key != "lang"]
    return f"{request.url.path}?{urlencode([*params, ('lang', language)])}"


def static_url(name: str) -> str:
    path = STATIC_DIR / name
    return f"/static/{name}?v={_content_hash(path, path.stat().st_mtime_ns)}"


@lru_cache(maxsize=64)
def _content_hash(path: Path, _mtime_ns: int) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]
