"""Request helpers shared by the route modules."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse

from app.config import Settings
from app.db import Database


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def db_of(request: Request) -> Database:
    return request.app.state.db


def render(request: Request, template: str, status_code: int = 200, **context: Any) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request,
        template,
        {"manifest": request.app.state.manifest, **context},
        status_code=status_code,
        headers={"Vary": "Cookie"},
    )
