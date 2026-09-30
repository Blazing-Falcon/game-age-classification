"""FastAPI application: routers, templates, static files, and /health."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import ConfigError, Settings, load_settings
from app.db import Database
from app.web import templating
from app.web.auth import BasicAuthMiddleware
from app.web.routes import annotate, dashboard, export, gallery, games, jobs, quality, scrape

STATIC_DIR = Path(__file__).resolve().parent / "web" / "static"


def create_app(settings: Settings | None = None, password: str | None = None) -> FastAPI:
    """`password` defaults to the APP_PASSWORD environment variable; empty disables auth."""
    settings = settings or load_settings()
    password = os.environ.get("APP_PASSWORD", "") if password is None else password
    settings.paths.images_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="steam-age-dataset", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.db = Database(settings.paths.db_path)
    app.state.templates = templating.build(settings)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/media", StaticFiles(directory=settings.paths.images_dir), name="media")
    app.include_router(dashboard.router)
    app.include_router(scrape.router)
    app.include_router(jobs.router)
    app.include_router(games.router)
    app.include_router(gallery.router)
    app.include_router(quality.router)
    app.include_router(annotate.router)
    app.include_router(export.router)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    if password:
        app.add_middleware(BasicAuthMiddleware, password=password)
    return app


def __getattr__(name: str) -> FastAPI:
    # `uvicorn app.main:app` builds the app on first access, so importing this module
    # (for example from tests) does not require config.yaml.
    if name != "app":
        raise AttributeError(name)
    try:
        return create_app()
    except ConfigError as exc:
        raise SystemExit(str(exc)) from None
