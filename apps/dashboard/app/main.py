"""FastAPI application with a frozen dataset and read-only database."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import ConfigError, Settings, load_settings
from app.db import Database
from app.models import Screenshot
from app.services.dataset import download_paths, load_manifest
from app.services.predict import load_predictors
from app.services.research import load_research
from app.web import templating
from app.web.auth import BasicAuthMiddleware
from app.web.routes import annotations, dashboard, gallery, games, predict, quality, research

ROBOTS_TAG = "noindex, nofollow"
_app_lock = Lock()
_app: FastAPI | None = None


class RobotsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def add_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Robots-Tag"] = ROBOTS_TAG
            await send(message)

        await self.app(scope, receive, add_header)


def create_app(settings: Settings | None = None, password: str | None = None) -> FastAPI:
    """`password` defaults to the APP_PASSWORD environment variable; empty disables auth."""
    settings = settings or load_settings()
    password = os.environ.get("APP_PASSWORD", "") if password is None else password
    manifest = load_manifest(settings)
    downloads = download_paths(settings)
    study = load_research()
    db = Database(settings.paths.db_path)
    try:
        db.check_revision(settings.db.expected_revision)
        with db.read() as session:
            media_paths = frozenset(
                session.scalars(
                    select(Screenshot.local_path).where(
                        Screenshot.local_path.is_not(None),
                        Screenshot.download_status == "downloaded",
                        Screenshot.qa_status != "broken",
                    )
                )
            )
        predictors = load_predictors(settings.predict)
    except Exception:
        db.dispose()
        raise

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # The predictors share one model process, so closing it once is enough.
            for predictor in list(predictors.values())[:1]:
                await run_in_threadpool(predictor.close)
            db.dispose()

    app = FastAPI(
        title="steam-age-dataset",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = db
    app.state.manifest = manifest
    app.state.downloads = downloads
    app.state.research = study
    app.state.predictors = predictors
    app.state.templates = templating.build(settings)

    app.mount("/static", StaticFiles(directory=templating.STATIC_DIR), name="static")
    app.include_router(dashboard.router)
    app.include_router(predict.router)
    app.include_router(research.router)
    app.include_router(games.router)
    app.include_router(gallery.router)
    app.include_router(quality.router)
    app.include_router(annotations.router)

    images_dir = settings.paths.images_dir.resolve()

    @app.get("/media/{path:path}")
    def media(path: str) -> FileResponse:
        if path in media_paths:
            file = (images_dir / path).resolve()
            if file.is_relative_to(images_dir) and file.is_file():
                return FileResponse(file)
        raise HTTPException(404)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots() -> str:
        return "User-agent: *\nDisallow: /\n"

    if password:
        app.add_middleware(BasicAuthMiddleware, password=password)

    @app.middleware("http")
    async def language(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        query = request.query_params.get("lang")
        cookie = request.cookies.get("lang")
        chosen = next(
            (value for value in (query, cookie) if value in templating.LANGUAGES),
            settings.ui.default_language,
        )
        request.state.language = chosen
        response = await call_next(request)
        if query is not None:
            response.set_cookie(
                "lang", chosen, max_age=365 * 24 * 60 * 60, samesite="lax", path="/"
            )
        return response

    @app.exception_handler(Exception)
    async def server_error(_request: Request, _exc: Exception) -> PlainTextResponse:
        return PlainTextResponse(
            "Internal Server Error", status_code=500, headers={"X-Robots-Tag": ROBOTS_TAG}
        )

    app.add_middleware(RobotsMiddleware)
    return app


def __getattr__(name: str) -> FastAPI:
    global _app
    if name != "app":
        raise AttributeError(name)
    with _app_lock:
        if _app is None:
            try:
                _app = create_app()
            except ConfigError as exc:
                raise SystemExit(str(exc)) from None
        return _app
