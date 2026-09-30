"""Export page: create a dataset export and download previous ones."""

from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from sqlalchemy import select

from app.models import Job
from app.services.export import ExportError, create_export, list_exports
from app.web.deps import db_of, render, settings_of

router = APIRouter()
EXPORT_NAME = re.compile(r"^dataset_\d{8}_\d{6}$")


def _page(request: Request, **extra: object) -> HTMLResponse:
    settings = settings_of(request)
    with db_of(request).read() as session:
        running = session.scalar(
            select(Job.id).where(Job.status.in_(("running", "cancelling"))).limit(1)
        )
    return render(
        request,
        "export.html",
        active="Export",
        exports=list_exports(settings.paths.exports_dir),
        cap_default=settings.screenshots.cap_default,
        cap_max=settings.screenshots.cap_max,
        running_job=running,
        created=request.query_params.get("created"),
        **extra,
    )


@router.get("/export", response_class=HTMLResponse)
def export_page(request: Request) -> HTMLResponse:
    return _page(request)


@router.post("/export", response_model=None)
def create(
    request: Request,
    per_game: Annotated[int, Form()],
    include_images: Annotated[bool, Form()] = False,
    make_zip: Annotated[bool, Form()] = False,
) -> Response:
    try:
        info = create_export(
            db_of(request), settings_of(request), per_game, include_images, make_zip
        )
    except ExportError as exc:
        return _page(request, error=str(exc))
    return RedirectResponse(f"/export?created={info.name}", status_code=303)


@router.get("/export/{name}.zip")
def download(request: Request, name: str) -> FileResponse:
    path = settings_of(request).paths.exports_dir / f"{name}.zip"
    if not EXPORT_NAME.match(name) or not path.is_file():
        raise HTTPException(status_code=404, detail="export not found")
    return FileResponse(path, media_type="application/zip", filename=path.name)
