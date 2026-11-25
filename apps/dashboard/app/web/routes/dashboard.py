"""Dashboard, Dataset overview, and frozen export downloads."""

from __future__ import annotations

import re

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app.core.labels import AGE_GROUPS
from app.core.research import FINAL
from app.services.dataset import EXPORT_FILES, Manifest
from app.web.deps import render, settings_of

router = APIRouter()


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    labels = settings_of(request).labels
    ratings = {
        group: " · ".join(
            f"{board} {', '.join(matches)}"
            for board, mapping in (("PEGI", labels.pegi), ("ESRB", labels.esrb))
            if (matches := [code.upper() for code, age in mapping.items() if age == group])
        )
        for group in AGE_GROUPS
    }
    study = request.app.state.research
    return render(
        request,
        "dashboard.html",
        active="dashboard",
        groups=AGE_GROUPS,
        ratings=ratings,
        study=study,
        final=study.cv[FINAL],
    )


@router.get("/predict", response_class=HTMLResponse)
def placeholder(request: Request) -> HTMLResponse:
    return render(request, "placeholder.html", active=request.url.path.removeprefix("/"))


@router.get("/dataset", response_class=HTMLResponse)
def dataset(request: Request) -> HTMLResponse:
    manifest: Manifest = request.app.state.manifest
    zip_name = f"{manifest.name}.zip"
    archive = request.app.state.downloads[zip_name]
    size = archive.stat().st_size if archive.is_file() else None
    sidecar = archive.with_suffix(".zip.sha256")
    digest = None
    if sidecar.is_file():
        fields = sidecar.read_text(encoding="ascii").split(maxsplit=1)
        if fields and re.fullmatch(r"[a-fA-F0-9]{64}", fields[0]):
            digest = fields[0]
    return render(
        request,
        "dataset.html",
        active="overview",
        groups=AGE_GROUPS,
        zip_name=zip_name,
        size=size,
        digest=digest,
        files=EXPORT_FILES,
    )


@router.get("/dataset/download/{name}")
def download(request: Request, name: str) -> FileResponse:
    path = request.app.state.downloads.get(name)
    if path is None or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=name)


@router.get("/export")
def export_redirect() -> RedirectResponse:
    return RedirectResponse("/dataset#download", status_code=301)
