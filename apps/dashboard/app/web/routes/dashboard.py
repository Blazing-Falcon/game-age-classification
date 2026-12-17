"""Dashboard, Dataset overview, and frozen export downloads."""

from __future__ import annotations

import re

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from app.core.labels import AGE_GROUPS
from app.core.predict import DEFAULT_RULE, CountRule, game_group
from app.core.research import FINAL
from app.services.dataset import EXPORT_FILES, Manifest
from app.services.predict import Predictor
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
    predictors: dict[str, Predictor] = request.app.state.predictors
    example = study.prediction_example
    # The steps and the example describe the model that the example was computed with.
    rule = next(
        (
            predictor.rule
            for predictor in predictors.values()
            if example is None or predictor.manifest.name == example.model
        ),
        DEFAULT_RULE,
    )
    example_group = None
    example_matches = None
    if example:
        probabilities = np.array([(row.anak, row.remaja, row.dewasa) for row in example.per_image])
        example_group = game_group(probabilities, rule)
        if isinstance(rule, CountRule) and example_group != "anak":
            dewasa = probabilities[:, 2]
            if example_group == "dewasa":
                example_matches = np.count_nonzero(dewasa >= rule.params.t_d)
            else:
                example_matches = np.count_nonzero(probabilities[:, 1] + dewasa >= rule.params.t_r)
    return render(
        request,
        "dashboard.html",
        active="dashboard",
        groups=AGE_GROUPS,
        ratings=ratings,
        study=study,
        final=study.cv[FINAL],
        rule=rule,
        example=example,
        example_group=example_group,
        example_matches=example_matches,
    )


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
