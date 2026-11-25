"""Render the Predict page and handle its in-memory screenshot uploads."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from app.core.labels import AGE_GROUPS
from app.core.predict import DEFAULT_RULE
from app.services.predict import InferenceBusy, InvalidImage, Prediction, Predictor
from app.web.deps import render, settings_of
from app.web.uploads import Upload, UploadError, read_uploads

router = APIRouter()
PARTIAL_HEADER = "X-Predict-Partial"
ERROR_STATUS = {
    "unavailable": 503,
    "busy": 503,
    "worker_unavailable": 503,
    "no_files": 400,
    "invalid_form": 400,
    "invalid_image": 400,
    "file_count": 413,
    "file_size": 413,
    "body_size": 413,
    "image_pixels": 413,
    "unsupported": 415,
}


def _page(
    request: Request,
    *,
    error: str | None = None,
    result: Prediction | None = None,
    names: tuple[str, ...] = (),
) -> HTMLResponse:
    predictor: Predictor | None = request.app.state.predictor
    partial = request.method == "POST" and request.headers.get(PARTIAL_HEADER) == "1"
    response = render(
        request,
        "partials/predict_result.html" if partial else "predict.html",
        status_code=ERROR_STATUS[error] if error else 200,
        active="predict",
        limits=settings_of(request).predict,
        model=predictor.manifest if predictor else None,
        rule=predictor.rule if predictor else DEFAULT_RULE,
        unavailable=predictor is None,
        error=error,
        result=result,
        groups=AGE_GROUPS,
        names=names,
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers.append("Vary", PARTIAL_HEADER)
    if partial:
        response.headers[PARTIAL_HEADER] = "1"
    return response


@router.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request) -> HTMLResponse:
    return _page(request)


async def _uploads(request: Request) -> list[Upload] | str:
    if request.app.state.predictor is None:
        return "unavailable"
    try:
        return await read_uploads(request, settings_of(request).predict)
    except UploadError as exc:
        return exc.reason


@router.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request, uploads: Annotated[list[Upload] | str, Depends(_uploads)]
) -> HTMLResponse:
    if isinstance(uploads, str):
        return _page(request, error=uploads)

    predictor: Predictor = request.app.state.predictor
    try:
        prediction = predictor.predict(upload.data for upload in uploads)
    except InferenceBusy as exc:
        return _page(request, error=exc.reason)
    except InvalidImage as exc:
        return _page(request, error=exc.reason)
    return _page(request, result=prediction, names=tuple(upload.name for upload in uploads))
