"""Render the Predict page and handle its in-memory screenshot uploads."""

from __future__ import annotations

from base64 import b64encode
from time import perf_counter
from typing import Annotated, Any, get_args

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from app.core.labels import AGE_GROUPS
from app.core.predict import DEFAULT_RULE
from app.services.predict import ExplainMethod, InferenceBusy, InvalidImage, Prediction, Predictor
from app.web.deps import render, settings_of
from app.web.uploads import PredictForm, UploadError, read_form

router = APIRouter()
PARTIAL_HEADER = "X-Predict-Partial"
METHODS: tuple[str, ...] = get_args(ExplainMethod)
ERROR_STATUS = {
    "unavailable": 503,
    "busy": 503,
    "worker_unavailable": 503,
    "no_files": 400,
    "invalid_form": 400,
    "invalid_image": 400,
    "unknown_model": 400,
    "file_count": 413,
    "file_size": 413,
    "body_size": 413,
    "image_pixels": 413,
    "unsupported": 415,
}


def _render(
    request: Request, template: str, *, partial: bool, error: str | None, **context: Any
) -> HTMLResponse:
    response = render(
        request,
        template,
        status_code=ERROR_STATUS[error] if error else 200,
        limits=settings_of(request).predict,
        error=error,
        groups=AGE_GROUPS,
        **context,
    )
    response.headers["Cache-Control"] = "no-store"
    response.headers.append("Vary", PARTIAL_HEADER)
    if partial:
        response.headers[PARTIAL_HEADER] = "1"
    return response


def _page(
    request: Request,
    *,
    key: str | None = None,
    error: str | None = None,
    result: Prediction | None = None,
    names: tuple[str, ...] = (),
) -> HTMLResponse:
    predictors: dict[str, Predictor] = request.app.state.predictors
    partial = request.method == "POST" and request.headers.get(PARTIAL_HEADER) == "1"
    selected = key if key in predictors else next(iter(predictors), None)
    return _render(
        request,
        "partials/predict_result.html" if partial else "predict.html",
        partial=partial,
        error=error,
        active="predict",
        predictors=predictors,
        selected=selected,
        default_rule=DEFAULT_RULE,
        methods=METHODS,
        result=result,
        names=names,
    )


@router.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request) -> HTMLResponse:
    return _page(request)


async def _form(request: Request) -> PredictForm | str:
    if not request.app.state.predictors:
        return "unavailable"
    config = settings_of(request).predict
    max_files = 1 if request.url.path.endswith("/explain") else config.max_files
    try:
        return await read_form(request, config, max_files)
    except UploadError as exc:
        return exc.reason


Form = Annotated[PredictForm | str, Depends(_form)]


def _predictor(request: Request, form: PredictForm) -> Predictor | None:
    predictors: dict[str, Predictor] = request.app.state.predictors
    return predictors.get(form.fields.get("model", next(iter(predictors))))


@router.post("/predict", response_class=HTMLResponse)
def predict(request: Request, form: Form) -> HTMLResponse:
    if isinstance(form, str):
        return _page(request, error=form)
    predictor = _predictor(request, form)
    if predictor is None:
        return _page(request, error="unknown_model")
    key = predictor.bundle.key
    try:
        prediction = predictor.predict(upload.data for upload in form.uploads)
    except (InferenceBusy, InvalidImage) as exc:
        return _page(request, key=key, error=exc.reason)
    names = tuple(upload.name for upload in form.uploads)
    return _page(request, key=key, result=prediction, names=names)


@router.post("/predict/explain", response_class=HTMLResponse)
def explain(request: Request, form: Form) -> HTMLResponse:
    """Explain one screenshot. The browser sends the file again because nothing was kept."""

    def answer(error: str | None = None, **context: Any) -> HTMLResponse:
        return _render(
            request,
            "partials/predict_explanation.html",
            partial=True,
            error=error,
            **context,
        )

    if isinstance(form, str):
        return answer(form)
    predictor = _predictor(request, form)
    method = form.fields.get("method")
    if predictor is None:
        return answer("unknown_model")
    if method not in METHODS:
        return answer("invalid_form")
    started = perf_counter()
    try:
        explanation = predictor.explain(form.uploads[0].data, method)
    except (InferenceBusy, InvalidImage) as exc:
        return answer(exc.reason)
    return answer(
        method=method,
        probabilities=explanation.probabilities,
        predicted=AGE_GROUPS[int(explanation.probabilities.argmax())],
        overlays=[
            f"data:image/png;base64,{b64encode(overlay).decode('ascii')}"
            for overlay in explanation.overlays
        ],
        seconds=perf_counter() - started,
    )
