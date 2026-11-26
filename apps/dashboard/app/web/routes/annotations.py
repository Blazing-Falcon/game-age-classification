"""Read-only list and agreement summary for saved annotations."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from app.core.labels import AGE_GROUPS
from app.services.annotation import ReviewFilters, results, review_page, tag_tone
from app.web.deps import cached, db_of, render, settings_of

router = APIRouter()


def _review_context(request: Request) -> dict[str, Any]:
    settings = settings_of(request)
    config = settings.annotation
    filters = ReviewFilters.from_query(request.query_params, config)

    def compute_page() -> Any:
        with db_of(request).read() as session:
            return review_page(session, settings, filters, settings.ui.page_size)

    page = cached(request, "annotation_pages", filters, compute_page, size=256)
    return {
        "filters": filters,
        "page": page,
        "aspects": config.aspects,
        "age_groups": AGE_GROUPS,
        "tone": lambda aspect, level: tag_tone(aspect, level, config),
    }


@router.get("/annotations", response_class=HTMLResponse)
def annotations_page(request: Request) -> HTMLResponse:
    def compute_results() -> Any:
        with db_of(request).read() as session:
            return results(session, settings_of(request))

    summary = cached(request, "annotation_results", None, compute_results, size=1)
    return render(
        request,
        "annotations.html",
        active="annotations",
        results=summary,
        **_review_context(request),
    )


@router.get("/annotations/list", response_class=HTMLResponse)
def annotations_list(request: Request) -> HTMLResponse:
    context = _review_context(request)
    response = render(request, "partials/annotations_list.html", **context)
    query = context["filters"].query_string(page=context["page"].page)
    response.headers["HX-Push-Url"] = f"/annotations?{query}" if query else "/annotations"
    return response
