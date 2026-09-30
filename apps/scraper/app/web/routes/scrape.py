"""New scrape form, live estimate, and job creation."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel

from app.db import utcnow
from app.scraper.jobs import (
    PRESETS,
    JobParams,
    JobParamsError,
    create_job,
    parse_appid_list,
    parse_page_range,
    validate_params,
)
from app.services.estimate import estimate
from app.web.deps import db_of, render, settings_of

router = APIRouter()


class ScrapeForm(BaseModel):
    """Raw form values; `to_params` turns them into job parameters."""

    source: str = "steamspy"
    preset: str = "test"
    custom_kind: str = "top_n"
    top_n: str = ""
    pages: str = ""
    appids: str = ""
    existing_policy: str = "skip"
    screenshot_cap: str = ""
    download_scope: str = ""

    def to_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "existing_policy": self.existing_policy,
            "screenshot_cap": _int_or_none(self.screenshot_cap, "screenshots per game"),
            "download_scope": self.download_scope or None,
        }
        if self.source == "appids":
            appids = parse_appid_list(self.appids)
            return params | {"source": "appids", "preset": "appids", "appids": appids}
        if self.preset != "custom":
            return params | {"source": "steamspy", "preset": self.preset}
        if self.custom_kind == "pages":
            if not self.pages.strip():
                raise JobParamsError("enter a SteamSpy page range, like 2-4")
            return params | {
                "source": "steamspy",
                "preset": "custom",
                "pages": parse_page_range(self.pages),
            }
        return params | {
            "source": "steamspy",
            "preset": "custom",
            "top_n": _int_or_none(self.top_n, "top N"),
        }


def _int_or_none(text: str, label: str) -> int | None:
    text = text.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        raise JobParamsError(f"{label} must be a whole number") from None


def _form_context(request: Request, form: ScrapeForm) -> dict[str, Any]:
    settings = settings_of(request)
    return {
        "active": "Scrape",
        "form": form,
        "presets": [
            ("test", "Test", f"first {PRESETS['test'][1]} games of page 0"),
            ("top_1000", "Top 1,000", "SteamSpy page 0"),
            ("top_5000", "Top 5,000", "pages 0-4"),
            ("top_10000", "Top 10,000", "pages 0-9"),
            ("custom", "Custom", "top N or a page range"),
        ],
        "cap_default": settings.screenshots.cap_default,
        "cap_max": settings.screenshots.cap_max,
        "scope_default": settings.screenshots.download_scope_default,
    }


def _estimate_context(request: Request, form: ScrapeForm) -> dict[str, Any]:
    settings = settings_of(request)
    try:
        params: JobParams = validate_params(form.to_params(), settings)
    except JobParamsError as exc:
        return {"error": str(exc)}
    with db_of(request).read() as session:
        result = estimate(session, settings, params, utcnow().date())
    return {"estimate": result, "params": params}


@router.get("/scrape/new", response_class=HTMLResponse)
def new_scrape(request: Request) -> HTMLResponse:
    form = ScrapeForm()
    return render(
        request,
        "scrape_new.html",
        **_form_context(request, form),
        **_estimate_context(request, form),
    )


@router.post("/scrape/estimate", response_class=HTMLResponse)
def scrape_estimate(request: Request, form: Annotated[ScrapeForm, Form()]) -> HTMLResponse:
    return render(request, "partials/estimate.html", **_estimate_context(request, form))


@router.post("/jobs", response_model=None)
def start_scrape(request: Request, form: Annotated[ScrapeForm, Form()]) -> Response:
    settings = settings_of(request)
    try:
        params = validate_params(form.to_params(), settings)
    except JobParamsError as exc:
        return render(
            request,
            "scrape_new.html",
            status_code=400,
            form_error=str(exc),
            **_form_context(request, form),
            **_estimate_context(request, form),
        )
    job_id = create_job(db_of(request), params)
    return RedirectResponse(f"/jobs/{job_id}", status_code=303)
