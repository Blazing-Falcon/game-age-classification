"""Annotate (blind, one game at a time) and Annotations (review list and results)."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.config import Settings
from app.core.labels import AGE_GROUPS
from app.services.annotation import (
    AnnotationError,
    ReviewFilters,
    Submission,
    Workspace,
    build_queue,
    open_results,
    progress,
    results,
    results_opened_at,
    review_page,
    save,
    skip,
    tag_tone,
    workspace,
)
from app.web.deps import db_of, render, settings_of

router = APIRouter()
REVIEW_PATH = "/annotations"
CALL_KEYS = {"anak": "J", "remaja": "K", "dewasa": "L"}


def _round(value: str | None) -> int:
    return 2 if value == "2" else 1


def _review_link(value: str) -> str | None:
    """Only links back to the review page, so a form cannot redirect anywhere else."""
    return value if value == REVIEW_PATH or value.startswith(REVIEW_PATH + "?") else None


def _equivalents(settings: Settings) -> dict[str, str]:
    """For the guide: which PEGI and ESRB ratings map to each age group."""
    out = {}
    for group in AGE_GROUPS:
        pegi = [rating for rating, g in settings.labels.pegi.items() if g == group]
        esrb = [rating.upper() for rating, g in settings.labels.esrb.items() if g == group]
        out[group] = f"PEGI {', '.join(pegi)} atau ESRB {', '.join(esrb)}"
    return out


def _page_data(space: Workspace, settings: Settings, state: dict[str, Any]) -> dict[str, Any]:
    """What the annotate page script starts from."""
    aspects = settings.annotation.aspects
    saved_images = space.saved.images if space.saved else {}
    tags = {}
    for shot in space.shots:
        stored = saved_images[shot.id].attributes if shot.id in saved_images else {}
        submitted = state.get("tags", {}).get(shot.id, {})
        tags[str(shot.id)] = {}
        for aspect_id, aspect in aspects.items():
            level = submitted.get(aspect_id, stored.get(aspect_id))
            tags[str(shot.id)][aspect_id] = level if level in aspect.levels else aspect.default
    row = space.saved.row if space.saved else None
    return {
        "images": [
            {
                "id": str(shot.id),
                "src": f"/media/{shot.local_path}",
                "full": shot.url_full,
                "saved": shot.id in saved_images,
            }
            for shot in space.shots
        ],
        "aspects": [
            {
                "id": aspect_id,
                "key": aspect.key,
                "levels": list(aspect.levels),
            }
            for aspect_id, aspect in aspects.items()
        ],
        "tags": tags,
        "call": state.get("call", row.visual_age_direct if row else ""),
        "uncertain": state.get("uncertain", row.uncertain if row else False),
        "recognized": state.get("recognized", row.recognized if row else False),
        "notes": state.get("notes", (row.notes or "") if row else ""),
        "editing": row is not None,
        "flagged": space.game.is_blurred,
        "callKeys": {key.lower(): group for group, key in CALL_KEYS.items()},
    }


def _render_workspace(
    request: Request,
    space: Workspace,
    next_url: str | None,
    error: str | None = None,
    state: dict[str, Any] | None = None,
) -> HTMLResponse:
    settings = settings_of(request)
    due = 0
    if space.queue.round == 1:
        with db_of(request).read() as session:
            due = len(build_queue(session, settings.annotation, 2).pending)
    return render(
        request,
        "annotate.html",
        status_code=400 if error else 200,
        active="Annotate",
        space=space,
        data=_page_data(space, settings, state or {}),
        aspects=settings.annotation.aspects,
        guide=settings.annotation.guide,
        equivalents=_equivalents(settings),
        call_keys=CALL_KEYS,
        due_relabels=due,
        next_url=next_url,
        error=error,
    )


@router.get("/annotate", response_model=None)
def annotate(request: Request) -> Response:
    settings = settings_of(request)
    round_ = _round(request.query_params.get("round"))
    item = request.query_params.get("item", "")
    with db_of(request).read() as session:
        if item.isdigit():
            space = workspace(session, settings, round_, int(item))
        else:
            queue = build_queue(session, settings.annotation, round_)
            appid = queue.next_pending()
            if appid is not None:
                return RedirectResponse(
                    f"/annotate?round={round_}&item={queue.position(appid)}", status_code=303
                )
            space = None
        if space is None:
            queue = build_queue(session, settings.annotation, round_)
            due = len(build_queue(session, settings.annotation, 2).pending)
            return render(
                request,
                "annotate.html",
                status_code=404 if item else 200,
                active="Annotate",
                space=None,
                queue=queue,
                missing_item=item or None,
                due_relabels=due,
            )
    return _render_workspace(request, space, _review_link(request.query_params.get("next", "")))


def _parse_tags(raw: str) -> dict[int, dict[str, object]]:
    try:
        parsed = json.loads(raw or "{}")
        return {int(shot_id): dict(levels) for shot_id, levels in parsed.items()}
    except (ValueError, TypeError, AttributeError):
        raise AnnotationError("The tags sent with the form could not be read.") from None


@router.post("/annotate", response_model=None)
def save_annotation(
    request: Request,
    round_: Annotated[int, Form(alias="round")],
    appid: Annotated[int, Form()],
    item: Annotated[int, Form()],
    call: Annotated[str, Form()] = "",
    tags: Annotated[str, Form()] = "{}",
    uncertain: Annotated[bool, Form()] = False,
    recognized: Annotated[bool, Form()] = False,
    notes: Annotated[str, Form()] = "",
    active_ms: Annotated[int, Form()] = 0,
    next: Annotated[str, Form()] = "",
) -> Response:
    settings = settings_of(request)
    next_url = _review_link(next)
    state: dict[str, Any] = {
        "call": call,
        "uncertain": uncertain,
        "recognized": recognized,
        "notes": notes,
    }
    try:
        parsed = _parse_tags(tags)
        state["tags"] = parsed
        saved = save(
            db_of(request),
            settings,
            Submission(
                round=round_,
                appid=appid,
                call=call,
                tags=parsed,
                uncertain=uncertain,
                recognized=recognized,
                notes=notes,
                active_ms=active_ms,
            ),
        )
    except AnnotationError as exc:
        with db_of(request).read() as session:
            space = workspace(session, settings, round_, item)
        if space is None or space.game.appid != appid:
            return render(
                request,
                "annotate.html",
                status_code=400,
                active="Annotate",
                space=None,
                queue=None,
                error=str(exc),
                due_relabels=0,
            )
        return _render_workspace(request, space, next_url, error=str(exc), state=state)
    if next_url:
        return RedirectResponse(next_url, status_code=303)
    pilot_end = settings.annotation.pilot_games
    if saved.created and round_ == 1 and saved.games_in_round == pilot_end:
        return RedirectResponse(f"{REVIEW_PATH}?pilot=done", status_code=303)
    return RedirectResponse(f"/annotate?round={round_}", status_code=303)


@router.post("/annotate/skip", response_model=None)
def skip_game(
    request: Request,
    round_: Annotated[int, Form(alias="round")],
    appid: Annotated[int, Form()],
) -> Response:
    try:
        skip(db_of(request), round_, appid)
    except AnnotationError as exc:
        return render(
            request,
            "annotate.html",
            status_code=400,
            active="Annotate",
            space=None,
            queue=None,
            error=str(exc),
            due_relabels=0,
        )
    return RedirectResponse(f"/annotate?round={round_}", status_code=303)


def _review_context(request: Request) -> dict[str, Any]:
    settings = settings_of(request)
    config = settings.annotation
    filters = ReviewFilters.from_query(request.query_params, config)
    with db_of(request).read() as session:
        page = review_page(session, settings, filters, settings.ui.page_size)
        opened = results_opened_at(session)
    return {
        "filters": filters,
        "page": page,
        "opened": opened,
        "aspects": config.aspects,
        "age_groups": AGE_GROUPS,
        "tone": lambda aspect, level: tag_tone(aspect, level, config),
    }


@router.get("/annotations", response_class=HTMLResponse)
def annotations_page(request: Request) -> HTMLResponse:
    settings = settings_of(request)
    context = _review_context(request)
    with db_of(request).read() as session:
        summary = progress(session, settings)
        found = results(session, settings) if context["opened"] else None
    return render(
        request,
        "annotations.html",
        active="Annotate",
        progress=summary,
        results=found,
        pilot_done=request.query_params.get("pilot") == "done",
        **context,
    )


@router.get("/annotations/list", response_class=HTMLResponse)
def annotations_list(request: Request) -> HTMLResponse:
    context = _review_context(request)
    response = render(request, "partials/annotations_list.html", **context)
    query = context["filters"].query_string(page=context["page"].page)
    response.headers["HX-Push-Url"] = f"{REVIEW_PATH}?{query}" if query else REVIEW_PATH
    return response


@router.post("/annotations/results", response_model=None)
def reveal_results(request: Request) -> Response:
    open_results(db_of(request))
    return RedirectResponse(f"{REVIEW_PATH}#results", status_code=303)
