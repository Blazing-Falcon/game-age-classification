"""Gallery: dataset screenshots in a seeded random order, with an in-page viewer."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import select

from app.models import Game, Screenshot
from app.services.gallery import (
    SEED_MAX,
    GalleryFilters,
    gallery_order,
    label_choices,
    new_seed,
    tiles,
)
from app.services.games import distinct_genres
from app.web.deps import cached, db_of, render, settings_of
from app.web.routes.games import label_reasoning

router = APIRouter()


def _seed(request: Request) -> int | None:
    raw = request.query_params.get("seed", "")
    return int(raw) if raw.isdigit() and 0 < int(raw) <= SEED_MAX else None


def _order(request: Request, filters: GalleryFilters) -> list[tuple[int, int]]:
    def compute() -> list[tuple[int, int]]:
        with db_of(request).read() as session:
            return gallery_order(session, filters)

    return cached(request, "gallery_orders", filters, compute, size=16)


def _batch(request: Request, filters: GalleryFilters, page: int) -> dict[str, Any]:
    settings = settings_of(request)
    size = settings.ui.page_size
    order = _order(request, filters)
    with db_of(request).read() as session:
        batch = tiles(session, [shot for shot, _ in order[(page - 1) * size : page * size]])
    return {
        "filters": filters,
        "tiles": batch,
        "total": len(order),
        "games": len({appid for _, appid in order}),
        "page": page,
        "next_page": page + 1 if page * size < len(order) else None,
    }


@router.get("/gallery", response_model=None)
def gallery(request: Request) -> Response:
    seed = _seed(request)
    shuffle = bool(request.query_params.get("shuffle"))
    if seed is None or shuffle:
        # Opening the gallery always starts from the configured seed; only Shuffle randomizes.
        chosen = new_seed() if shuffle else settings_of(request).ui.gallery_seed
        kept = [
            (key, value)
            for key, value in request.query_params.multi_items()
            if key not in ("seed", "shuffle", "image")
        ]
        query = urlencode([("seed", chosen), *kept])
        return RedirectResponse(f"/gallery?{query}", status_code=303)
    filters = GalleryFilters.from_query(request.query_params, seed)
    with db_of(request).read() as session:
        genres = distinct_genres(session)
    image = request.query_params.get("image", "")
    return render(
        request,
        "gallery.html",
        active="gallery",
        genres=genres,
        label_options=label_choices(),
        content_flags=settings_of(request).content_flags.names,
        open_image=int(image) if image.isdigit() else None,
        **_batch(request, filters, 1),
    )


@router.get("/gallery/grid", response_class=HTMLResponse)
def gallery_grid(request: Request) -> HTMLResponse:
    seed = _seed(request)
    if seed is None:
        raise HTTPException(status_code=400, detail="seed is required")
    page = request.query_params.get("page", "1")
    filters = GalleryFilters.from_query(request.query_params, seed)
    context = _batch(request, filters, int(page) if page.isdigit() and int(page) > 0 else 1)
    return render(request, "partials/gallery_tiles.html", **context)


@router.get("/gallery/view/{screenshot_id}", response_class=HTMLResponse)
def gallery_view(request: Request, screenshot_id: int) -> HTMLResponse:
    settings = settings_of(request)
    seed = _seed(request) or 1
    filters = GalleryFilters.from_query(request.query_params, seed)
    with db_of(request).read() as session:
        row = session.execute(
            select(Screenshot, Game)
            .join(Game, Game.appid == Screenshot.appid)
            .where(
                Screenshot.id == screenshot_id,
                Screenshot.local_path.is_not(None),
                Screenshot.download_status == "downloaded",
                Screenshot.qa_status != "broken",
            )
        ).first()
        if row is None:
            raise HTTPException(status_code=404, detail=f"screenshot {screenshot_id} not found")
    order = [shot for shot, _ in _order(request, filters)]
    shot, game = row
    index = order.index(screenshot_id) if screenshot_id in order else None
    names = settings.content_flags.names
    return render(
        request,
        "partials/gallery_viewer.html",
        shot=shot,
        game=game,
        rating_reasons=label_reasoning(game, settings.labels),
        flags=[(flag, names.get(flag)) for flag in game.content_ids],
        position=index + 1 if index is not None else None,
        total=len(order),
        prev_id=order[index - 1] if index else None,
        next_id=order[index + 1] if index is not None and index + 1 < len(order) else None,
    )
