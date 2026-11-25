"""Games list with filters, game details, and saved raw JSON."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.config import LabelsConfig, Settings
from app.core.labels import AGE_GROUPS, EXCLUSION_REASONS, map_label
from app.core.parsing import parse_board
from app.models import Game, Screenshot
from app.services.games import (
    FETCH_STATUSES,
    NO_LABEL,
    SORTS,
    GameFilters,
    distinct_genres,
    list_games,
)
from app.web.deps import db_of, render, settings_of

router = APIRouter()
BOARD_ORDER = ("pegi", "esrb")


def _list_context(request: Request) -> dict[str, Any]:
    settings = settings_of(request)
    filters = GameFilters.from_query(request.query_params)
    with db_of(request).read() as session:
        page = list_games(session, filters, settings.ui.page_size)
        genres = distinct_genres(session)
    return {
        "filters": filters,
        "page": page,
        "genres": genres,
        "label_choices": (*AGE_GROUPS, NO_LABEL),
        "reasons": EXCLUSION_REASONS,
        "fetch_statuses": FETCH_STATUSES,
        "content_flags": settings.content_flags.names,
        "sorts": SORTS,
    }


@router.get("/games", response_class=HTMLResponse)
def games_list(request: Request) -> HTMLResponse:
    return render(request, "games.html", active="games", **_list_context(request))


@router.get("/games/table", response_class=HTMLResponse)
def games_table(request: Request) -> HTMLResponse:
    context = _list_context(request)
    response = render(request, "partials/games_table.html", **context)
    query = context["filters"].query_string(page=context["page"].page)
    response.headers["HX-Push-Url"] = f"/games?{query}" if query else "/games"
    return response


def label_reasoning(game: Game, labels: LabelsConfig) -> list[tuple[str, dict[str, str]]]:
    raw = game.ratings_raw or {}
    parts = []
    mapped = map_label(
        parse_board("pegi", {"rating": game.pegi_rating}),
        parse_board("esrb", {"rating": game.esrb_rating}),
        labels,
    )
    if game.pegi_rating:
        parts.append(
            (
                "rating",
                {"board": "PEGI", "rating": game.pegi_rating, "group": mapped.pegi_label or ""},
            )
        )
    elif "pegi" in raw:
        parts.append(("board_without_rating", {"board": "PEGI"}))
    if game.esrb_rating:
        rating = game.esrb_rating.strip().lower()
        if rating == "rp":
            parts.append(("pending", {}))
        else:
            parts.append(
                (
                    "rating",
                    {"board": "ESRB", "rating": rating.upper(), "group": mapped.esrb_label or ""},
                )
            )
    elif "esrb" in raw:
        parts.append(("board_without_rating", {"board": "ESRB"}))
    if game.label_conflict:
        parts.append(("conflict", {}))
    elif game.label_source:
        parts.append(("source", {"board": game.label_source}))
    elif game.label_status in ("unmapped_rating", "invalid_rating"):
        parts.append((game.label_status, {}))
    elif game.fetch_status == "ok":
        parts.append(("no_rating", {}))
    return parts


def load_raw(raw_dir: Path, appid: int) -> Any | None:
    path = raw_dir / "appdetails" / f"{appid}.json.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def rating_rows(game: Game) -> list[dict[str, Any]]:
    raw = game.ratings_raw or {}
    names = [name for name in BOARD_ORDER if name in raw]
    names += sorted(name for name in raw if name not in BOARD_ORDER)
    rows = []
    for name in names:
        board_raw = raw[name] if isinstance(raw[name], dict) else {}
        board = parse_board(name, board_raw)
        rows.append(
            {
                "board": name,
                "rating": board.rating,
                "descriptors": board.descriptors,
                "interactive": board.interactive_elements,
                "unofficial": board.generated,
                "required_age": board_raw.get("required_age"),
            }
        )
    return rows


def _game_context(request: Request, appid: int) -> dict[str, Any]:
    settings: Settings = settings_of(request)
    with db_of(request).read() as session:
        game = session.get(Game, appid)
        if game is None:
            raise HTTPException(status_code=404, detail=f"app {appid} is not in the database")
        shots = list(
            session.scalars(
                select(Screenshot).where(Screenshot.appid == appid).order_by(Screenshot.order_idx)
            )
        )
        aliases = list(session.scalars(select(Game.appid).where(Game.canonical_appid == appid)))
        edition = (
            list(
                session.scalars(
                    select(Game)
                    .where(Game.edition_group == game.edition_group)
                    .order_by(Game.appid)
                )
            )
            if game.edition_group is not None
            else []
        )
    names = settings.content_flags.names
    owners = (game.steamspy_owners or "").replace(",", "").split(" .. ")
    return {
        "game": game,
        "rating_reasons": label_reasoning(game, settings.labels),
        "ratings": rating_rows(game),
        "flags": [(flag, names.get(flag)) for flag in game.content_ids],
        "owners": [int(value) for value in owners] if all(v.isdecimal() for v in owners) else None,
        "shots": shots,
        "shots_shown": settings.ui.game_screenshots_shown,
        "aliases": aliases,
        "edition": edition,
    }


@router.get("/games/{appid}", response_class=HTMLResponse)
def game_page(request: Request, appid: int) -> HTMLResponse:
    return render(request, "game.html", active="games", **_game_context(request, appid))


@router.get("/games/{appid}/raw", response_class=HTMLResponse)
def game_raw(request: Request, appid: int) -> HTMLResponse:
    raw_dir = settings_of(request).paths.raw_dir
    payload = load_raw(raw_dir, appid)
    if payload is None:
        with db_of(request).read() as session:
            alias = session.scalar(select(Game.appid).where(Game.canonical_appid == appid))
        payload = load_raw(raw_dir, alias) if alias is not None else None
    text = json.dumps(payload, indent=2, ensure_ascii=False) if payload is not None else None
    return render(request, "partials/raw_json.html", raw=text)
