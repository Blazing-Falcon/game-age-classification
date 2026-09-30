"""Gallery: screenshots in a seeded random order, and the details shown in the viewer."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.labels import AGE_GROUPS
from app.models import Game, Screenshot
from app.services.games import NO_LABEL, GameFilters, apply_filters

SEED_MAX = 999_999


def new_seed() -> int:
    return random.randint(1, SEED_MAX)


def seeded_key(seed: int, screenshot_id: int) -> bytes:
    """Sort key for the shuffle. A keyed hash (not a shuffled list) keeps the order the same on
    every run, and new screenshots land at random places without reordering the others."""
    return hashlib.blake2b(f"{seed}:{screenshot_id}".encode(), digest_size=8).digest()


@dataclass(frozen=True)
class GalleryFilters:
    seed: int
    labels: tuple[str, ...] = ()
    genres: tuple[str, ...] = ()
    content_flag: int | None = None
    everything: bool = False  # every downloaded screenshot instead of the dataset images

    @classmethod
    def from_query(cls, params: Any, seed: int) -> GalleryFilters:
        games = GameFilters.from_query(params)
        return cls(
            seed=seed,
            labels=games.labels,
            genres=games.genres,
            content_flag=games.content_flag,
            everything=params.get("all") == "1",
        )

    def query_string(self, **changes: Any) -> str:
        state = replace(self, **changes)
        pairs: list[tuple[str, Any]] = [("seed", state.seed)]
        pairs += [("label", label) for label in state.labels]
        pairs += [("genre", genre) for genre in state.genres]
        if state.content_flag is not None:
            pairs.append(("content_flag", state.content_flag))
        if state.everything:
            pairs.append(("all", "1"))
        return urlencode(pairs)

    def game_filters(self) -> GameFilters:
        return GameFilters(
            labels=self.labels,
            genres=self.genres,
            content_flag=self.content_flag,
            in_dataset="" if self.everything else "1",
        )


def gallery_order(
    session: Session, filters: GalleryFilters, per_game: int
) -> list[tuple[int, int]]:
    """(screenshot ID, app ID) for every image in the pool, in the seed's order.

    The dataset pool is what an export with `per_game` screenshots contains: the first valid
    screenshots in store order of each game in the dataset. `everything` adds every downloaded
    screenshot that can be shown (blank and duplicate ones included, broken ones not)."""
    games = apply_filters(select(Game.appid), filters.game_filters()).subquery()
    if filters.everything:
        query = select(Screenshot.id, Screenshot.appid).where(
            Screenshot.appid.in_(select(games.c.appid)),
            Screenshot.download_status == "downloaded",
            Screenshot.qa_status != "broken",
        )
    else:
        position = (
            func.row_number()
            .over(partition_by=Screenshot.appid, order_by=Screenshot.order_idx)
            .label("position")
        )
        valid = (
            select(Screenshot.id, Screenshot.appid, position)
            .where(
                Screenshot.appid.in_(select(games.c.appid)),
                Screenshot.download_status == "downloaded",
                Screenshot.qa_status == "ok",
            )
            .subquery()
        )
        query = select(valid.c.id, valid.c.appid).where(valid.c.position <= per_game)
    rows = [(screenshot_id, appid) for screenshot_id, appid in session.execute(query)]
    return sorted(rows, key=lambda row: seeded_key(filters.seed, row[0]))


@dataclass(frozen=True)
class Tile:
    screenshot: Screenshot
    game: Game


def tiles(session: Session, ids: list[int]) -> list[Tile]:
    """Screenshots with their games, in the given order."""
    if not ids:
        return []
    rows = session.execute(
        select(Screenshot, Game)
        .join(Game, Game.appid == Screenshot.appid)
        .where(Screenshot.id.in_(ids))
    ).all()
    by_id = {shot.id: Tile(shot, game) for shot, game in rows}
    return [by_id[i] for i in ids if i in by_id]


def label_choices() -> tuple[str, ...]:
    return (*AGE_GROUPS, NO_LABEL)
