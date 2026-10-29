"""Games list: filters from the URL, sorting, pagination, and first thumbnails."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import Select, case, exists, func, or_, select, true
from sqlalchemy.orm import Session

from app.core.labels import AGE_GROUPS, EXCLUSION_REASONS
from app.models import Game, JobItem, Screenshot

SORTS = {"rank": "SteamSpy rank", "name": "Name", "label": "Label"}
NO_LABEL = "none"
FETCH_STATUSES = ("pending", "ok", "unavailable", "failed")
YES_NO = ("", "1", "0")


@dataclass(frozen=True)
class GameFilters:
    labels: tuple[str, ...] = ()
    label_source: str = ""
    conflict: str = ""
    in_dataset: str = ""
    exclusion_reason: str = ""
    genres: tuple[str, ...] = ()
    content_flag: int | None = None
    fetch_status: str = ""
    min_valid: int | None = None
    q: str = ""
    job: int | None = None
    sort: str = "rank"
    page: int = 1
    errors: list[str] = field(default_factory=list, compare=False)

    @classmethod
    def from_query(cls, params: Any) -> GameFilters:
        """Parse request query parameters; bad values are dropped and reported."""
        errors: list[str] = []

        def number(name: str) -> int | None:
            raw = (params.get(name) or "").strip()
            if not raw:
                return None
            try:
                return int(raw)
            except ValueError:
                errors.append(f"{name} must be a whole number")
                return None

        def choice(name: str, allowed: tuple[str, ...]) -> str:
            value = params.get(name) or ""
            return value if value in allowed else ""

        labels = tuple(v for v in params.getlist("label") if v in (*AGE_GROUPS, NO_LABEL))
        sort = params.get("sort") or "rank"
        return cls(
            labels=labels,
            label_source=choice("label_source", ("", "PEGI", "ESRB")),
            conflict=choice("conflict", YES_NO),
            in_dataset=choice("in_dataset", YES_NO),
            exclusion_reason=choice("exclusion_reason", ("", *EXCLUSION_REASONS)),
            genres=tuple(v for v in params.getlist("genre") if v),
            content_flag=number("content_flag"),
            fetch_status=choice("fetch_status", ("", *FETCH_STATUSES)),
            min_valid=number("min_valid"),
            q=(params.get("q") or "").strip(),
            job=number("job"),
            sort=sort if sort in SORTS else "rank",
            page=max(1, number("page") or 1),
            errors=errors,
        )

    def query_string(self, **changes: Any) -> str:
        """URL query for these filters, with `changes` applied (page resets unless given)."""
        state = replace(self, **({"page": 1} | changes))
        pairs: list[tuple[str, Any]] = [("label", label) for label in state.labels]
        pairs += [("genre", genre) for genre in state.genres]
        for name in (
            "label_source",
            "conflict",
            "in_dataset",
            "exclusion_reason",
            "fetch_status",
            "q",
        ):
            if value := getattr(state, name):
                pairs.append((name, value))
        for name in ("content_flag", "min_valid", "job"):
            if (value := getattr(state, name)) is not None:
                pairs.append((name, value))
        if state.sort != "rank":
            pairs.append(("sort", state.sort))
        if state.page > 1:
            pairs.append(("page", state.page))
        return urlencode(pairs)

    @property
    def active(self) -> bool:
        """Whether any filter is set (sorting and paging do not count)."""
        return bool(replace(self, sort="rank").query_string())


def apply_filters(query: Select[Any], f: GameFilters) -> Select[Any]:
    if f.labels:
        named = [label for label in f.labels if label != NO_LABEL]
        conditions = [Game.label.in_(named)] if named else []
        if NO_LABEL in f.labels:
            conditions.append(Game.label.is_(None))
        query = query.where(or_(*conditions))
    if f.label_source:
        query = query.where(Game.label_source == f.label_source)
    if f.conflict:
        query = query.where(Game.label_conflict.is_(f.conflict == "1"))
    if f.in_dataset:
        query = query.where(Game.in_dataset.is_(f.in_dataset == "1"))
    if f.exclusion_reason:
        query = query.where(Game.exclusion_reason == f.exclusion_reason)
    if f.genres:
        genre = func.json_each(Game.genres).table_valued("value", joins_implicitly=True)
        query = query.where(exists(select(1).select_from(genre).where(genre.c.value.in_(f.genres))))
    if f.content_flag is not None:
        flag = func.json_each(Game.content_ids).table_valued("value", joins_implicitly=True)
        query = query.where(
            exists(select(1).select_from(flag).where(flag.c.value == f.content_flag))
        )
    if f.fetch_status:
        query = query.where(Game.fetch_status == f.fetch_status)
    if f.min_valid is not None:
        query = query.where(Game.n_screenshots_valid >= f.min_valid)
    if f.q:
        query = query.where(Game.name.icontains(f.q, autoescape=True))
    if f.job is not None:
        query = query.where(Game.appid.in_(select(JobItem.appid).where(JobItem.job_id == f.job)))
    return query


def _order(query: Select[Any], sort: str) -> Select[Any]:
    if sort == "name":
        return query.order_by(func.lower(Game.name), Game.appid)
    if sort == "label":
        label_order = case(
            {group: index for index, group in enumerate(AGE_GROUPS)},
            value=Game.label,
            else_=len(AGE_GROUPS),
        )
        return query.order_by(label_order, Game.steamspy_rank.is_(None), Game.steamspy_rank)
    return query.order_by(Game.steamspy_rank.is_(None), Game.steamspy_rank, Game.appid)


@dataclass(frozen=True)
class GamePage:
    rows: list[dict[str, Any]]
    total: int
    page: int
    pages: int
    first: int
    last: int


def list_games(session: Session, filters: GameFilters, page_size: int) -> GamePage:
    total = session.scalar(apply_filters(select(func.count()).select_from(Game), filters)) or 0
    pages = max(1, -(-total // page_size))
    page = min(filters.page, pages)
    games = list(
        session.scalars(
            _order(apply_filters(select(Game), filters), filters.sort)
            .limit(page_size)
            .offset((page - 1) * page_size)
        )
    )
    thumbs = first_thumbnails(session, [game.appid for game in games])
    first = (page - 1) * page_size + 1 if games else 0
    return GamePage(
        rows=[{"game": game, "thumb": thumbs.get(game.appid)} for game in games],
        total=total,
        page=page,
        pages=pages,
        first=first,
        last=first + len(games) - 1 if games else 0,
    )


def first_thumbnails(session: Session, appids: list[int]) -> dict[int, str]:
    """Local path of each game's first valid screenshot in store order."""
    if not appids:
        return {}
    rows = session.execute(
        select(Screenshot.appid, func.min(Screenshot.order_idx))
        .where(Screenshot.appid.in_(appids), Screenshot.qa_status == "ok")
        .group_by(Screenshot.appid)
    ).all()
    return {appid: f"{appid}/{appid}_{order_idx}.jpg" for appid, order_idx in rows}


def distinct_genres(session: Session) -> list[str]:
    genre = func.json_each(Game.genres).table_valued("value", joins_implicitly=True)
    query = select(genre.c.value).select_from(Game).join(genre, true()).distinct()
    return list(session.scalars(query.order_by(genre.c.value)))


def first_valid_shots(
    session: Session, appids: Sequence[int], per_game: int | None = None
) -> list[Screenshot]:
    """For each game, its first `per_game` (default: all) downloaded `ok` screenshots in store
    order."""
    wanted = set(appids)
    rows = session.scalars(
        select(Screenshot)
        .where(
            Screenshot.appid.in_(wanted),
            Screenshot.qa_status == "ok",
            Screenshot.download_status == "downloaded",
        )
        .order_by(Screenshot.appid, Screenshot.order_idx)
    )
    taken: Counter[int] = Counter()
    chosen = []
    for shot in rows:
        if per_game is None or taken[shot.appid] < per_game:
            taken[shot.appid] += 1
            chosen.append(shot)
    order = {appid: index for index, appid in enumerate(appids)}
    return sorted(chosen, key=lambda shot: (order[shot.appid], shot.order_idx))
