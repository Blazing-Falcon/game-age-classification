"""Read-only annotation review and agreement statistics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import AnnotationConfig, Settings
from app.core.annotation import (
    Shown,
    cohen_kappa,
    is_younger,
    mcnemar_p,
    oldest,
    shown_aspects,
    visual_age,
)
from app.core.labels import AGE_GROUPS
from app.models import Annotation, Game, Screenshot
from app.services.games import first_valid_shots

ANNOTATOR = "owner"


@dataclass(frozen=True)
class GameAnnotation:
    row: Annotation  # the game row
    images: dict[int, Annotation]  # screenshot ID → screenshot row

    @property
    def appid(self) -> int:
        return self.row.appid


def load_annotations(
    session: Session, round_: int | None = None, appids: Sequence[int] | None = None
) -> dict[tuple[int, int], GameAnnotation]:
    """Annotations keyed by (round, app ID)."""
    query = select(Annotation).where(Annotation.annotator == ANNOTATOR)
    if round_ is not None:
        query = query.where(Annotation.round == round_)
    if appids is not None:
        query = query.where(Annotation.appid.in_(appids))
    games: dict[tuple[int, int], Annotation] = {}
    images: dict[tuple[int, int], dict[int, Annotation]] = defaultdict(dict)
    for row in session.scalars(query):
        if row.target_type == "game":
            games[(row.round, row.appid)] = row
        else:
            images[(row.round, row.appid)][row.target_id] = row
    return {key: GameAnnotation(row, images.get(key, {})) for key, row in games.items()}


def _dataset_appids(session: Session) -> list[int]:
    return list(session.scalars(select(Game.appid).where(Game.in_dataset.is_(True))))


def shots_by_game(session: Session, appids: Sequence[int]) -> dict[int, list[Screenshot]]:
    """The screenshots shown for annotation: every valid downloaded one, in store order."""
    grouped: dict[int, list[Screenshot]] = defaultdict(list)
    for shot in first_valid_shots(session, appids):
        grouped[shot.appid].append(shot)
    return grouped


# ---------- The queue ----------


def tag_tone(aspect: str, level: str, config: AnnotationConfig) -> str:
    """Which age group the visual-age rule gives this tag on its own, or `neutral`."""
    if level in config.visual_age.dewasa.get(aspect, ()):
        return "dewasa"
    if level in config.visual_age.remaja.get(aspect, ()):
        return "remaja"
    return "neutral"


def image_ages(annotation: GameAnnotation, config: AnnotationConfig) -> list[str | None]:
    return [visual_age(image.attributes, config.visual_age) for image in annotation.images.values()]


YES = "1"


@dataclass(frozen=True)
class ReviewFilters:
    round: int = 1
    call: str = ""
    aspect: str = ""
    uncertain: bool = False
    recognized: bool = False
    notes: bool = False
    official: str = ""
    agreement: str = ""
    page: int = 1

    @classmethod
    def from_query(cls, params: Any, config: AnnotationConfig) -> ReviewFilters:
        def choice(name: str, allowed: Sequence[str]) -> str:
            value = params.get(name) or ""
            return value if value in allowed else ""

        page = params.get("page") or ""
        return cls(
            round=2 if params.get("round") == "2" else 1,
            call=choice("call", AGE_GROUPS),
            aspect=choice("aspect", list(config.aspects)),
            uncertain=params.get("uncertain") == YES,
            recognized=params.get("recognized") == YES,
            notes=params.get("notes") == YES,
            official=choice("official", AGE_GROUPS),
            agreement=choice("agreement", ("agree", "disagree")),
            page=int(page) if page.isdigit() and int(page) > 0 else 1,
        )

    def query_string(self, **changes: Any) -> str:
        state = replace(self, **({"page": 1} | changes))
        pairs: list[tuple[str, Any]] = []
        if state.round != 1:
            pairs.append(("round", state.round))
        for name in ("call", "aspect", "official", "agreement"):
            if value := getattr(state, name):
                pairs.append((name, value))
        for name in ("uncertain", "recognized", "notes"):
            if getattr(state, name):
                pairs.append((name, YES))
        if state.page > 1:
            pairs.append(("page", state.page))
        return urlencode(pairs)

    @property
    def active(self) -> bool:
        return bool(replace(self, round=1).query_string())


@dataclass(frozen=True)
class Thumb:
    path: str
    tagged: bool


@dataclass(frozen=True)
class ReviewRow:
    game: Game
    annotation: GameAnnotation
    thumbs: list[Thumb]
    shown: list[Shown]
    visual_age: str | None

    @property
    def agrees(self) -> bool:
        return self.annotation.row.visual_age_direct == self.game.label


@dataclass(frozen=True)
class ReviewPage:
    rows: list[ReviewRow]
    total: int
    page: int
    pages: int


def review_page(
    session: Session, settings: Settings, filters: ReviewFilters, page_size: int
) -> ReviewPage:
    config = settings.annotation
    annotations = {
        appid: annotation
        for (_, appid), annotation in load_annotations(session, filters.round).items()
    }
    games = {
        game.appid: game
        for game in session.scalars(select(Game).where(Game.appid.in_(list(annotations))))
    }

    def keep(annotation: GameAnnotation) -> bool:
        row, game = annotation.row, games[annotation.appid]
        if filters.call and row.visual_age_direct != filters.call:
            return False
        if filters.aspect and not any(
            image.attributes.get(filters.aspect, config.aspects[filters.aspect].default)
            != config.aspects[filters.aspect].default
            for image in annotation.images.values()
        ):
            return False
        if (filters.uncertain and not row.uncertain) or (filters.recognized and not row.recognized):
            return False
        if filters.notes and not row.notes:
            return False
        if filters.official and game.label != filters.official:
            return False
        if filters.agreement:
            return (row.visual_age_direct == game.label) == (filters.agreement == "agree")
        return True

    matched = sorted(
        (a for a in annotations.values() if keep(a)),
        key=lambda a: a.row.created_at,
        reverse=True,
    )
    pages = max(1, -(-len(matched) // page_size))
    page = min(filters.page, pages)
    chunk = matched[(page - 1) * page_size : page * page_size]
    shots = shots_by_game(session, [a.appid for a in chunk])
    rows = []
    for annotation in chunk:
        images = annotation.images
        thumbs = [
            Thumb(
                shot.local_path or "",
                shot.id in images
                and any(
                    images[shot.id].attributes.get(aspect_id, aspect.default) != aspect.default
                    for aspect_id, aspect in config.aspects.items()
                ),
            )
            for shot in shots.get(annotation.appid, [])
        ]
        rows.append(
            ReviewRow(
                game=games[annotation.appid],
                annotation=annotation,
                thumbs=thumbs,
                shown=shown_aspects(
                    (image.attributes for image in images.values()), config.aspects
                ),
                visual_age=oldest(image_ages(annotation, config)),
            )
        )
    return ReviewPage(rows=rows, total=len(matched), page=page, pages=pages)


# ---------- Results ----------


@dataclass(frozen=True)
class AspectConsistency:
    aspect: str
    images: int
    agree: int
    kappa: float | None


@dataclass(frozen=True)
class Consistency:
    games: int
    agree: int
    kappa: float | None
    aspects: list[AspectConsistency]
    toward: int  # calls that moved from disagreeing with the official label to agreeing
    away: int  # calls that moved from agreeing to disagreeing
    p_value: float | None


@dataclass(frozen=True)
class Results:
    games: int
    agree: int
    kappa: float | None
    younger: int
    older: int
    confusion: dict[str, Counter[str]]  # official label → call → games
    rule_confusion: dict[str, Counter[str]]  # official label → rule visual age ("" = none)
    rule_agree: int
    prevalence: list[tuple[str, dict[str, tuple[int, int]]]]  # aspect → group → (shown, games)
    uncertain: int
    recognized: int
    consistency: Consistency | None
    by_group: dict[str, int] = field(default_factory=dict)  # official label → games


def results(session: Session, settings: Settings) -> Results:
    config = settings.annotation
    dataset = set(_dataset_appids(session))
    annotations = load_annotations(session)
    first = {a.appid: a for (r, _), a in annotations.items() if r == 1 and a.appid in dataset}
    second = {a.appid: a for (r, _), a in annotations.items() if r == 2 and a.appid in first}
    labels = dict(
        session.execute(select(Game.appid, Game.label).where(Game.appid.in_(list(first)))).all()
    )

    confusion: dict[str, Counter[str]] = {group: Counter() for group in AGE_GROUPS}
    rule_confusion: dict[str, Counter[str]] = {group: Counter() for group in AGE_GROUPS}
    shown_games: dict[str, Counter[str]] = {aspect: Counter() for aspect in config.aspects}
    pairs = []
    for appid, annotation in first.items():
        official, call = labels[appid], annotation.row.visual_age_direct
        confusion[official][call] += 1
        rule_confusion[official][oldest(image_ages(annotation, config)) or ""] += 1
        for shown in shown_aspects(
            (image.attributes for image in annotation.images.values()), config.aspects
        ):
            shown_games[shown.aspect][official] += 1
        pairs.append((official, call))
    by_group = Counter(labels[appid] for appid in first)

    return Results(
        games=len(first),
        agree=sum(official == call for official, call in pairs),
        kappa=cohen_kappa(pairs),
        younger=sum(is_younger(call, official) for official, call in pairs),
        older=sum(is_younger(official, call) for official, call in pairs),
        confusion=confusion,
        rule_confusion=rule_confusion,
        rule_agree=sum(rule_confusion[group][group] for group in AGE_GROUPS),
        prevalence=[
            (aspect, {group: (shown_games[aspect][group], by_group[group]) for group in AGE_GROUPS})
            for aspect in config.aspects
        ],
        uncertain=sum(a.row.uncertain for a in first.values()),
        recognized=sum(a.row.recognized for a in first.values()),
        consistency=_consistency(first, second, labels, config) if second else None,
        by_group=dict(by_group),
    )


def _consistency(
    first: Mapping[int, GameAnnotation],
    second: Mapping[int, GameAnnotation],
    labels: Mapping[int, str],
    config: AnnotationConfig,
) -> Consistency:
    calls = [
        (first[a].row.visual_age_direct or "", second[a].row.visual_age_direct or "")
        for a in second
    ]
    toward = away = 0
    for appid in second:
        was = first[appid].row.visual_age_direct == labels[appid]
        now = second[appid].row.visual_age_direct == labels[appid]
        toward += not was and now
        away += was and not now
    aspects = []
    for aspect_id in config.aspects:
        image_pairs = [
            (image.attributes.get(aspect_id, ""), later.attributes.get(aspect_id, ""))
            for appid in second
            for shot_id, image in first[appid].images.items()
            if (later := second[appid].images.get(shot_id)) is not None
        ]
        aspects.append(
            AspectConsistency(
                aspect=aspect_id,
                images=len(image_pairs),
                agree=sum(a == b for a, b in image_pairs),
                kappa=cohen_kappa(image_pairs),
            )
        )
    return Consistency(
        games=len(calls),
        agree=sum(a == b for a, b in calls),
        kappa=cohen_kappa(calls),
        aspects=aspects,
        toward=toward,
        away=away,
        p_value=mcnemar_p(toward, away),
    )
