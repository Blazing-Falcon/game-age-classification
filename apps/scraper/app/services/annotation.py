"""Annotation: the queue, saving and skipping, the review list, results, and export rows."""

from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.config import AnnotationConfig, Settings
from app.core.annotation import (
    RelabelCandidate,
    Shown,
    TagError,
    clean_tags,
    cohen_kappa,
    is_younger,
    mcnemar_p,
    oldest,
    relabel_picks,
    shown_aspects,
    visual_age,
)
from app.core.labels import AGE_GROUPS
from app.core.shuffle import seeded_key
from app.db import Database, utcnow
from app.models import Annotation, AnnotationSkip, Game, Screenshot, SettingKV
from app.services.games import first_valid_shots

ANNOTATOR = "owner"
ROUNDS = (1, 2)
RESULTS_OPENED_KEY = "annotation_results_opened_at"


class AnnotationError(ValueError):
    """A save or skip that cannot be applied, with a message for the page."""


# ---------- The first opening of the results (drift guard) ----------


def results_opened_at(session: Session) -> datetime | None:
    row = session.get(SettingKV, RESULTS_OPENED_KEY)
    return datetime.fromisoformat(row.value) if row else None


def open_results(db: Database, now: datetime | None = None) -> datetime:
    """Record when the results are opened for the first time; later openings keep that time."""
    with db.write() as session:
        opened = results_opened_at(session)
        if opened is None:
            opened = now or utcnow()
            session.add(
                SettingKV(key=RESULTS_OPENED_KEY, value=opened.isoformat(), updated_at=opened)
            )
    return opened


def after_results_seen(changed_at: datetime, opened: datetime | None) -> bool:
    return opened is not None and changed_at > opened


# ---------- Loading ----------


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


def _game_rows(session: Session, round_: int) -> dict[int, Annotation]:
    rows = session.scalars(
        select(Annotation).where(
            Annotation.annotator == ANNOTATOR,
            Annotation.target_type == "game",
            Annotation.round == round_,
        )
    )
    return {row.appid: row for row in rows}


def _dataset_appids(session: Session) -> list[int]:
    return list(session.scalars(select(Game.appid).where(Game.in_dataset.is_(True))))


def shots_by_game(
    session: Session, appids: Sequence[int], per_game: int
) -> dict[int, list[Screenshot]]:
    """The screenshots shown for annotation: those an export with `per_game` contains."""
    grouped: dict[int, list[Screenshot]] = defaultdict(list)
    for shot in first_valid_shots(session, appids, per_game):
        grouped[shot.appid].append(shot)
    return grouped


# ---------- The queue ----------


@dataclass(frozen=True)
class Queue:
    round: int
    order: list[int]  # app IDs; positions are 1-based indexes into this list
    done: set[int]
    skipped: dict[int, datetime]
    available: set[int]  # round 2: re-label picks that are due (or already re-labeled)
    next_due_at: datetime | None = None  # round 2: when the next waiting pick becomes due
    last_saved: int | None = None  # the game annotated most recently in this round
    dropped: int = 0  # round 2 custom queue: listed games not in the dataset or not annotated

    def position(self, appid: int) -> int | None:
        return self.order.index(appid) + 1 if appid in self.order else None

    def appid_at(self, position: int) -> int | None:
        return self.order[position - 1] if 1 <= position <= len(self.order) else None

    @property
    def pending(self) -> list[int]:
        return [a for a in self.order if a not in self.done and a in self.available]

    def next_pending(self) -> int | None:
        """The first pending game in queue order; skipped games come back last, oldest skip
        first."""
        pending = self.pending
        fresh = [appid for appid in pending if appid not in self.skipped]
        if fresh:
            return fresh[0]
        return min(pending, key=lambda appid: self.skipped[appid]) if pending else None


def _skips(session: Session, round_: int) -> dict[int, datetime]:
    rows = session.scalars(
        select(AnnotationSkip).where(
            AnnotationSkip.annotator == ANNOTATOR, AnnotationSkip.round == round_
        )
    )
    return {row.appid: row.skipped_at for row in rows}


def _last_saved(rows: Mapping[int, Annotation]) -> int | None:
    return max(rows.values(), key=lambda row: row.created_at).appid if rows else None


def read_relabel_queue(path: Path) -> list[int]:
    """App IDs from the `appid` column of a CSV file, in file order, without repeats."""
    with path.open(encoding="utf-8", newline="") as handle:
        appids = [int(row["appid"]) for row in csv.DictReader(handle)]
    return list(dict.fromkeys(appids))


def build_queue(
    session: Session, config: AnnotationConfig, round_: int, now: datetime | None = None
) -> Queue:
    """Round 1: every game in the dataset in a seeded random order, so wherever annotation stops,
    the games done so far are a random sample. Round 2: the re-label picks, or the games listed
    in `relabel_queue`."""
    dataset = _dataset_appids(session)
    first = _game_rows(session, 1)
    if round_ == 1:
        order = sorted(dataset, key=lambda appid: seeded_key(config.queue_seed, appid))
        done = set(first) & set(order)
        return Queue(
            round=1,
            order=order,
            done=done,
            skipped=_skips(session, 1),
            available=set(order),
            last_saved=_last_saved({appid: first[appid] for appid in done}),
        )
    now = now or utcnow()
    second = _game_rows(session, 2)
    opened = results_opened_at(session)
    in_dataset = set(dataset)
    candidates = [
        RelabelCandidate(appid, after_results_seen(row.updated_at, opened))
        for appid, row in sorted(first.items())
        if appid in in_dataset
    ]
    dropped = 0
    if config.relabel_queue is not None:
        listed = read_relabel_queue(config.relabel_queue)
        annotated = {candidate.appid for candidate in candidates}
        picks = [appid for appid in listed if appid in annotated]
        dropped = len(listed) - len(picks)
    else:
        picks = relabel_picks(candidates, set(second), config.relabel_fraction, config.queue_seed)
    wait = timedelta(days=config.relabel_after_days)
    due_at = {appid: first[appid].updated_at + wait for appid in picks}
    waiting = [due_at[a] for a in picks if a not in second and due_at[a] > now]
    return Queue(
        round=2,
        order=picks,
        done=set(second) & set(picks),
        skipped=_skips(session, 2),
        available={a for a in picks if a in second or due_at[a] <= now},
        next_due_at=min(waiting) if waiting else None,
        last_saved=_last_saved({appid: row for appid, row in second.items() if appid in picks}),
        dropped=dropped,
    )


# ---------- The annotate page ----------


@dataclass(frozen=True)
class Workspace:
    queue: Queue
    position: int
    game: Game
    shots: list[Screenshot]
    saved: GameAnnotation | None
    pilot_game: int | None  # this game's number within the pilot, while the pilot runs


def workspace(
    session: Session, settings: Settings, round_: int, position: int, now: datetime | None = None
) -> Workspace | None:
    queue = build_queue(session, settings.annotation, round_, now)
    appid = queue.appid_at(position)
    if appid is None or appid not in queue.available:
        return None
    game = session.get(Game, appid)
    if game is None:
        return None
    saved = load_annotations(session, round_, [appid]).get((round_, appid))
    pilot = settings.annotation.pilot_games
    pilot_game = (
        len(queue.done) + 1 if round_ == 1 and saved is None and len(queue.done) < pilot else None
    )
    return Workspace(
        queue=queue,
        position=position,
        game=game,
        shots=shots_by_game(session, [appid], settings.screenshots.cap_default).get(appid, []),
        saved=saved,
        pilot_game=pilot_game,
    )


# ---------- Saving and skipping ----------


@dataclass(frozen=True)
class Submission:
    round: int
    appid: int
    call: str
    tags: Mapping[int, Mapping[str, object]]  # screenshot ID → aspect → level
    uncertain: bool = False
    recognized: bool = False
    notes: str = ""
    active_ms: int = 0


@dataclass(frozen=True)
class Saved:
    created: bool
    changed: bool
    games_in_round: int


def save(
    db: Database, settings: Settings, submission: Submission, now: datetime | None = None
) -> Saved:
    """Store a game's annotation. A save that changes an existing annotation counts as an edit,
    moves its `updated_at`, and stamps the current codebook version on the changed rows; a save
    that changes nothing leaves it untouched."""
    config = settings.annotation
    round_, appid = submission.round, submission.appid
    if round_ not in ROUNDS:
        raise AnnotationError("round must be 1 or 2")
    if submission.call not in AGE_GROUPS:
        raise AnnotationError("Choose an age group for the game before saving.")
    now = now or utcnow()
    with db.write() as session:
        game = session.get(Game, appid)
        if game is None or not game.in_dataset:
            raise AnnotationError(f"Game {appid} is not in the dataset.")
        if round_ == 2 and appid not in _game_rows(session, 1):
            raise AnnotationError(f"Game {appid} has no round 1 annotation to re-label.")
        shots = shots_by_game(session, [appid], settings.screenshots.cap_default).get(appid, [])
        foreign = sorted(set(submission.tags) - {shot.id for shot in shots})
        if foreign:
            raise AnnotationError(f"Screenshots {foreign} are not shown for this game.")
        try:
            tags = {
                shot.id: clean_tags(submission.tags.get(shot.id, {}), config.aspects)
                for shot in shots
            }
        except TagError as exc:
            raise AnnotationError(str(exc)) from None

        notes = submission.notes.strip() or None
        values = {
            "visual_age_direct": submission.call,
            "uncertain": submission.uncertain,
            "recognized": submission.recognized,
            "notes": notes,
        }
        existing = load_annotations(session, round_, [appid]).get((round_, appid))
        version = config.codebook_version
        stamp = {"created_at": now, "updated_at": now, "codebook_version": version}
        if existing is None:
            session.add(
                Annotation(
                    target_type="game",
                    target_id=appid,
                    appid=appid,
                    round=round_,
                    duration_ms=max(0, submission.active_ms),
                    **values,
                    **stamp,
                )
            )
            created = changed = True
        else:
            created, changed = False, False
            row = existing.row
            if any(getattr(row, name) != value for name, value in values.items()):
                for name, value in values.items():
                    setattr(row, name, value)
                changed = True
        for shot_id, attributes in tags.items():
            image = existing.images.get(shot_id) if existing else None
            if image is None:
                session.add(
                    Annotation(
                        target_type="screenshot",
                        target_id=shot_id,
                        appid=appid,
                        round=round_,
                        attributes=attributes,
                        **stamp,
                    )
                )
                changed = True
            elif image.attributes != attributes:
                image.attributes = attributes
                image.edits += 1
                image.updated_at = now
                image.codebook_version = version
                changed = True
        if existing is not None and changed:
            existing.row.edits += 1
            existing.row.updated_at = now
            existing.row.codebook_version = version
        session.execute(
            delete(AnnotationSkip).where(
                AnnotationSkip.annotator == ANNOTATOR,
                AnnotationSkip.round == round_,
                AnnotationSkip.appid == appid,
            )
        )
        count = session.scalar(
            select(func.count())
            .select_from(Annotation)
            .where(
                Annotation.annotator == ANNOTATOR,
                Annotation.target_type == "game",
                Annotation.round == round_,
            )
        )
    return Saved(created=created, changed=changed, games_in_round=count or 0)


def skip(db: Database, round_: int, appid: int, now: datetime | None = None) -> None:
    """Move a game to the end of its round's queue. Annotated games are left alone."""
    now = now or utcnow()
    with db.write() as session:
        if session.get(Game, appid) is None or round_ not in ROUNDS:
            raise AnnotationError(f"Game {appid} cannot be skipped in round {round_}.")
        if appid in _game_rows(session, round_):
            return
        row = session.get(AnnotationSkip, (ANNOTATOR, round_, appid))
        if row is None:
            session.add(
                AnnotationSkip(annotator=ANNOTATOR, round=round_, appid=appid, skipped_at=now)
            )
        else:
            row.skipped_at = now


# ---------- Review page ----------


def tag_tone(aspect: str, level: str, config: AnnotationConfig) -> str:
    """Which age group the visual-age rule gives this tag on its own, or `neutral`."""
    if level in config.visual_age.dewasa.get(aspect, ()):
        return "dewasa"
    if level in config.visual_age.remaja.get(aspect, ()):
        return "remaja"
    return "neutral"


def image_ages(annotation: GameAnnotation, config: AnnotationConfig) -> list[str | None]:
    return [visual_age(image.attributes, config.visual_age) for image in annotation.images.values()]


@dataclass(frozen=True)
class Progress:
    total: int
    done: int
    skipped: int
    by_group: list[tuple[str, int, int]]  # (age group, annotated, games in the dataset)
    median_s: float | None
    left_s: float | None
    pilot_games: int
    pilot_median_s: float | None
    relabel_target: int
    relabel_done: int
    relabel_due: int
    relabel_next_due_at: datetime | None
    relabel_dropped: int
    opened_at: datetime | None

    @property
    def pilot_done(self) -> bool:
        return self.done >= self.pilot_games


def _median_seconds(rows: Sequence[Annotation]) -> float | None:
    durations = [row.duration_ms / 1000 for row in rows if row.duration_ms]
    return statistics.median(durations) if durations else None


def progress(session: Session, settings: Settings, now: datetime | None = None) -> Progress:
    config = settings.annotation
    first_queue = build_queue(session, config, 1)
    second_queue = build_queue(session, config, 2, now)
    first = _game_rows(session, 1)
    done_rows = [first[appid] for appid in first_queue.done]
    labels = dict(
        session.execute(select(Game.appid, Game.label).where(Game.in_dataset.is_(True))).all()
    )
    totals = Counter(labels.values())
    annotated = Counter(labels[appid] for appid in first_queue.done)
    median_s = _median_seconds(done_rows)
    remaining = len(first_queue.order) - len(first_queue.done)
    pilot_rows = sorted(done_rows, key=lambda row: row.created_at)[: config.pilot_games]
    return Progress(
        total=len(first_queue.order),
        done=len(first_queue.done),
        skipped=len(set(first_queue.skipped) & set(first_queue.pending)),
        by_group=[(group, annotated[group], totals[group]) for group in AGE_GROUPS],
        median_s=median_s,
        left_s=median_s * remaining if median_s is not None else None,
        pilot_games=config.pilot_games,
        pilot_median_s=_median_seconds(pilot_rows),
        relabel_target=len(second_queue.order),
        relabel_done=len(second_queue.done),
        relabel_due=len(second_queue.pending),
        relabel_next_due_at=second_queue.next_due_at,
        relabel_dropped=second_queue.dropped,
        opened_at=results_opened_at(session),
    )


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
    agreement: str = ""  # agree | disagree; used only after the results are opened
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
    position: int | None
    thumbs: list[Thumb]
    shown: list[Shown]
    visual_age: str | None
    after_results_seen: bool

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
    opened = results_opened_at(session)
    annotations = {
        appid: annotation
        for (_, appid), annotation in load_annotations(session, filters.round).items()
    }
    games = {
        game.appid: game
        for game in session.scalars(select(Game).where(Game.appid.in_(list(annotations))))
    }
    queue = build_queue(session, config, filters.round)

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
        if opened and filters.official and game.label != filters.official:
            return False
        if opened and filters.agreement:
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
    shots = shots_by_game(session, [a.appid for a in chunk], settings.screenshots.cap_default)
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
                position=queue.position(annotation.appid),
                thumbs=thumbs,
                shown=shown_aspects(
                    (image.attributes for image in images.values()), config.aspects
                ),
                visual_age=oldest(image_ages(annotation, config)),
                after_results_seen=after_results_seen(annotation.row.updated_at, opened),
            )
        )
    return ReviewPage(rows=rows, total=len(matched), page=page, pages=pages)


# ---------- Results ----------


@dataclass(frozen=True)
class Split:
    games: int
    agree: int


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
    before: Split
    after: Split
    consistency: Consistency | None
    by_group: dict[str, int] = field(default_factory=dict)  # official label → games


def results(session: Session, settings: Settings) -> Results:
    config = settings.annotation
    opened = results_opened_at(session)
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
    pairs, before, after = [], [0, 0], [0, 0]
    for appid, annotation in first.items():
        official, call = labels[appid], annotation.row.visual_age_direct
        confusion[official][call] += 1
        rule_confusion[official][oldest(image_ages(annotation, config)) or ""] += 1
        for shown in shown_aspects(
            (image.attributes for image in annotation.images.values()), config.aspects
        ):
            shown_games[shown.aspect][official] += 1
        pairs.append((official, call))
        split = after if after_results_seen(annotation.row.updated_at, opened) else before
        split[0] += 1
        split[1] += call == official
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
        before=Split(*before),
        after=Split(*after),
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
    for aspect_id, aspect in config.aspects.items():
        image_pairs = [
            (image.attributes.get(aspect_id, ""), later.attributes.get(aspect_id, ""))
            for appid in second
            for shot_id, image in first[appid].images.items()
            if (later := second[appid].images.get(shot_id)) is not None
        ]
        aspects.append(
            AspectConsistency(
                aspect=aspect.label,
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


# ---------- Export ----------

GAME_COLUMNS = [
    "appid",
    "round",
    "codebook_version",
    "direct_call",
    "visual_age",
    "uncertain",
    "recognized",
    "notes",
    "active_seconds",
    "annotated_at",
    "edited_at",
    "edits",
    "after_results_seen",
]


def image_columns(config: AnnotationConfig) -> list[str]:
    return [
        "image_id",
        "appid",
        "round",
        "codebook_version",
        "order_idx",
        *config.aspects,
        "visual_age",
        "annotated_at",
        "edited_at",
        "after_results_seen",
    ]


@dataclass(frozen=True)
class ExportRows:
    games: list[list[Any]]
    images: list[list[Any]]
    rounds: dict[int, int]  # round → games annotated
    versions: dict[int, int]  # codebook version → game rows
    opened_at: datetime | None


def export_rows(session: Session, settings: Settings, appids: Sequence[int]) -> ExportRows:
    """Annotation rows for the exported games, in export order, round 1 before round 2."""
    config = settings.annotation
    opened = results_opened_at(session)
    annotations = load_annotations(session, appids=appids)
    shot_ids = {image_id for annotation in annotations.values() for image_id in annotation.images}
    order_idx = dict(
        session.execute(
            select(Screenshot.id, Screenshot.order_idx).where(Screenshot.id.in_(shot_ids))
        ).all()
    )
    position = {appid: index for index, appid in enumerate(appids)}

    def stamps(row: Annotation) -> list[Any]:
        return [
            row.created_at.isoformat(),
            row.updated_at.isoformat() if row.edits else "",
        ]

    games, images = [], []
    for (round_, appid), annotation in sorted(
        annotations.items(), key=lambda item: (position[item[0][1]], item[0][0])
    ):
        row = annotation.row
        ages = []
        for shot_id, image in sorted(
            annotation.images.items(), key=lambda item: order_idx.get(item[0], 0)
        ):
            age = visual_age(image.attributes, config.visual_age)
            ages.append(age)
            images.append(
                [
                    shot_id,
                    appid,
                    round_,
                    image.codebook_version,
                    order_idx.get(shot_id, ""),
                    *(image.attributes.get(aspect, "") for aspect in config.aspects),
                    age or "",
                    *stamps(image),
                    int(after_results_seen(image.updated_at, opened)),
                ]
            )
        games.append(
            [
                appid,
                round_,
                row.codebook_version,
                row.visual_age_direct,
                oldest(ages) or "",
                int(row.uncertain),
                int(row.recognized),
                row.notes or "",
                round(row.duration_ms / 1000, 1) if row.duration_ms is not None else "",
                *stamps(row),
                row.edits,
                int(after_results_seen(row.updated_at, opened)),
            ]
        )
    return ExportRows(
        games=games,
        images=images,
        rounds=dict(Counter(round_ for round_, _ in annotations)),
        versions=dict(
            sorted(Counter(a.row.codebook_version for a in annotations.values()).items())
        ),
        opened_at=opened,
    )
