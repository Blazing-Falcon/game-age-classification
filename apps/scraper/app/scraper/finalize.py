"""Finalize: recompute derived columns across the whole database.

Duplicate editions can span jobs, so every finalize looks at all games: labels from the stored
ratings under the current mapping, screenshot QA against the current thresholds, within-game
duplicates, edition groups, CV groups, exclusion reasons, and `in_dataset`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.groups import cv_groups, edition_groups, normalize_developer
from app.core.images import edition_candidate_pairs, mark_within_game_duplicates
from app.core.labels import (
    GameState,
    eligible_for_download,
    exclusion_reason,
    map_label,
    pre_image_exclusion,
)
from app.core.parsing import parse_boards
from app.db import Database
from app.models import Game, Screenshot


def game_state(game: Game) -> GameState:
    return GameState(
        fetch_status=game.fetch_status,
        is_alias=is_alias(game),
        type=game.type,
        label_status=game.label_status,
        is_explicit=game.is_explicit,
    )


def is_alias(game: Game) -> bool:
    return game.canonical_appid is not None and game.canonical_appid != game.appid


def base_qa_status(shot: Screenshot, blank_below: float) -> str:
    """QA status before within-game duplicate marking, under the current threshold."""
    if shot.qa_status == "broken" or shot.phash is None:
        return "broken"
    if shot.gray_std is not None and shot.gray_std < blank_below:
        return "blank"
    return "ok"


def recheck_screenshots(shots: list[Screenshot], settings: Settings) -> int:
    """Re-mark one game's downloaded screenshots in place; return how many are `ok`."""
    qa = settings.image_qa
    statuses = mark_within_game_duplicates(
        [(s.order_idx, s.phash, base_qa_status(s, qa.blank_gray_std_below)) for s in shots],
        qa.phash_within_game_max_distance,
    )
    for shot in shots:
        shot.qa_status = statuses[shot.order_idx]
    return sum(1 for shot in shots if shot.qa_status == "ok")


def recheck_game(session: Session, appid: int, settings: Settings) -> None:
    shots = list(
        session.scalars(
            select(Screenshot).where(
                Screenshot.appid == appid, Screenshot.download_status == "downloaded"
            )
        )
    )
    n_ok = recheck_screenshots(shots, settings)
    game = session.get(Game, appid)
    if game is not None:
        game.n_screenshots_valid = n_ok


def relabel(game: Game, settings: Settings) -> bool:
    """Map a fetched game's stored ratings with the current config; return whether it changed.
    Aliases keep no label."""
    if game.fetch_status != "ok" or is_alias(game):
        return False
    boards = parse_boards(game.ratings_raw or {})
    result = map_label(boards.get("pegi"), boards.get("esrb"), settings.labels)
    changed = False
    for name in ("label", "label_source", "label_conflict", "label_status", "esrb_pending"):
        value = getattr(result, name)
        if getattr(game, name) != value:
            setattr(game, name, value)
            changed = True
    return changed


def finalize_database(db: Database, settings: Settings) -> dict[str, Any]:
    min_valid = settings.screenshots.min_valid_for_dataset
    stopwords = settings.groups.developer_stopwords
    with db.write() as session:
        games = list(session.scalars(select(Game)))
        by_game: dict[int, list[Screenshot]] = defaultdict(list)
        for shot in session.scalars(
            select(Screenshot).where(Screenshot.download_status == "downloaded")
        ):
            by_game[shot.appid].append(shot)
        n_ok = {appid: recheck_screenshots(shots, settings) for appid, shots in by_game.items()}
        relabeled = sum(relabel(game, settings) for game in games)

        states = {game.appid: game_state(game) for game in games}
        for game in games:
            fetched = game.fetch_status == "ok" and not is_alias(game)
            game.dev_group = (
                normalize_developer(game.developers, game.appid, stopwords) if fetched else None
            )
            game.eligible_for_download = eligible_for_download(states[game.appid])
            game.n_screenshots_valid = n_ok.get(game.appid, 0)

        candidates = {
            game.appid
            for game in games
            if pre_image_exclusion(states[game.appid]) is None
            and game.n_screenshots_valid >= min_valid
        }
        hashes = [
            (appid, shot.phash)
            for appid in candidates
            for shot in by_game.get(appid, [])
            if shot.qa_status == "ok"
        ]
        pairs = edition_candidate_pairs(hashes, settings.image_qa.phash_edition_max_distance)
        editions = edition_groups(pairs, n_ok)
        cv = cv_groups({g.appid: g.dev_group for g in games if g.dev_group}, editions)

        reasons: Counter[str] = Counter()
        labels: Counter[str] = Counter()
        for game in games:
            assignment = editions.get(game.appid)
            game.edition_group = assignment.edition_group if assignment else None
            game.duplicate_of = assignment.duplicate_of if assignment else None
            game.cv_group = cv.get(game.appid)
            game.exclusion_reason = exclusion_reason(
                states[game.appid], game.n_screenshots_valid, game.duplicate_of, min_valid
            )
            game.in_dataset = game.exclusion_reason is None
            if game.in_dataset:
                labels[game.label or ""] += 1
            else:
                reasons[game.exclusion_reason or ""] += 1

        in_dataset = [g for g in games if g.in_dataset]
        return {
            "games_total": len(games),
            "in_dataset": len(in_dataset),
            "labels_changed": relabeled,
            "labels": dict(labels),
            "exclusions": dict(reasons),
            "edition_pairs": len(pairs),
            "edition_groups": len({a.edition_group for a in editions.values()}),
            "duplicate_editions_removed": sum(1 for a in editions.values() if a.duplicate_of),
            "cv_groups": len({g.cv_group for g in in_dataset}),
            "valid_screenshots_in_dataset": sum(g.n_screenshots_valid for g in in_dataset),
        }
