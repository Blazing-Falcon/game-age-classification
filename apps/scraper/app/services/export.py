"""Dataset export: CSV files, an image folder, a README datasheet, and a manifest (SPEC 12)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config import PROJECT_ROOT, Settings
from app.core.labels import AGE_GROUPS
from app.db import Database, utcnow
from app.models import Game, Job, Screenshot
from app.scraper.finalize import finalize_database
from app.services import stats

GAMES_COLUMNS = [
    "appid",
    "name",
    "developer",
    "publisher",
    "release_date",
    "genres",
    "steamspy_rank",
    "pegi_rating",
    "esrb_rating",
    "label",
    "label_source",
    "label_conflict",
    "content_ids",
    "dev_group",
    "cv_group",
    "n_images",
    "last_fetched_at",
]
IMAGES_COLUMNS = [
    "image_id",
    "appid",
    "order_idx",
    "file",
    "url_thumb",
    "url_full",
    "width",
    "height",
    "phash",
]
GAMES_ALL_COLUMNS = [
    "appid",
    "name",
    "type",
    "fetch_status",
    "label_status",
    "label",
    "label_source",
    "label_conflict",
    "is_explicit",
    "eligible_for_download",
    "in_dataset",
    "exclusion_reason",
    "n_screenshots_available",
    "n_screenshots_valid",
]
FUNNEL_COLUMNS = ["step", "remaining", "removed", "reason"]

COLUMN_DICTIONARY: dict[str, dict[str, str]] = {
    "games.csv": {
        "appid": "Steam app ID (stable identifier)",
        "name": "Store name at the last fetch",
        "developer": "First listed developer",
        "publisher": "First listed publisher",
        "release_date": "Release date as YYYY-MM-DD; empty when Steam gives no full date",
        "genres": "Steam genres, joined with |",
        "steamspy_rank": "Position by estimated owners on SteamSpy (1 = most owners)",
        "pegi_rating": "PEGI rating as sent by Steam (3, 7, 12, 16, 18)",
        "esrb_rating": "ESRB rating as sent by Steam (ec, e, e10, t, m, ao)",
        "label": "Age group: anak, remaja, or dewasa",
        "label_source": "PEGI, or ESRB when PEGI has no usable rating",
        "label_conflict": "1 when PEGI and ESRB map to different groups (PEGI is used)",
        "content_ids": "Steam content descriptor IDs, joined with |",
        "dev_group": "Normalized first developer",
        "cv_group": "Cross-validation group: developer groups merged across duplicate editions",
        "n_images": "Rows for this game in images.csv",
        "last_fetched_at": "Last appdetails fetch, ISO 8601 UTC",
    },
    "images.csv": {
        "image_id": "Screenshot row ID in the app database (stable across exports)",
        "appid": "Game app ID (joins games.csv)",
        "order_idx": "0-based position in the store gallery",
        "file": "Path of the 600x338 JPEG inside this export",
        "url_thumb": "Steam URL of the thumbnail",
        "url_full": "Steam URL of the full-resolution screenshot",
        "width": "Pixels",
        "height": "Pixels",
        "phash": "64-bit perceptual hash (imagehash.phash) as 16 hex characters",
    },
    "games_all.csv": {
        "appid": "Every app ID ever scraped",
        "type": "Steam type (game, dlc, demo, ...)",
        "fetch_status": "pending, ok, unavailable, or failed",
        "label_status": "labeled, invalid_rating, or no_rating",
        "is_explicit": "1 when content IDs include an explicit category (never downloaded)",
        "eligible_for_download": "1 when the game passes the rules before image checks",
        "in_dataset": "1 when the game is in games.csv",
        "exclusion_reason": "First failing rule; empty for games in the dataset",
        "n_screenshots_available": "Screenshots in the store gallery",
        "n_screenshots_valid": "Downloaded screenshots that passed image QA",
    },
    "funnel.csv": {
        "step": "Cleaning step",
        "remaining": "Games left after the step",
        "removed": "Games removed at the step",
        "reason": "Exclusion reasons as reason:count, joined with |",
    },
}


class ExportError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExportInfo:
    name: str
    path: Path
    created_at: str
    games: int
    images: int
    per_game: int
    include_images: bool
    size_bytes: int
    zip_path: Path | None


def git_commit() -> str:
    commit = os.environ.get("APP_GIT_COMMIT", "").strip()
    if commit and commit != "unknown":
        return commit
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def create_export(
    db: Database,
    settings: Settings,
    per_game: int | None = None,
    include_images: bool = True,
    make_zip: bool = False,
    now: datetime | None = None,
) -> ExportInfo:
    per_game = per_game or settings.screenshots.cap_default
    if not 1 <= per_game <= settings.screenshots.cap_max:
        raise ExportError(f"screenshots per game must be 1 to {settings.screenshots.cap_max}")
    now = now or utcnow()
    name = f"dataset_{now:%Y%m%d_%H%M%S}"
    out = settings.paths.exports_dir / name
    if out.exists():
        raise ExportError(f"{out} already exists; wait a second and try again")

    finalize_database(db, settings)  # the export reflects the current rules and config
    with db.read() as session:
        games = list(
            session.scalars(
                select(Game)
                .where(Game.in_dataset.is_(True))
                .order_by(Game.steamspy_rank.is_(None), Game.steamspy_rank, Game.appid)
            )
        )
        shots = _first_valid_shots(session, [game.appid for game in games], per_game)
        all_games = list(session.scalars(select(Game).order_by(Game.appid)))
        funnel = stats.funnel(session)
        running = session.scalar(
            select(Job.id).where(Job.status.in_(("running", "cancelling"))).limit(1)
        )

    out.mkdir(parents=True)
    n_images = Counter(shot.appid for shot in shots)
    _write_csv(out / "games.csv", GAMES_COLUMNS, (_game_row(g, n_images[g.appid]) for g in games))
    _write_csv(out / "images.csv", IMAGES_COLUMNS, (_image_row(s) for s in shots))
    _write_csv(out / "games_all.csv", GAMES_ALL_COLUMNS, (_all_row(g) for g in all_games))
    _write_csv(
        out / "funnel.csv",
        FUNNEL_COLUMNS,
        (
            [
                step.step,
                step.remaining,
                step.removed,
                "|".join(f"{reason}:{count}" for reason, count in step.reasons.items() if count),
            ]
            for step in funnel
        ),
    )
    linked = copied = 0
    if include_images:
        linked, copied = _place_images(shots, settings.paths.images_dir, out / "images")

    labels = Counter(game.label for game in games)
    manifest = {
        "name": name,
        "created_at": now.isoformat(),
        "git_commit": git_commit(),
        "job_running_during_export": running,
        "counts": {
            "games": len(games),
            "images": len(shots),
            "labels": {group: labels.get(group, 0) for group in AGE_GROUPS},
            "label_source": dict(Counter(game.label_source for game in games)),
            "label_conflicts": sum(game.label_conflict for game in games),
            "cv_groups": len({game.cv_group for game in games}),
            "games_all": len(all_games),
            "images_hard_linked": linked,
            "images_copied": copied,
        },
        "funnel": [
            {"step": s.step, "remaining": s.remaining, "removed": s.removed, "reasons": s.reasons}
            for s in funnel
        ],
        "settings": {
            "screenshots_per_game": per_game,
            "include_images": include_images,
            "min_valid_for_dataset": settings.screenshots.min_valid_for_dataset,
            "labels": settings.labels.model_dump(),
            "image_qa": settings.image_qa.model_dump(),
            "content_flags": settings.content_flags.model_dump(),
            "store_country": settings.steam.store_country,
            "store_language": settings.steam.store_language,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "README.md").write_text(_readme(manifest, settings), encoding="utf-8")

    if make_zip:
        shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    return _info(out)


def list_exports(exports_dir: Path) -> list[ExportInfo]:
    if not exports_dir.is_dir():
        return []
    found = [
        _info(path)
        for path in exports_dir.iterdir()
        if path.is_dir() and path.name.startswith("dataset_") and (path / "manifest.json").exists()
    ]
    return sorted(found, key=lambda info: info.name, reverse=True)


def _info(path: Path) -> ExportInfo:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    zip_path = path.with_suffix(".zip")
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return ExportInfo(
        name=path.name,
        path=path,
        created_at=manifest["created_at"],
        games=manifest["counts"]["games"],
        images=manifest["counts"]["images"],
        per_game=manifest["settings"]["screenshots_per_game"],
        include_images=manifest["settings"]["include_images"],
        size_bytes=size,
        zip_path=zip_path if zip_path.exists() else None,
    )


def _first_valid_shots(session: Any, appids: Sequence[int], per_game: int) -> list[Screenshot]:
    """For each game, its first `per_game` downloaded `ok` screenshots in store order."""
    rows = session.scalars(
        select(Screenshot)
        .where(Screenshot.qa_status == "ok", Screenshot.download_status == "downloaded")
        .order_by(Screenshot.appid, Screenshot.order_idx)
    )
    wanted = set(appids)
    taken: Counter[int] = Counter()
    chosen = []
    for shot in rows:
        if shot.appid in wanted and taken[shot.appid] < per_game:
            taken[shot.appid] += 1
            chosen.append(shot)
    order = {appid: index for index, appid in enumerate(appids)}
    return sorted(chosen, key=lambda shot: (order[shot.appid], shot.order_idx))


def _place_images(shots: Iterable[Screenshot], images_dir: Path, target: Path) -> tuple[int, int]:
    """Hard links when the export is on the same file system as the images, else copies."""
    linked = copied = 0
    for shot in shots:
        source = images_dir / (shot.local_path or "")
        destination = target / f"{shot.appid}" / f"{shot.appid}_{shot.order_idx}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
            linked += 1
        except OSError:
            shutil.copy2(source, destination)
            copied += 1
    return linked, copied


def _write_csv(path: Path, columns: list[str], rows: Iterable[Sequence[Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _flag(value: bool | None) -> int:
    return 1 if value else 0


def _join(values: Iterable[Any] | None) -> str:
    return "|".join(str(value) for value in values or [])


def _game_row(game: Game, n_images: int) -> list[Any]:
    return [
        game.appid,
        game.name,
        (game.developers or [""])[0],
        (game.publishers or [""])[0],
        game.release_date.isoformat() if game.release_date else "",
        _join(game.genres),
        game.steamspy_rank if game.steamspy_rank is not None else "",
        game.pegi_rating or "",
        game.esrb_rating or "",
        game.label,
        game.label_source,
        _flag(game.label_conflict),
        _join(game.content_ids),
        game.dev_group,
        game.cv_group,
        n_images,
        game.last_fetched_at.isoformat() if game.last_fetched_at else "",
    ]


def _image_row(shot: Screenshot) -> list[Any]:
    return [
        shot.id,
        shot.appid,
        shot.order_idx,
        f"images/{shot.appid}/{shot.appid}_{shot.order_idx}.jpg",
        shot.url_thumb,
        shot.url_full or "",
        shot.width,
        shot.height,
        shot.phash,
    ]


def _all_row(game: Game) -> list[Any]:
    return [
        game.appid,
        game.name or "",
        game.type or "",
        game.fetch_status,
        game.label_status or "",
        game.label or "",
        game.label_source or "",
        _flag(game.label_conflict),
        _flag(game.is_explicit),
        _flag(game.eligible_for_download),
        _flag(game.in_dataset),
        game.exclusion_reason or "",
        game.n_screenshots_available,
        game.n_screenshots_valid,
    ]


def _readme(manifest: dict[str, Any], settings: Settings) -> str:
    counts = manifest["counts"]
    per_game = manifest["settings"]["screenshots_per_game"]
    qa = settings.image_qa
    lines = [
        f"# {manifest['name']}",
        "",
        "Steam games with PEGI/ESRB age ratings mapped to three age groups (anak, remaja, dewasa)",
        "and their store screenshots, collected with steam-age-dataset.",
        "",
        "## Provenance",
        "",
        f"- Exported: {manifest['created_at']} (UTC)",
        f"- App version (git commit): {manifest['git_commit']}",
        f"- Store region and language: cc={settings.steam.store_country}, "
        f"l={settings.steam.store_language}",
        "- Sources: SteamSpy `request=all` pages (candidate order) and the Steam Store "
        "`appdetails` API (details, ratings, screenshots).",
    ]
    if manifest["job_running_during_export"]:
        lines.append(
            f"- Note: job #{manifest['job_running_during_export']} was still running during the "
            "export, so this snapshot may be partial."
        )
    lines += [
        "",
        "## Counts",
        "",
        "| Item | Count |",
        "|---|---|",
        f"| Games (games.csv) | {counts['games']:,} |",
        f"| Images (images.csv, up to {per_game} per game) | {counts['images']:,} |",
    ]
    lines += [f"| Label {group} | {counts['labels'][group]:,} |" for group in AGE_GROUPS]
    lines += [
        f"| Label source {source} | {count:,} |"
        for source, count in sorted(counts["label_source"].items())
    ]
    lines += [
        f"| PEGI/ESRB conflicts | {counts['label_conflicts']:,} |",
        f"| Cross-validation groups | {counts['cv_groups']:,} |",
        f"| App IDs scraped (games_all.csv) | {counts['games_all']:,} |",
        "",
        "## Funnel",
        "",
        "| Step | Remaining | Removed | Reasons |",
        "|---|---|---|---|",
    ]
    for step in manifest["funnel"]:
        reasons = ", ".join(f"{k} {v:,}" for k, v in step["reasons"].items() if v)
        lines.append(
            f"| {step['step']} | {step['remaining']:,} | {step['removed'] or ''} | {reasons} |"
        )
    pegi = ", ".join(f"{k} → {v}" for k, v in settings.labels.pegi.items())
    esrb = ", ".join(f"{k} → {v}" for k, v in settings.labels.esrb.items())
    lines += [
        "",
        "## Rules",
        "",
        f"- Labels: PEGI first ({pegi}); ESRB fallback ({esrb}). ESRB `rp` (rating pending) and",
        "  boards without a valid rating are not labels. When both exist and differ, the label",
        "  follows PEGI and `label_conflict` is 1.",
        "- A game is excluded by the first failing rule, in order: unavailable, fetch_failed,",
        "  not_fetched, alias, not_game, no_rating, invalid_rating, explicit_content (Steam",
        f"  content IDs {settings.content_flags.explicit_ids}), too_few_screenshots (fewer than",
        f"  {settings.screenshots.min_valid_for_dataset} valid screenshots), duplicate_edition.",
        f"- Image QA: grayscale standard deviation below {qa.blank_gray_std_below} is blank;",
        "  undecodable files are broken; within a game, a screenshot within pHash distance",
        f"  {qa.phash_within_game_max_distance} of an earlier one is a duplicate.",
        "- Duplicate editions: games sharing a screenshot within pHash distance",
        f"  {qa.phash_edition_max_distance} form one group; the one with the most valid",
        "  screenshots (then the lowest app ID) stays, the others are excluded.",
        "- `cv_group`: normalized first developer, merged across duplicate editions. Use it as",
        "  the group in grouped cross-validation (for example StratifiedGroupKFold).",
        f"- images.csv lists, per game, the first {per_game} downloaded screenshots that passed",
        "  QA, in store order. Membership in games.csv does not depend on this number.",
        "",
        "## Files and Columns",
        "",
        "UTF-8 CSV, comma separator, header row, lists joined with `|`, booleans as 0/1,",
        "timestamps in ISO 8601 UTC. `images/{appid}/{appid}_{order_idx}.jpg` holds the files",
        "listed in images.csv.",
    ]
    for file_name, columns in COLUMN_DICTIONARY.items():
        lines += ["", f"### {file_name}", "", "| Column | Meaning |", "|---|---|"]
        lines += [f"| `{column}` | {meaning} |" for column, meaning in columns.items()]
    lines += [
        "",
        "## Copyright",
        "",
        "Screenshots are the copyrighted material of each game's developer or publisher. They are",
        "included for non-commercial academic research only. Do not redistribute or publish them.",
        "",
    ]
    return "\n".join(lines)
