"""Shared fixtures: temporary config and a migrated SQLite database per test."""

from __future__ import annotations

import copy
import gzip
import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
import yaml
from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import PROJECT_ROOT, Settings, load_settings
from app.db import Database, utcnow
from app.models import Annotation, Game, Job, JobItem, Screenshot
from app.services.dataset import EXPORT_FILES

REFERENCE_DIR = PROJECT_ROOT / "reference"
FIXTURES_DIR = REFERENCE_DIR / "fixtures"
APPDETAILS_DIR = FIXTURES_DIR / "appdetails"
POC_DATA_DIR = REFERENCE_DIR / "poc" / "data"

requires_reference = pytest.mark.skipif(
    not REFERENCE_DIR.is_dir(),
    reason="reference/ (fixtures and PoC data) is not in this checkout; it is kept out of git",
)


def example_config() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "config.example.yaml").read_text(encoding="utf-8"))


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def write_config(directory: Path, overrides: dict[str, Any] | None = None) -> Path:
    data = _merge(example_config(), overrides or {})
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def alembic_config(db_path: Path) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    cfg.attributes["db_path"] = str(db_path)
    cfg.attributes["skip_logging_config"] = True
    return cfg


@pytest.fixture(scope="session")
def migrated_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("template") / "app.sqlite"
    command.upgrade(alembic_config(path), "head")
    path.chmod(0o444)
    return path


@pytest.fixture
def make_settings(tmp_path: Path, migrated_template: Path):
    """Build settings under tmp_path (with config overrides) and a migrated database."""

    def _make(overrides: dict[str, Any] | None = None) -> Settings:
        settings = load_settings(write_config(tmp_path, overrides))
        if not settings.paths.db_path.exists():
            settings.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(migrated_template, settings.paths.db_path)
        export_fixture(settings)
        return settings

    return _make


@pytest.fixture
def settings(make_settings) -> Settings:
    return make_settings()


@pytest.fixture
def db(settings: Settings):
    database = Database(settings.paths.db_path)
    yield database
    database.dispose()


def export_fixture(settings: Settings) -> None:
    name = settings.dataset.export_name
    exports = settings.paths.exports_dir
    folder = exports / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "created_at": "2026-10-29T15:01:41+00:00",
        "counts": {
            "games": 2966,
            "images": 17114,
            "labels": {"anak": 789, "remaja": 1541, "dewasa": 636},
            "images_by_label": {"anak": 3931, "remaja": 7687, "dewasa": 5496},
            "label_source": {"PEGI": 2450, "ESRB": 516},
            "label_conflicts": 334,
            "games_all": 9959,
        },
        "funnel": [
            {"step": "scraped app IDs", "remaining": 9959, "removed": 0, "reasons": {}},
            {
                "step": "age group",
                "remaining": 2983,
                "removed": 88,
                "reasons": {"unmapped_rating": 88},
            },
            {
                "step": "in dataset",
                "remaining": 2966,
                "removed": 15,
                "reasons": {"too_few_screenshots": 2, "duplicate_edition": 13},
            },
        ],
    }
    for filename in EXPORT_FILES:
        content = json.dumps(manifest) if filename == "manifest.json" else f"fixture {filename}\n"
        (folder / filename).write_text(content, encoding="utf-8")
    archive = exports / f"{name}.zip"
    with ZipFile(archive, "w") as zip_file:
        for filename in EXPORT_FILES:
            zip_file.write(folder / filename, filename)
    archive.with_suffix(".zip.sha256").write_text(f"{'a' * 64}  {archive.name}\n")


@contextmanager
def fixture_session(settings: Settings) -> Iterator[Session]:
    path = settings.paths.db_path
    path.chmod(0o644)
    engine = create_engine(f"sqlite:///{path}")
    try:
        with Session(engine) as session, session.begin():
            yield session
    finally:
        engine.dispose()
        path.chmod(0o444)


@pytest.fixture
def seeded_settings(settings: Settings) -> Settings:
    seed_database(settings)
    return settings


def seed_database(settings: Settings) -> int:
    """Build the browsing fixture before opening the database in the app."""
    now = utcnow()
    rows = [
        (10, "Kart Party", "3", "e", "anak", None, [], 5),
        (20, "Space Squad", "12", "t", "remaja", None, [], 5),
        (30, "Night Ops", "18", "m", "dewasa", None, [1, 2, 5], 5),
        (40, "Blade Saga", "16", "m", "remaja", None, [], 5),
        (50, "Sandbox World", None, None, None, "no_rating", [], 0),
        (60, "Night Ops DLC", "18", None, "dewasa", "not_game", [], 0),
        (70, "War Edition", "18", None, "dewasa", None, [], 5),
        (80, "War Edition Deluxe", "18", None, "dewasa", "duplicate_edition", [], 5),
        (90, "Explicit Thing", None, None, None, "no_rating", [1, 3, 4], 0),
    ]
    with fixture_session(settings) as session:
        job = Job(kind="scrape", params={}, status="done", created_at=now)
        session.add(job)
        session.flush()
        for rank, (appid, name, pegi, esrb, label, reason, flags, valid) in enumerate(rows, 1):
            boards = {
                board: {"rating": rating}
                for board, rating in (("pegi", pegi), ("esrb", esrb))
                if rating
            }
            session.add(
                Game(
                    appid=appid,
                    name=name,
                    type="dlc" if appid == 60 else "game",
                    first_seen_at=now,
                    last_fetched_at=now,
                    fetch_status="ok",
                    steamspy_rank=rank,
                    steamspy_owners="100,000 .. 200,000",
                    last_job_id=job.id,
                    genres=["Action"],
                    content_ids=flags,
                    is_blurred=bool(flags),
                    pegi_rating=pegi,
                    esrb_rating=esrb,
                    ratings_raw=boards,
                    label=label,
                    label_source="PEGI" if pegi else None,
                    label_conflict=appid == 40,
                    label_status="labeled" if label else "no_rating",
                    exclusion_reason=reason,
                    in_dataset=reason is None,
                    n_screenshots_available=5,
                    n_screenshots_valid=valid,
                    edition_group=70 if appid in (70, 80) else None,
                    duplicate_of=70 if appid == 80 else None,
                )
            )
            session.add(JobItem(job_id=job.id, appid=appid, position=rank))
            for idx in range(5):
                local_path = f"{appid}/{appid}_{idx}.jpg" if valid else None
                session.add(
                    Screenshot(
                        id=appid + idx,
                        appid=appid,
                        order_idx=idx,
                        url_thumb=f"https://cdn.test/{appid}/{idx}.jpg",
                        download_status="downloaded" if valid else "not_requested",
                        qa_status="ok" if valid else None,
                        local_path=local_path,
                    )
                )
                if local_path:
                    image = settings.paths.images_dir / local_path
                    image.parent.mkdir(parents=True, exist_ok=True)
                    image.write_bytes(b"fixture image")
        broken_path = "10/broken.jpg"
        (settings.paths.images_dir / broken_path).write_bytes(b"broken image")
        (settings.paths.images_dir / "unlisted.jpg").write_bytes(b"unlisted image")
        session.add(
            Screenshot(
                id=15,
                appid=10,
                order_idx=5,
                url_thumb="https://cdn.test/broken.jpg",
                download_status="downloaded",
                qa_status="broken",
                local_path=broken_path,
            )
        )
        for appid, round_, call in ((10, 1, "anak"), (40, 1, "dewasa"), (40, 2, "remaja")):
            session.add(
                Annotation(
                    appid=appid,
                    target_id=appid,
                    target_type="game",
                    round=round_,
                    visual_age_direct=call,
                    created_at=now,
                    updated_at=now,
                    duration_ms=92000,
                    recognized=appid == 40,
                    notes="Fixture note",
                )
            )
            session.add(
                Annotation(
                    appid=appid,
                    target_id=appid,
                    target_type="screenshot",
                    round=round_,
                    attributes={"violence": "mild"},
                    created_at=now,
                    updated_at=now,
                )
            )
        job_id = job.id
    raw_dir = settings.paths.raw_dir / "appdetails"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_dir / "40.json.gz", "wt") as raw:
        json.dump({"40": {"success": True, "data": {"steam_appid": 40}}}, raw)
    return job_id
