"""Shared fixtures: temporary config and a migrated SQLite database per test."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from alembic import command
from alembic.config import Config as AlembicConfig

from app.config import PROJECT_ROOT, Settings, load_settings
from app.db import Database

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
    return path


@pytest.fixture
def make_settings(tmp_path: Path, migrated_template: Path):
    """Build settings under tmp_path (with config overrides) and a migrated database."""

    def _make(overrides: dict[str, Any] | None = None) -> Settings:
        settings = load_settings(write_config(tmp_path, overrides))
        if not settings.paths.db_path.exists():
            settings.paths.db_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(migrated_template, settings.paths.db_path)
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
