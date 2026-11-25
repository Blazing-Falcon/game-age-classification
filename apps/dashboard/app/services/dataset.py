"""The frozen export shown on the Dashboard and Dataset pages."""

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.config import AgeGroup, ConfigError, Settings

EXPORT_FILES = (
    "games.csv",
    "games_all.csv",
    "images.csv",
    "funnel.csv",
    "annotations_games.csv",
    "annotations_images.csv",
    "README.md",
    "manifest.json",
)


class Counts(BaseModel):
    games: int
    images: int
    labels: dict[AgeGroup, int]
    images_by_label: dict[AgeGroup, int]
    label_source: dict[str, int]
    label_conflicts: int
    games_all: int


class FunnelStep(BaseModel):
    step: str
    remaining: int
    removed: int
    reasons: dict[str, int]


class Manifest(BaseModel):
    name: str
    created_at: datetime
    counts: Counts
    funnel: list[FunnelStep]


def load_manifest(settings: Settings) -> Manifest:
    folder = settings.paths.exports_dir / settings.dataset.export_name
    path = folder / "manifest.json"
    if not folder.is_dir():
        raise ConfigError(f"Dataset export folder not found: {folder}")
    if not path.is_file():
        raise ConfigError(f"Dataset manifest not found: {path}")
    try:
        manifest = Manifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise ConfigError(f"Cannot load dataset manifest {path}: {exc}") from None
    if manifest.name != folder.name:
        raise ConfigError(f"Dataset manifest name {manifest.name!r} does not match {folder.name!r}")
    return manifest


def download_paths(settings: Settings) -> dict[str, Path]:
    exports = settings.paths.exports_dir
    folder = exports / settings.dataset.export_name
    archive = exports / f"{folder.name}.zip"
    return {archive.name: archive, **{name: folder / name for name in EXPORT_FILES}}
