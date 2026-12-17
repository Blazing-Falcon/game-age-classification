"""Settings loaded from config.yaml and validated on startup."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

AgeGroup = Literal["anak", "remaja", "dewasa"]
Language = Literal["id", "en"]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class ConfigError(RuntimeError):
    """config.yaml is missing, unreadable, or has invalid values."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    db_path: Path
    images_dir: Path
    raw_dir: Path
    exports_dir: Path


class DBConfig(_Section):
    expected_revision: str = Field(min_length=1)


class DatasetConfig(_Section):
    export_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class LimeConfig(_Section):
    n_segments: int = Field(default=50, ge=2)
    num_samples: int = Field(default=300, ge=10)
    batch_size: int = Field(default=10, ge=1)
    random_state: int = Field(default=0, ge=0)
    top_k: int = Field(default=8, ge=1)


class PredictConfig(_Section):
    # The first bundle found is the default model. The folder name is the model's key.
    bundles: tuple[Path, ...] = Field(
        default=(Path("data/bundles/pe_core_b16"), Path("data/bundles/resnet50_ft")), min_length=1
    )
    lime: LimeConfig = Field(default_factory=LimeConfig)
    threads: int = Field(default=6, ge=1)
    max_files: int = Field(default=10, ge=1)
    max_file_mb: int = Field(default=10, ge=1)
    lock_wait_s: float = Field(default=20.0, ge=0, allow_inf_nan=False)
    idle_unload_s: int = Field(default=600, ge=1, strict=True)
    max_image_pixels: int = Field(default=16_777_216, ge=1)

    @field_validator("bundles")
    @classmethod
    def _unique_keys(cls, bundles: tuple[Path, ...]) -> tuple[Path, ...]:
        if len({path.name for path in bundles}) != len(bundles):
            raise ValueError("bundle folder names must be unique")
        return bundles

    @property
    def max_file_bytes(self) -> int:
        return self.max_file_mb * 1024 * 1024


class LabelsConfig(_Section):
    # A rating mapped to null is a known rating without an age group: the game gets no label.
    pegi: dict[str, AgeGroup | None]
    esrb: dict[str, AgeGroup | None]

    @field_validator("pegi", "esrb")
    @classmethod
    def _normalize_keys(cls, mapping: dict[str, AgeGroup | None]) -> dict[str, AgeGroup | None]:
        return {str(key).strip().lower(): group for key, group in mapping.items()}


class ContentFlagsConfig(_Section):
    names: dict[int, str]


class UIConfig(_Section):
    timezone: str
    page_size: int = Field(ge=1)
    default_language: Language
    game_screenshots_shown: int = Field(ge=1)
    gallery_seed: int = Field(ge=1, le=999_999)

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, name: str) -> str:
        try:
            ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError(f"unknown time zone {name!r}") from None
        return name

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class Aspect(_Section):
    levels: tuple[Identifier, ...] = Field(min_length=2)

    @property
    def default(self) -> str:
        return self.levels[0]


Conditions = dict[str, list[str]]  # aspect → levels; any one matching aspect is enough


class VisualAgeRule(_Section):
    """Aspect → levels that make an image dewasa or remaja, or leave it without a visual age."""

    dewasa: Conditions
    # Each group makes an image dewasa only when every aspect in it matches.
    dewasa_all_of: list[Conditions] = Field(default_factory=list)
    remaja: Conditions
    no_evidence: Conditions = Field(default_factory=dict)


class AnnotationConfig(_Section):
    aspects: dict[Identifier, Aspect] = Field(min_length=1)
    visual_age: VisualAgeRule

    @model_validator(mode="after")
    def _consistent(self) -> AnnotationConfig:
        rule = self.visual_age
        groups = [(name, getattr(rule, name)) for name in ("dewasa", "remaja", "no_evidence")]
        groups += [(f"dewasa_all_of.{i}", group) for i, group in enumerate(rule.dewasa_all_of)]
        for name, conditions in groups:
            for aspect_id, levels in conditions.items():
                aspect = self.aspects.get(aspect_id)
                if aspect is None:
                    raise ValueError(f"visual_age.{name} names unknown aspect {aspect_id!r}")
                unknown = [level for level in levels if level not in aspect.levels]
                if unknown:
                    raise ValueError(
                        f"visual_age.{name}.{aspect_id} names unknown levels {unknown}"
                    )
        if any(len(group) < 2 for group in rule.dewasa_all_of):
            raise ValueError("each visual_age.dewasa_all_of group needs at least two aspects")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="forbid", frozen=True)

    paths: PathsConfig
    db: DBConfig
    dataset: DatasetConfig
    predict: PredictConfig = Field(default_factory=PredictConfig)
    labels: LabelsConfig
    content_flags: ContentFlagsConfig
    ui: UIConfig
    annotation: AnnotationConfig

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # config.yaml is the only source of rule values.
        return (init_settings,)


def config_path() -> Path:
    return Path(os.environ.get("APP_CONFIG") or PROJECT_ROOT / "config.yaml")


def load_settings(path: Path | None = None) -> Settings:
    path = path or config_path()
    if not path.is_file():
        raise ConfigError(
            f"Config file not found: {path}. Copy config.example.yaml to config.yaml and edit it."
        )
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")
    try:
        settings = Settings(**data)
    except ValidationError as exc:
        lines = [f"Invalid config file {path}:"]
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "(top level)"
            lines.append(f"  - {location}: {error['msg']}")
        raise ConfigError("\n".join(lines)) from None
    return _resolve_paths(settings, path.parent)


def _resolve_paths(settings: Settings, base: Path) -> Settings:
    def resolve(value: Path) -> Path:
        return (value if value.is_absolute() else (base / value)).resolve()

    resolved = {name: resolve(value) for name, value in settings.paths.model_dump().items()}
    predict = settings.predict.model_copy(
        update={"bundles": tuple(resolve(path) for path in settings.predict.bundles)}
    )
    return settings.model_copy(update={"paths": PathsConfig(**resolved), "predict": predict})
