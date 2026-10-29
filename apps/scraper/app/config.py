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
DownloadScope = Literal["rated_only", "all"]
# Aspect and level IDs become CSV column names and values.
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
# Keyboard keys of the game-level controls on the annotate page: j/k/l pick the age group,
# u marks uncertain, i marks "I recognize this game".
GAME_CONTROL_KEYS = frozenset("jklui")


class ConfigError(RuntimeError):
    """config.yaml is missing, unreadable, or has invalid values."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    db_path: Path
    images_dir: Path
    raw_dir: Path
    exports_dir: Path


class SteamConfig(_Section):
    store_country: str = Field(min_length=2)
    store_language: str = Field(min_length=2)
    user_agent: str = Field(min_length=1)


class RateLimitsConfig(_Section):
    steamspy_all_interval_s: float = Field(ge=60)
    appdetails_interval_s: float = Field(gt=0)
    appdetails_max_retries: int = Field(ge=0)
    retry_backoff_base_s: float = Field(gt=0)
    backoff_on_429_s: float = Field(ge=0)
    interval_growth_on_429: float = Field(ge=1)
    interval_ceiling_s: float = Field(gt=0)
    relax_after_s: float = Field(gt=0)
    image_workers: int = Field(ge=1)
    http_timeout_s: float = Field(gt=0)

    @model_validator(mode="after")
    def _ceiling_not_below_base(self) -> RateLimitsConfig:
        if self.interval_ceiling_s < self.appdetails_interval_s:
            raise ValueError("interval_ceiling_s must be at least appdetails_interval_s")
        return self


class ScreenshotsConfig(_Section):
    cap_default: int = Field(ge=1)
    cap_max: int = Field(ge=1, le=15)
    min_valid_for_dataset: int = Field(ge=1)
    download_scope_default: DownloadScope
    enrich_labels_default: tuple[AgeGroup, ...] = Field(min_length=1)
    enrich_cap_default: int = Field(ge=1)

    @model_validator(mode="after")
    def _within_cap(self) -> ScreenshotsConfig:
        if self.cap_default > self.cap_max:
            raise ValueError("cap_default must not exceed cap_max")
        if self.enrich_cap_default > self.cap_max:
            raise ValueError("enrich_cap_default must not exceed cap_max")
        if self.min_valid_for_dataset > self.cap_max:
            raise ValueError("min_valid_for_dataset must not exceed cap_max")
        return self


class ImageQAConfig(_Section):
    blank_gray_std_below: float = Field(ge=0)
    phash_within_game_max_distance: int = Field(ge=0, le=64)
    # Edition search splits the 64-bit hash into distance + 1 chunks, so at most 63.
    phash_edition_max_distance: int = Field(ge=0, le=63)


class LabelsConfig(_Section):
    # A rating mapped to null is a known rating without an age group: the game gets no label.
    pegi: dict[str, AgeGroup | None]
    esrb: dict[str, AgeGroup | None]

    @field_validator("pegi", "esrb")
    @classmethod
    def _normalize_keys(cls, mapping: dict[str, AgeGroup | None]) -> dict[str, AgeGroup | None]:
        return {str(key).strip().lower(): group for key, group in mapping.items()}


class GroupsConfig(_Section):
    developer_stopwords: list[str]


class ContentFlagsConfig(_Section):
    names: dict[int, str]
    explicit_ids: list[int]
    blur_ids: list[int]


class EstimatesConfig(_Section):
    seconds_per_detail: float = Field(gt=0)
    images_per_second: float = Field(gt=0)


class WorkerConfig(_Section):
    poll_interval_s: float = Field(gt=0)
    idle_log_interval_s: float = Field(gt=0)
    progress_interval_s: float = Field(gt=0)
    eta_window: int = Field(ge=1)
    events_kept_per_job: int = Field(ge=1)


class UIConfig(_Section):
    timezone: str
    page_size: int = Field(ge=1)
    progress_poll_s: float = Field(gt=0)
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


class AspectLevel(_Section):
    label: str = Field(min_length=1)
    guide: str = Field(min_length=1)  # Indonesian definition shown in the guide


class Aspect(_Section):
    label: str = Field(min_length=1)
    key: str = Field(pattern=r"^[a-z]$")
    name: str = Field(min_length=1)  # Indonesian name shown in the guide
    about: str = ""
    # The first level is the default: nothing of this aspect is visible.
    levels: dict[Identifier, AspectLevel] = Field(min_length=2)

    @property
    def default(self) -> str:
        return next(iter(self.levels))


Conditions = dict[str, list[str]]  # aspect → levels; any one matching aspect is enough


class VisualAgeRule(_Section):
    """Aspect → levels that make an image dewasa or remaja, or leave it without a visual age."""

    dewasa: Conditions
    # Each group makes an image dewasa only when every aspect in it matches.
    dewasa_all_of: list[Conditions] = Field(default_factory=list)
    remaja: Conditions
    no_evidence: Conditions = Field(default_factory=dict)


class AnnotationGuide(_Section):
    intro: str
    steps: list[str]
    call: str
    age_groups: dict[AgeGroup, str]

    @field_validator("age_groups")
    @classmethod
    def _every_group(cls, groups: dict[str, str]) -> dict[str, str]:
        missing = [group for group in ("anak", "remaja", "dewasa") if group not in groups]
        if missing:
            raise ValueError(f"describe every age group; missing: {', '.join(missing)}")
        return groups


class AnnotationConfig(_Section):
    # Stored with every saved annotation; raise it whenever the guide texts change.
    codebook_version: int = Field(ge=1)
    queue_seed: int
    pilot_games: int = Field(ge=1)
    relabel_fraction: float = Field(gt=0, le=1)
    relabel_after_days: float = Field(ge=0)
    # CSV with an appid column: round 2 serves these games in file order instead of the
    # relabel_fraction sample.
    relabel_queue: Path | None = None
    aspects: dict[Identifier, Aspect] = Field(min_length=1)
    visual_age: VisualAgeRule
    guide: AnnotationGuide

    @model_validator(mode="after")
    def _consistent(self) -> AnnotationConfig:
        keys = [aspect.key for aspect in self.aspects.values()]
        repeated = sorted({key for key in keys if keys.count(key) > 1})
        if repeated:
            raise ValueError(f"aspect keys must be unique; repeated: {', '.join(repeated)}")
        taken = sorted(set(keys) & GAME_CONTROL_KEYS)
        if taken:
            raise ValueError(f"aspect keys {', '.join(taken)} are used by the game controls")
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
    steam: SteamConfig
    rate_limits: RateLimitsConfig
    screenshots: ScreenshotsConfig
    image_qa: ImageQAConfig
    labels: LabelsConfig
    groups: GroupsConfig
    content_flags: ContentFlagsConfig
    estimates: EstimatesConfig
    worker: WorkerConfig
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
    annotation = settings.annotation
    if annotation.relabel_queue is not None:
        queue = resolve(annotation.relabel_queue)
        if not queue.is_file():
            raise ConfigError(f"annotation.relabel_queue: file not found: {queue}")
        annotation = annotation.model_copy(update={"relabel_queue": queue})
    return settings.model_copy(update={"paths": PathsConfig(**resolved), "annotation": annotation})
