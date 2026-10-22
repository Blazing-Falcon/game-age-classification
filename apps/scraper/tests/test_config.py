from pathlib import Path

import pytest

from app.config import ConfigError, load_settings
from tests.conftest import write_config


def test_example_config_loads_and_resolves_paths_next_to_the_file(tmp_path: Path):
    settings = load_settings(write_config(tmp_path))

    assert settings.paths.db_path == tmp_path / "data" / "db" / "app.sqlite"
    assert settings.paths.images_dir == tmp_path / "data" / "images"
    assert settings.rate_limits.appdetails_interval_s == 1.6
    assert settings.screenshots.cap_default == 5
    assert settings.labels.esrb["e10+"] is None  # a known rating without an age group
    assert settings.content_flags.explicit_ids == [3, 4]
    assert settings.ui.tz.key == "Asia/Jakarta"
    assert settings.annotation.aspects["blood"].default == "none"
    assert list(settings.annotation.aspects["sexual"].levels)[-1] == "explicit"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rate_limits": {"steamspy_all_interval_s": 30}}, "rate_limits.steamspy_all_interval_s"),
        ({"screenshots": {"cap_max": 20}}, "screenshots.cap_max"),
        ({"screenshots": {"cap_default": 9, "cap_max": 8}}, "cap_default must not exceed cap_max"),
        ({"screenshots": {"download_scope_default": "everything"}}, "download_scope_default"),
        ({"labels": {"pegi": {"3": "kids"}}}, "labels.pegi.3"),
        ({"labels": {"esrb": {"e10": "none"}}}, "labels.esrb.e10"),
        ({"ui": {"timezone": "Mars/Olympus"}}, "unknown time zone"),
        ({"rate_limits": {"interval_ceiling_s": 1.0}}, "interval_ceiling_s"),
        ({"surprise": {"key": 1}}, "surprise"),
        ({"annotation": {"aspects": {"gore": {"key": "v"}}}}, "aspect keys must be unique"),
        ({"annotation": {"aspects": {"gore": {"key": "j"}}}}, "used by the game controls"),
        (
            {"annotation": {"visual_age": {"dewasa": {"smell": ["strong"]}}}},
            "visual_age.dewasa names unknown aspect 'smell'",
        ),
        (
            {"annotation": {"visual_age": {"remaja": {"blood": ["purple"]}}}},
            "visual_age.remaja.blood names unknown levels",
        ),
        ({"annotation": {"guide": {"age_groups": {"anak": None}}}}, "age_groups.anak"),
        (
            {"annotation": {"visual_age": {"dewasa_all_of": [{"blood": ["purple"], "gore": []}]}}},
            "visual_age.dewasa_all_of.0.blood names unknown levels",
        ),
        (
            {"annotation": {"visual_age": {"dewasa_all_of": [{"blood": ["realistic"]}]}}},
            "needs at least two aspects",
        ),
    ],
)
def test_invalid_values_fail_with_a_clear_message(tmp_path: Path, overrides, message):
    with pytest.raises(ConfigError) as excinfo:
        load_settings(write_config(tmp_path, overrides))

    assert "Invalid config file" in str(excinfo.value)
    assert message in str(excinfo.value)


def test_a_missing_relabel_queue_file_is_rejected(tmp_path: Path):
    path = write_config(tmp_path, {"annotation": {"relabel_queue": "queue.csv"}})
    with pytest.raises(ConfigError, match="relabel_queue: file not found"):
        load_settings(path)
    (tmp_path / "queue.csv").write_text("appid\n10\n", encoding="utf-8")
    assert load_settings(path).annotation.relabel_queue == tmp_path.resolve() / "queue.csv"


def test_missing_config_file_explains_how_to_create_it(tmp_path: Path):
    with pytest.raises(ConfigError, match="Copy config.example.yaml to config.yaml"):
        load_settings(tmp_path / "config.yaml")
