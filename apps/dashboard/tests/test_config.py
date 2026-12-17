from pathlib import Path

import pytest

from app.config import ConfigError, PredictConfig, load_settings
from tests.conftest import write_config


def test_example_config_loads_and_resolves_paths_next_to_the_file(tmp_path: Path):
    settings = load_settings(write_config(tmp_path))

    assert settings.paths.db_path == tmp_path / "data" / "db" / "app.sqlite"
    assert settings.paths.images_dir == (
        tmp_path / "data" / "exports" / "dataset_20261125_102221" / "images"
    )
    assert settings.db.expected_revision == "0003"
    assert settings.dataset.export_name == "dataset_20261125_102221"
    assert settings.predict.lock_wait_s == PredictConfig().lock_wait_s == 20
    assert settings.predict.idle_unload_s == PredictConfig().idle_unload_s == 600
    assert settings.ui.default_language == "id"
    assert settings.labels.esrb["e10+"] is None  # a known rating without an age group
    assert settings.ui.tz.key == "Asia/Jakarta"
    assert settings.annotation.aspects["blood"].default == "none"
    assert list(settings.annotation.aspects["sexual"].levels)[-1] == "explicit"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"labels": {"pegi": {"3": "kids"}}}, "labels.pegi.3"),
        ({"labels": {"esrb": {"e10": "none"}}}, "labels.esrb.e10"),
        ({"ui": {"timezone": "Mars/Olympus"}}, "unknown time zone"),
        ({"surprise": {"key": 1}}, "surprise"),
        ({"ui": {"progress_poll_s": 2}}, "ui.progress_poll_s"),
        ({"ui": {"default_language": "fr"}}, "ui.default_language"),
        ({"dataset": {"export_name": "../outside"}}, "dataset.export_name"),
        ({"db": {"expected_revision": 3}}, "db.expected_revision"),
        ({"predict": {"idle_unload_s": 0}}, "predict.idle_unload_s"),
        ({"predict": {"idle_unload_s": 1.5}}, "predict.idle_unload_s"),
        (
            {"annotation": {"visual_age": {"dewasa": {"smell": ["strong"]}}}},
            "visual_age.dewasa names unknown aspect 'smell'",
        ),
        (
            {"annotation": {"visual_age": {"remaja": {"blood": ["purple"]}}}},
            "visual_age.remaja.blood names unknown levels",
        ),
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


def test_missing_config_file_explains_how_to_create_it(tmp_path: Path):
    with pytest.raises(ConfigError, match="Copy config.example.yaml to config.yaml"):
        load_settings(tmp_path / "config.yaml")
