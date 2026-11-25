"""Pinned sources, bilingual results, and optional research assets."""

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, ConfigError, Settings
from app.core.research import BASELINE, FINAL
from app.main import create_app
from app.services import research

SCREENSHOT_NAMES = ("augmentasi_contoh", "keluaran_filter")


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def snapshot_without_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    snapshot = tmp_path / "research"
    shutil.copytree(
        research.RESEARCH_ROOT, snapshot, ignore=shutil.ignore_patterns("predict_example.json")
    )
    monkeypatch.setattr(research, "RESEARCH_ROOT", snapshot)
    return snapshot


def test_research_source_numbers(client: TestClient) -> None:
    study = client.app.state.research
    assert round(study.cv[FINAL].report.macro.f1, 4) == 0.8142
    assert round(study.e5_test.macro.f1, 4) == 0.7808
    assert round(study.cv[BASELINE].report.macro.f1, 4) == 0.5442
    assert round(study.holdout[FINAL]["none"].test, 3) == 0.798

    assert study.candidate_count == 13
    assert study.dataset.games == 2968
    assert study.dataset.target_games == 2107
    assert study.dataset.test_games == 427
    assert study.dataset.classes == {"anak": 3332, "remaja": 3074, "dewasa": 549}
    assert study.dataset.splits == {"train": 5681, "test": 1274}
    assert len(study.t3_search) == 12
    assert round(study.gate.difference, 3) == 0.270
    assert study.gate.p == pytest.approx(5.672809895826475e-5)
    assert not study.augmentation.passed


@pytest.mark.parametrize(("lang", "decimal"), [("id", ","), ("en", ".")])
def test_research_page_numbers(client: TestClient, lang: str, decimal: str) -> None:
    pages = {
        "/": ("0.814", "0.781", "0.544", "+0.270"),
        "/research": ("0.814", "0.781", "0.544"),
        "/research/classical": ("0.544", "0.540", "0.537"),
        "/research/transfer": ("0.814", "0.781", "0.544", "0.7808", "5.7e-5"),
        "/research/holdout": ("0.798", "0.753", "0.834"),
    }
    for path, expected in pages.items():
        response = client.get(path, params={"lang": lang})
        assert response.status_code == 200, path
        assert all(value.replace(".", decimal) in response.text for value in expected), path

    holdout = client.get("/research/holdout", params={"lang": lang}).text
    assert "0.7808".replace(".", decimal) not in holdout
    assert 'href="/research/holdout" aria-current="page"' in holdout
    assert "exp-holdout" in holdout and "98ee986a" in holdout


def test_snapshot_manifest_lists_every_file() -> None:
    root = research.RESEARCH_ROOT
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    assert manifest["repository"] == "Blazing-Falcon/game-age-prediction"
    assert manifest["branch"] == "exp-holdout"
    assert manifest["commit"] == "98ee986a952632e31f20912e7b764619b4c12a1a"
    entries = {entry["path"]: entry for entry in manifest["files"]}
    assert len(entries) == len(manifest["files"])
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    assert files - {"predict_example.json"} == {"MANIFEST.json", *entries}
    for name, entry in entries.items():
        with (root / name).open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == entry["sha256"], name
        if name.startswith("figures/report/"):
            assert entry["commit"] is None
            assert (
                entry["source_path"] == f"reference/dashboard_app/report_figures/{Path(name).name}"
            )
        else:
            assert entry["commit"] == manifest["commit"]
            assert entry["source_path"] == name
    assert not any(stem in name for stem in SCREENSHOT_NAMES for name in files)
    paths = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=PROJECT_ROOT
    ).decode()
    assert not any(stem in path for stem in SCREENSHOT_NAMES for path in paths.split("\0"))


@pytest.mark.parametrize(
    ("exists", "problem"), [(False, "file missing"), (True, "SHA-256 mismatch")]
)
def test_startup_validates_research_file(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exists: bool, problem: str
) -> None:
    name = "fold_scores.csv"
    monkeypatch.setattr(research, "RESEARCH_ROOT", tmp_path)
    (tmp_path / "MANIFEST.json").write_text(
        json.dumps({"files": [{"path": name, "sha256": hashlib.sha256(b"original").hexdigest()}]}),
        encoding="utf-8",
    )
    if exists:
        (tmp_path / name).write_bytes(b"modified")
    with pytest.raises(ConfigError, match=f"Research snapshot {problem}: {name}"):
        create_app(settings)


def test_figures_are_allow_listed(client: TestClient) -> None:
    route = "/research/reports/figures_dl/test_confusion.png"
    html = client.get("/research/transfer").text
    assert f'src="{route}"' in html and 'loading="lazy" width="' in html
    figure = client.get(route)
    assert figure.status_code == 200 and figure.headers["Content-Type"] == "image/png"
    assert figure.content.startswith(b"\x89PNG\r\n\x1a\n")
    for path in (
        "/research/reports/figures_dl/unlisted.png",
        "/research/MANIFEST.json",
        "/research/results/dl/test/preds.csv",
        "/research/figures/report/augmentasi_contoh.png",
    ):
        assert client.get(path).status_code == 404, path


def test_local_screenshot_figures_are_optional(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(research, "LOCAL_FIGURE_DIR", tmp_path)
    fixture = research.RESEARCH_ROOT / "figures/report/dataset_kelas.png"
    (tmp_path / "augmentasi_contoh.png").write_bytes(fixture.read_bytes())
    (tmp_path / "unlisted.png").write_bytes(fixture.read_bytes())

    with TestClient(create_app(settings)) as client:
        html = client.get("/research/classical").text
        for name, status in (
            ("augmentasi_contoh", 200),
            ("keluaran_filter", 404),
            ("unlisted", 404),
        ):
            route = f"/research/local-figures/{name}.png"
            assert (route in html) == (status == 200)
            assert client.get(route).status_code == status


def test_dashboard_example_is_optional(settings: Settings, snapshot_without_example: Path) -> None:
    with TestClient(create_app(settings)) as client:
        html = client.get("/").text
    assert 'class="prediction-example"' not in html
    assert 'class="prediction-steps"' in html
    assert "PE-Core B-16" in html


def test_dashboard_example_renders_from_snapshot_fixture(
    settings: Settings, snapshot_without_example: Path
) -> None:
    probabilities = {"anak": 0.102, "remaja": 0.675, "dewasa": 0.223}
    (snapshot_without_example / "predict_example.json").write_text(
        json.dumps(
            {
                "appid": 1252330,
                "image_ids": [15127, 15128, 15129, 15130, 15131],
                "model": "PE-Core B-16",
                "bundle_sha256": "a" * 64,
                "per_image": [probabilities] * 5,
                "mean": probabilities,
                "group": "dewasa",
            }
        ),
        encoding="utf-8",
    )
    with TestClient(create_app(settings)) as client:
        for lang, caption, percent, step in (
            ("id", "ID aplikasi 1252330", "67,5%", "rata-rata probabilitas tertinggi"),
            ("en", "App ID 1252330", "67.5%", "highest mean probability"),
        ):
            response = client.get("/", params={"lang": lang})
            assert response.status_code == 200
            assert 'class="prediction-example"' in response.text
            assert caption in response.text
            assert step in response.text
            assert f"remaja {percent}" in response.text
            assert '<span class="age age-remaja">remaja</span>' in response.text
