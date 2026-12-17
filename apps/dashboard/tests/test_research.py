"""Pinned sources, bilingual results, and optional research assets."""

import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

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
        if name == "xai/results.json":
            assert entry["source_path"] == "scripts/xai_eval.py"
            continue
        assert entry["commit"] == manifest["commit"]
        assert entry["source_path"] == name
    assert len(entries) == 430
    assert {
        "dataset_v3/export_20261029/manifest.json",
        "results/augment/params.csv",
        "results/dl/t3_choices.csv",
    } <= entries.keys()
    assert not any(name.endswith(".png") for name in files)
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


def test_snapshot_figures_are_gone(client: TestClient) -> None:
    for path in (
        "/research/figures/report/dataset_kelas.png",
        "/research/reports/figures_dl/test_confusion.png",
        "/research/reports/figures_holdout/confusion_grid_C.png",
        "/research/MANIFEST.json",
        "/research/results/dl/test/preds.csv",
    ):
        assert client.get(path).status_code == 404, path


@pytest.mark.parametrize("lang", ["id", "en"])
def test_research_charts_render(
    client: TestClient, lang: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(research, "LOCAL_FIGURE_DIR", tmp_path)
    pages = {
        "/research": {"progression": 2, "cv-ranking": 2},
        "/research/dataset": {
            "dataset-flow": 0,
            "rating-sources": 2,
            "fold-shares": 3,
            "content-aspects": 0,
        },
        "/research/classical": {
            "svm-scores": 2,
            "svm-classes": 2,
            "svm-confusion": 0,
            "augmentation-counts": 2,
            "augmentation-shares": 3,
            "augmentation-scores": 2,
            "augmentation-differences": 0,
            "augmentation-confusion": 0,
        },
        "/research/cnn": {
            "cnn-architecture": 0,
            "cnn-scores": 2,
            "cnn-classes": 0,
            "cnn-confusion": 0,
            "cnn-search": 2,
            "cnn-curves": 2,
        },
        "/research/transfer": {
            "test-confusion": 0,
            "test-pair": 2,
            "finetune-pair": 2,
            "cv-confusion": 0,
            "finetune-curves": 2,
        },
        "/research/explainability": {"deletion-curves": 3},
        "/research/holdout": {
            "holdout-confusion": 0,
            "holdout-splits": 3,
            "holdout-scores": 0,
            "holdout-effect": 0,
            "holdout-metrics": 0,
            "holdout-cnn-curves": 2,
            "holdout-transfer-curves": 2,
            "holdout-search": 2,
        },
    }
    for path, expected in pages.items():
        response = client.get(path, params={"lang": lang})
        assert response.status_code == 200, path
        assert f'<html lang="{lang}">' in response.text
        assert '<script src="/static/charts.js?' in response.text
        assert "<img" not in response.text
        figures = dict(
            re.findall(
                r'<figure class="chart" role="figure" aria-labelledby="([^"]+)-title">'
                r"(.*?)</figure>",
                response.text,
                re.S,
            )
        )
        assert set(figures) == set(expected)
        for key, series in expected.items():
            html = figures[key]
            assert html.count('class="chart-legend"') == int(series > 1), key
            if series > 1:
                assert (
                    len(
                        re.findall(r'<ul class="chart-legend"[^>]*>(.*?)</ul>', html, re.S)[
                            0
                        ].split("<li>")
                    )
                    - 1
                    == series
                ), key
            has_table = not key.endswith("-confusion") and key != "holdout-metrics"
            assert html.count('class="chart-data"') == int(has_table), key
            assert ('<table class="data-table chart-table">' in html) == has_table, key
            if has_table:
                assert "<summary>Data</summary>" in html, key
            else:
                assert html.count('class="chart-heat-scale"') == 1, key

        if path == "/research":
            assert ("13 models" if lang == "en" else "13 model") in response.text
            ranking = figures["cv-ranking"]
            assert ranking.count('class="chart-dot chart-fold-dot"') == 80
            assert ranking.count('class="chart-right num"') == 16
            assert ranking.count("chart-mean-accent") == 1
            assert 'class="chart-track"' not in ranking
            assert "PE-Core L-14-336" in ranking and "SVM linear" in ranking
            assert ("0.814" if lang == "en" else "0,814") in ranking
        elif path == "/research/dataset":
            assert ("0.01%" if lang == "en" else "0,01%") in figures["content-aspects"]
            assert ("n = 1,274" if lang == "en" else "n = 1.274") in figures["fold-shares"]
            assert response.text.count('class="dataset-class-share"') == 3
            assert all(
                f'class="seg-{group}" style="width:' in response.text
                for group in ("anak", "remaja", "dewasa")
            )
        elif path == "/research/cnn":
            assert figures["cnn-search"].count('class="chart-dot chart-fold-dot"') == 60
            assert figures["cnn-search"].count('class="chart-mean chart-mean-accent"') == 4
            assert figures["cnn-curves"].count("<polyline ") == 10
            assert figures["cnn-curves"].count('class="chart-dot chart-line-best"') == 5
        elif path == "/research/transfer":
            assert figures["test-confusion"].count('class="chart-heat-cell ') == 9
            assert figures["cv-confusion"].count("<option ") == 11
            assert f'value="{FINAL}" selected' in figures["cv-confusion"]
            assert figures["finetune-pair"].count('class="chart-row chart-axis-row"') == 1
            assert figures["finetune-pair"].count('class="chart-pair"') == 12
            assert figures["finetune-curves"].count("<polyline ") == 15
            assert figures["finetune-curves"].count('class="chart-dot chart-line-best"') == 15
        elif path == "/research/explainability":
            assert figures["deletion-curves"].count("<polyline ") == 12
            assert ("20% of pixels removed" if lang == "en" else "20% piksel dihapus") in (
                figures["deletion-curves"]
            )
            table = response.text.split('<table class="data-table research-table explain-table">')[
                1
            ]
            assert table.count("<tr>") == 6
        elif path == "/research/holdout":
            assert figures["holdout-metrics"].count('class="chart-heat-cell ') == 120
            assert figures["holdout-scores"].count('class="chart-series-values num"') == 21
            assert figures["holdout-scores"].count('class="chart-emphasized-value"') == 1
            assert figures["holdout-cnn-curves"].count("<polyline") == 2
            assert figures["holdout-transfer-curves"].count("<polyline") == 6


@pytest.mark.parametrize(
    ("lang", "config", "chosen", "params"),
    [
        (
            "en",
            "Configuration",
            "chosen in folds 2 and 5",
            "Learning rate 6.2e-4 · width 1× · dropout 0.5 · weight decay 1.0e-3 · batch size 64",
        ),
        (
            "id",
            "Konfigurasi",
            "dipilih pada fold 2 dan 5",
            "Laju belajar 6,2e-4 · lebar 1× · dropout 0,5 · peluruhan bobot 1,0e-3"
            " · ukuran batch 64",
        ),
    ],
)
def test_chart_numbering_and_configuration_params(client, lang, config, chosen, params):
    for path in (
        "/research",
        "/research/dataset",
        "/research/classical",
        "/research/cnn",
        "/research/transfer",
        "/research/holdout",
    ):
        html = client.get(path, params={"lang": lang}).text
        assert not re.search(rf"\b(?:Fold|{config}) 0\b", html)
        if path != "/research/holdout":
            assert {int(fold) for fold in re.findall(r"\bFold (\d+)\b", html)} == set(range(1, 6))
            assert {
                int(fold)
                for fold in re.findall(
                    r'<th scope="(?:row|col)"(?: class="num")?>\s*Fold (\d+)\s*</th>', html
                )
            } == set(range(1, 6))
            assert {int(fold) for fold in re.findall(r"data-tip=[^>]+\bFold (\d+)\b", html)} == set(
                range(1, 6)
            )
        if path in ("/research/cnn", "/research/holdout"):
            assert {int(n) for n in re.findall(rf"\b{config} (\d+)\b", html)} == set(range(1, 13))
            assert re.findall(rf'<th scope="row">{config} (\d+)</th>', html) == list(
                map(str, range(1, 13))
            )
        if path == "/research/cnn":
            assert f'<span class="chart-chosen">{chosen}</span>' in html
            assert f"<td>{params}</td>" in html
            tips = [json.loads(tip) for tip in re.findall(r"data-tip='([^']+)'", html)]
            assert [params, f"{config} 1"] in tips


@pytest.mark.parametrize(
    ("lang", "classical", "holdout", "zero"),
    [
        (
            "en",
            ("Duplication", "Augmentation"),
            ("Without augmentation", "With augmentation"),
            "0.000",
        ),
        ("id", ("Duplikasi", "Augmentasi"), ("Tanpa augmentasi", "Dengan augmentasi"), "0,000"),
    ],
)
def test_paired_charts_key_both_value_columns(client, lang, classical, holdout, zero):
    for path, names in (("classical", classical), ("holdout", holdout)):
        html = client.get(f"/research/{path}", params={"lang": lang}).text
        header = re.search(
            r'<div class="chart-series-values chart-series-header">(.*?)</div>', html, re.S
        )[1]
        assert re.findall(
            r'<i class="chart-key chart-key-(\w+)" aria-hidden="true"></i><span>([^<]+)</span>',
            header,
        ) == list(zip(("ring", "dot"), names, strict=True))
        assert f"-{zero}" not in html
        if path == "holdout":
            assert f"[{zero}," in html if lang == "en" else f"[{zero};" in html


def test_cv_matrix_selector_has_a_server_fallback(client: TestClient) -> None:
    for choice, visible in ((BASELINE, BASELINE), ("unknown", FINAL)):
        response = client.get("/research/transfer", params={"lang": "en", "matrix": choice})
        matches = re.findall(r'<div data-matrix="([^"]+)"( hidden)?>', response.text)
        assert len(matches) == 11
        assert [model for model, hidden in matches if not hidden] == [visible]
        assert f'value="{visible}" selected' in response.text


def test_chart_source_data(client: TestClient) -> None:
    charts = client.app.state.research.charts
    assert [row.model for row in charts.stages] == [
        BASELINE,
        "aug_linear_svc",
        "t2",
        "t3",
        "t1_resnet50",
        "t4_resnet50",
        FINAL,
    ]
    assert [group.key for group in charts.ranking.groups] == [
        "frozen",
        "finetune",
        "cnn",
        "classical",
        "augmentation",
    ]
    assert {row.key for row in charts.ranking.groups[-1].rows} == {"aug_linear_svc", "aug_svc_rbf"}
    assert charts.ranking.reference.value == client.app.state.research.cv[BASELINE].report.macro.f1
    assert charts.test_matrix.total == 1274 and charts.test_matrix.correct == 1128
    assert charts.test_matrix.rows[0][0].share == 629 / 679
    assert charts.test_pairs[-1].before.value == pytest.approx(0.5197917391583348)
    assert (
        next(matrix for matrix in charts.cv_matrices if matrix.model == BASELINE).rows[0][0].count
        == 1920
    )
    vgg16_fold = charts.curves.panels[2].curves[0]
    assert vgg16_fold.points[3].value == pytest.approx(0.6835857307150123)
    assert vgg16_fold.best.epoch == 8
    assert charts.curves.phase_epochs == 3


def test_prediction_steps_show_numbers(client: TestClient) -> None:
    for path in ("/", "/predict"):
        response = client.get(path)
        steps = re.findall(
            r'class="prediction-step-number num" aria-hidden="true">(\d)</span>', response.text
        )
        assert steps == ["1", "2", "3"]


def test_local_screenshot_figures_are_optional(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(research, "LOCAL_FIGURE_DIR", tmp_path)
    for name in (*SCREENSHOT_NAMES, "unlisted"):
        Image.new("RGB", (8, 4)).save(tmp_path / f"{name}.png")

    with TestClient(create_app(settings)) as client:
        for lang, label in (("en", "Examples"), ("id", "Contoh")):
            html = client.get("/research/classical", params={"lang": lang}).text
            examples = re.search(
                r'<details class="panel research-more research-examples">(.*?)</details>',
                html,
                re.S,
            )[1]
            assert f"<summary>{label}</summary>" in examples
            assert html.count("<img") == examples.count("<img") == 2
            assert examples.count('<figure class="research-figure">') == 2
            assert examples.count('loading="lazy" width="8" height="4"') == 2
            for name in SCREENSHOT_NAMES:
                route = f"/research/local-figures/{name}.png"
                assert f'src="{route}"' in examples
                response = client.get(route)
                assert response.status_code == 200
                assert response.headers["content-type"] == "image/png"
        assert client.get("/research/local-figures/unlisted.png").status_code == 404
        (tmp_path / "keluaran_filter.png").unlink()
        assert client.get("/research/local-figures/keluaran_filter.png").status_code == 404
        assert client.get("/research/classical").text.count("<img") == 1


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


def test_dataset_chart_data(client: TestClient) -> None:
    charts = client.app.state.research.dataset_charts
    assert (charts.app_ids, charts.rated_games, charts.screenshots) == (9959, 3056, 17152)
    assert (charts.per_game, charts.per_adult_train) == (5, 10)
    assert charts.removals == (("no_age", 1822), ("not_gameplay", 187), ("age_mismatch", 8188))
    assert charts.splits == (("train", 2445, 5681), ("test", 611, 1274))
    assert [
        (row.key, row.total, tuple(segment.count for segment in row.segments))
        for row in charts.ratings.rows
    ] == [
        ("anak", 789, (687, 102)),
        ("remaja", 1541, (1299, 242)),
        ("dewasa", 638, (466, 172)),
        ("unlabeled", 88, (0, 88)),
    ]
    assert [
        (row.key, row.total, tuple(round(s.share * 100, 1) for s in row.segments))
        for row in charts.fold_shares.rows
    ] == [
        ("0", 1137, (46.6, 44.6, 8.8)),
        ("1", 1136, (46.7, 44.6, 8.7)),
        ("2", 1136, (46.7, 44.5, 8.7)),
        ("3", 1136, (46.7, 44.5, 8.7)),
        ("4", 1136, (46.7, 44.5, 8.7)),
        ("test", 1274, (53.3, 42.5, 4.2)),
    ]
    assert [
        (row.key, row.detail, round(row.marks[0].value * 100, 2)) for row in charts.aspects
    ] == [
        ("weapons", 8781, 51.2),
        ("violence", 4867, 28.38),
        ("horror", 3442, 20.07),
        ("blood", 1074, 6.26),
        ("gore", 224, 1.31),
        ("sexual", 224, 1.31),
        ("alcohol", 144, 0.84),
        ("tobacco", 67, 0.39),
        ("gambling", 61, 0.36),
        ("drugs", 14, 0.08),
        ("discrimination", 2, 0.01),
    ]


def test_classical_chart_data(client: TestClient) -> None:
    charts = client.app.state.research.classical_charts
    assert [
        (row.key, row.emphasized, round(row.mean.value, 3)) for row in charts.scores.groups[0].rows
    ] == [
        (BASELINE, True, 0.544),
        ("svc_rbf", False, 0.532),
    ]
    assert [tuple(round(mark.value, 3) for mark in row.marks) for row in charts.classes] == [
        (0.738, 0.734),
        (0.652, 0.609),
        (0.242, 0.253),
    ]
    assert [tuple(mark.value for mark in row.marks) for row in charts.counts] == [
        (2653, 2653),
        (2532, 2532),
        (496, 1488),
    ]
    before, after = charts.shares.rows
    assert (before.total, after.total) == (5681, 6673)
    assert [round(seg.share * 100, 1) for seg in after.segments] == [39.8, 37.9, 22.3]
    assert [[round(row.mean.value, 3) for row in group.rows] for group in charts.arms.groups] == [
        [0.544, 0.537, 0.540],
        [0.532, 0.517, 0.539],
    ]
    assert charts.differences.reference.value == 0
    assert [
        tuple(round(point.mark.value, 3) for point in row.points)
        for row in charts.differences.groups[0].rows
    ] == [
        (-0.007, -0.017),
        (0.222, 0.095),
        (0.059, 0.021),
        (-0.080, -0.024),
        (-0.002, -0.009),
    ]
    assert [(m.model, m.strategy, m.total, m.rows[2][2].count) for m in charts.matrices] == [
        (BASELINE, "cv", 5681, 131),
        ("svc_rbf", "cv", 5681, 155),
        (BASELINE, "test", 1274, 13),
        ("svc_rbf", "test", 1274, 16),
    ]
    assert [(m.strategy, m.total, m.rows[2][2].count) for m in charts.arm_matrices] == [
        ("v3", 5681, 131),
        ("dup", 5681, 241),
        ("aug", 5681, 178),
    ]


def test_cnn_chart_data(client: TestClient) -> None:
    charts = client.app.state.research.cnn_charts
    arch = charts.architecture
    assert arch.input == (224, 400, 3)
    assert arch.blocks == ((112, 200, 32), (56, 100, 64), (28, 50, 128), (14, 25, 256))
    assert (arch.convolutions, arch.kernel, arch.pool, arch.dropout, arch.width, arch.classes) == (
        2,
        3,
        2,
        0.3,
        1,
        3,
    )
    assert [round(row.mean.value, 3) for row in charts.scores.groups[0].rows] == [
        0.544,
        0.514,
        0.562,
    ]
    assert [[cell.count for cell in matrix.rows[2]] for matrix in charts.matrices] == [
        [68, 170, 258],
        [66, 188, 242],
    ]
    configs = charts.search.groups[0].rows
    assert len(configs) == 12 and all(len(row.folds) == 5 for row in configs)
    assert [(row.config, row.chosen) for row in configs if row.chosen] == [
        (5, (1, 4)),
        (7, (2,)),
        (8, (3,)),
        (11, (0,)),
    ]
    assert round(charts.search.reference.value, 3) == 0.539
    assert round(configs[8].mean.value, 3) == 0.571
    assert charts.loss.x == charts.validation.x
    assert charts.loss.y != charts.validation.y
    assert charts.loss.panels[0].curves[4].points[0].value == pytest.approx(1.0335255349631858)
    assert [curve.best.epoch for curve in charts.validation.panels[0].curves] == [7, 3, 8, 30, 21]


def test_holdout_chart_data(client: TestClient) -> None:
    charts = client.app.state.research.holdout_charts
    assert [
        (row.key, row.total, tuple(seg.count for seg in row.segments)) for row in charts.splits.rows
    ] == [
        ("train", 4768, (2284, 2107, 377)),
        ("train_aug", 5522, (2284, 2107, 1131)),
        ("val", 795, (381, 352, 62)),
        ("test", 1392, (667, 615, 110)),
    ]
    assert [group.key for group in charts.scores.groups] == ["C", "D", "TL"]
    assert (charts.scores.scale.minimum, charts.scores.scale.maximum) == (0.1, 0.9)
    assert [point.series for point in charts.scores.groups[0].rows[0].points] == ["none"]
    highlighted = [
        (row.key, point)
        for group in charts.scores.groups
        for row in group.rows
        for point in row.points
        if point.emphasized
    ]
    [(model, point)] = highlighted
    assert (model, point.series, round(point.mark.value, 3)) == (FINAL, "none", 0.798)
    assert (round(point.interval.low, 3), round(point.interval.high, 3)) == (0.753, 0.834)
    diff = charts.differences.groups[0].rows[0].points[0]
    assert [
        round(value, 3) for value in (diff.mark.value, diff.interval.low, diff.interval.high)
    ] == [
        -0.002,
        -0.027,
        0.024,
    ]
    assert [family for family, _ in charts.metrics] == ["C", "D", "TL"]
    assert sum(len(row.runs) for _, rows in charts.metrics for row in rows) == 40
    assert len(charts.matrices) == 40
    assert all(matrix.total == 1392 for matrix in charts.matrices)
    metrics = next(
        dict(row.runs)["none"] for _, rows in charts.metrics for row in rows if row.key == FINAL
    )
    assert [round(cell.value, 3) for cell in metrics] == [0.935, 0.853, 0.606]
    assert [
        round(max(p.value for p in curve.points), 3) for curve in charts.cnn.panels[0].curves
    ] == [
        0.553,
        0.620,
    ]
    assert [
        [round(max(p.value for p in curve.points), 3) for curve in panel.curves]
        for panel in charts.transfer.panels
    ] == [[0.717, 0.754], [0.756, 0.754], [0.756, 0.734]]
    assert len(charts.search) == 12
    assert [round(mark.value, 3) for mark in charts.search[-1].marks] == [0.563, 0.638]


def test_r2_matrix_selectors_have_server_fallbacks(client: TestClient) -> None:
    cases = (
        (
            "/research/classical",
            {"matrix": "svc_rbf-test", "arm_matrix": "aug"},
            ['data-matrix="svc_rbf-test"', 'data-matrix="aug"'],
        ),
        ("/research/cnn", {"matrix": "t3"}, ['data-matrix="t3"']),
        ("/research/holdout", {}, [f'data-matrix="{FINAL}" data-arm="none"']),
        (
            "/research/holdout",
            {"model": "linear_svc", "arm": "aug"},
            ['data-matrix="linear_svc" data-arm="aug"'],
        ),
        (
            "/research/holdout",
            {"model": "dummy_stratified", "arm": "aug"},
            ['data-matrix="dummy_stratified" data-arm="none"'],
        ),
    )
    for path, params, expected in cases:
        html = client.get(path, params={"lang": "en", **params}).text
        assert re.findall(r'<div (data-matrix="[^"]+"(?: data-arm="[^"]+")?)>', html) == expected
