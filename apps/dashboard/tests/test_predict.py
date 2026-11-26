"""Predict form, bundle validation and optional parity with the trained bundle."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from functools import partial
from multiprocessing import active_children
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import numpy as np
import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from starlette.types import Message

from app.config import PROJECT_ROOT, AgeGroup, PredictConfig, Settings, load_settings
from app.core.labels import AGE_GROUPS
from app.core.predict import DEFAULT_RULE, RULE_SCHEMA, FloatArray, Head, game_group, softmax
from app.main import create_app
from app.services import predict_worker
from app.services.predict import (
    BundleError,
    BundleManifest,
    Display,
    Predictor,
    load_predictor,
    sha256,
)
from app.services.predict_worker import TorchEmbedder, build_embedder
from app.services.research import PredictionExample
from app.web.uploads import UploadError, read_uploads
from scripts.parity_check import check_parity
from tests.predict_worker_helper import fake_worker

PARTIAL = {"X-Predict-Partial": "1"}


def image_bytes(kind: str = "PNG", size: tuple[int, int] = (32, 24)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, (255, 0, 0)).save(output, format=kind)
    return output.getvalue()


def manifest_data() -> dict[str, Any]:
    return {
        "name": "PE-Core B-16",
        "timm_model": "vit_pe_core_base_patch16_224",
        "create_kwargs": {"num_classes": 1024, "global_pool": "map"},
        "preprocess": {
            "image_size": 224,
            "resize_mode": "squash",
            "interpolation": "bilinear",
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "files": {
            "visual.safetensors": "a" * 64,
            "head.npz": "b" * 64,
        },
        "source_commit": "c" * 40,
        "display": {"cv_macro_f1": 0.7933},
    }


class StubEmbedder:
    def embed(self, images: Iterable[Image.Image]) -> FloatArray:
        return np.array([np.array(image.getpixel((0, 0))[:2]) / 255 for image in images])


@pytest.fixture
def client(make_settings: Callable[[dict[str, Any]], Settings]) -> Iterator[TestClient]:
    settings = make_settings({"predict": {"lock_wait_s": 0.01, "max_image_pixels": 4_000_000}})
    app = create_app(settings, password="")
    app.state.predictor = Predictor(
        settings.predict,
        BundleManifest.model_validate_json(json.dumps(manifest_data())),
        StubEmbedder(),
        Head(np.zeros(2), np.ones(2), np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]), np.zeros(3)),
        DEFAULT_RULE,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("lang", "title", "score", "probability", "count", "rule"),
    [
        ("en", "Choose files", "0.793", "57.6%", "From 3 screenshots", "Mean of probabilities"),
        (
            "id",
            "Pilih berkas",
            "0,793",
            "57,6%",
            "Dari 3 tangkapan layar",
            "Rata-rata probabilitas",
        ),
    ],
)
def test_predict_page_and_results(
    client: TestClient, lang: str, title: str, score: str, probability: str, count: str, rule: str
) -> None:
    url = f"/predict?lang={lang}"
    page = client.get(url)
    assert page.status_code == 200
    assert f'<html lang="{lang}">' in page.text
    assert all(text in page.text for text in (title, score, rule, "PE-Core B-16"))
    assert "Test macro F1" not in page.text
    assert 'name="screenshots"' in page.text
    assert 'x-for="([file, url]) in files"' in page.text
    assert "predict.js" in page.text
    assert 'class="panel predict-result"' not in page.text

    files = [
        ("screenshots", (f"<shot-{kind}>.bin", image_bytes(kind), "application/octet-stream"))
        for kind in ("JPEG", "PNG", "WEBP")
    ]
    for headers in (PARTIAL, {}):
        response = client.post(url, headers=headers, files=files)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        assert ("<html" in response.text) == (not headers)
        assert response.headers.get("X-Predict-Partial") == headers.get("X-Predict-Partial")
        assert all(text in response.text for text in (probability, count, "age-remaja", "ESRB"))
        assert response.text.count('class="predict-card"') == 3
        assert "&lt;shot-JPEG&gt;.bin" in response.text
        assert "<shot-JPEG>" not in response.text
        assert 'data-preview-index="0" hidden' in response.text
        assert 'data-preview-index="2" hidden' in response.text
        assert "<img src=" not in response.text


@pytest.mark.parametrize(
    ("family", "params", "names", "steps"),
    [
        (
            "mean",
            {},
            ("Mean of probabilities", "Rata-rata probabilitas"),
            ("highest mean probability", "rata-rata probabilitas tertinggi"),
        ),
        (
            "count",
            {"k": 1000, "t_d": 0.1525, "t_r": 0.205},
            ("Count above thresholds", "Jumlah yang memenuhi ambang"),
            ("required count is 1,000", "Jumlah yang disyaratkan adalah 1.000"),
        ),
        (
            "mean_threshold",
            {"t_d": 0.1525, "t_r": 0.205},
            ("Mean probability thresholds", "Ambang rata-rata probabilitas"),
            ("mean dewasa probability is at least 15.25%", "probabilitas dewasa minimal 15,25%"),
        ),
    ],
)
def test_prediction_pages_use_bundle_rule_and_display(
    client: TestClient,
    family: str,
    params: dict[str, int | float],
    names: tuple[str, str],
    steps: tuple[str, str],
) -> None:
    predictor: Predictor = client.app.state.predictor
    manifest = predictor.manifest.model_copy(update={"display": Display(test_macro_f1=0.0)})
    rule = RULE_SCHEMA.validate_python({"family": family, "params": params})
    client.app.state.predictor = replace(predictor, manifest=manifest, rule=rule)
    for lang, decimal, name, step in zip(("en", "id"), (".", ","), names, steps, strict=True):
        predict = client.get(f"/predict?lang={lang}")
        dashboard = client.get(f"/?lang={lang}")
        assert predict.status_code == dashboard.status_code == 200
        assert all(text in predict.text for text in (name, "Test macro F1", f"0{decimal}000"))
        assert "CV macro F1" not in predict.text
        for response in (predict, dashboard):
            steps_html = response.text.split('<ol class="prediction-steps"', 1)[1].split("</ol>")[0]
            rule_step = steps_html.split("<li>")[3]
            assert step in rule_step
            if family != "mean":
                assert f"15{decimal}25%" in rule_step
                assert f"20{decimal}5%" in rule_step


@pytest.mark.parametrize(
    ("family", "params", "group", "reasons"),
    [
        (
            "mean_threshold",
            {"t_d": 0.15, "t_r": 0.2},
            "dewasa",
            ("dewasa probability reaches the 15% threshold", "dewasa mencapai ambang 15%"),
        ),
        (
            "mean_threshold",
            {"t_d": 0.4, "t_r": 0.8},
            "remaja",
            (
                "remaja and dewasa reaches the 80% threshold",
                "remaja dan dewasa mencapai ambang 80%",
            ),
        ),
        (
            "mean_threshold",
            {"t_d": 0.4, "t_r": 0.95},
            "anak",
            ("both means are below their thresholds", "kedua rata-rata di bawah ambang"),
        ),
        (
            "count",
            {"k": 3, "t_d": 0.15, "t_r": 0.2},
            "dewasa",
            (
                "2 of the screenshots met the 15% dewasa threshold (minimum 2)",
                "ambang dewasa 15% (minimal 2)",
            ),
        ),
        (
            "count",
            {"k": 1, "t_d": 0.4, "t_r": 0.85},
            "remaja",
            (
                "1 of the screenshots met the 85% combined threshold (minimum 1)",
                "ambang gabungan 85% (minimal 1)",
            ),
        ),
        (
            "count",
            {"k": 2, "t_d": 0.4, "t_r": 0.85},
            "anak",
            (
                "neither threshold is met by 2 or more screenshots",
                "masing-masing ambang kurang dari 2",
            ),
        ),
    ],
)
def test_dashboard_example_explains_threshold_result(
    client: TestClient,
    family: str,
    params: dict[str, int | float],
    group: AgeGroup,
    reasons: tuple[str, str],
) -> None:
    state = client.app.state
    example = PredictionExample.model_validate(
        {
            "appid": 1252330,
            "image_ids": [15127, 15128],
            "model": "PE-Core B-16",
            "bundle_sha256": "a" * 64,
            "per_image": [
                {"anak": 0.1, "remaja": 0.7, "dewasa": 0.2},
                {"anak": 0.2, "remaja": 0.5, "dewasa": 0.3},
            ],
            "mean": {"anak": 0.15, "remaja": 0.6, "dewasa": 0.25},
            "group": "remaja",
        }
    )
    state.research = replace(state.research, prediction_example=example)
    rule = RULE_SCHEMA.validate_python({"family": family, "params": params})
    state.predictor = replace(state.predictor, rule=rule)
    for lang, reason in zip(("en", "id"), reasons, strict=True):
        response = client.get(f"/?lang={lang}")
        assert response.status_code == 200
        assert f'<span class="age age-{group}">{group}</span>' in response.text
        assert reason in response.text


def test_no_files_and_malformed_form(client: TestClient) -> None:
    empty_part = (
        b'--test\r\nContent-Disposition: form-data; name="screenshots"; filename=""'
        b"\r\n\r\n\r\n--test--\r\n"
    )
    headers = {**PARTIAL, "Content-Type": "multipart/form-data; boundary=test"}
    for body in (empty_part, b"--test--\r\n"):
        response = client.post("/predict?lang=en", headers=headers, content=body)
        assert response.status_code == 400
        assert "Choose at least one screenshot" in response.text

    response = client.post("/predict?lang=en", headers=headers, content=empty_part[:-6])
    assert response.status_code == 400
    assert "invalid or incomplete" in response.text
    assert client.post("/predict", content="plain text").status_code == 400


@pytest.mark.parametrize(
    ("kind", "status", "message"),
    [
        ("file_count", 413, "Choose up to 10 screenshots"),
        ("file_size", 413, "Each screenshot must be 10 MB or smaller"),
        ("gif", 415, "Choose valid JPEG, PNG or WebP"),
        ("non_image", 415, "Choose valid JPEG, PNG or WebP"),
        ("truncated", 400, "A screenshot is damaged or incomplete"),
        ("pixels", 413, "at most 4,000,000 pixels"),
    ],
)
def test_predict_upload_limits(client: TestClient, kind: str, status: int, message: str) -> None:
    contents = {
        "file_count": image_bytes(),
        "file_size": b"x" * (10 * 1024 * 1024 + 1) if kind == "file_size" else b"",
        "gif": image_bytes("GIF"),
        "non_image": b"not an image",
        "truncated": image_bytes("JPEG")[:-20],
        "pixels": image_bytes(size=(2001, 2000)),
    }
    files = [("screenshots", ("screenshot.jpg", contents[kind], "image/jpeg"))]
    response = client.post(
        "/predict?lang=en", headers=PARTIAL, files=files * (11 if kind == "file_count" else 1)
    )
    assert response.status_code == status
    assert message in response.text
    assert "screenshot.jpg" not in response.text


def test_native_error_returns_full_page(client: TestClient) -> None:
    response = client.post("/predict", files={"screenshots": ("bad.png", b"wrong")})
    assert response.status_code == 415
    assert '<html lang="id">' in response.text
    assert "Pilih tangkapan layar JPEG, PNG, atau WebP yang valid" in response.text


@pytest.mark.parametrize("limit", ["file_size", "body_size"])
def test_stream_stops_reading_on_limits(limit: str) -> None:
    limits = PredictConfig(max_files=1, max_file_mb=1)
    headers = [(b"content-type", b"multipart/form-data; boundary=limit")]
    part = (
        b'--limit\r\nContent-Disposition: form-data; name="screenshots"; filename="a.png"\r\n\r\n'
    )
    payloads = {
        "file_size": part + b"x" * (limits.max_file_bytes + 1024),
        "body_size": b"\r\n" * (limits.max_file_bytes + 16385),
    }
    chunks = iter([payloads[limit]])

    async def receive() -> Message:
        chunk = next(chunks, None)
        assert chunk is not None, "The server read beyond the offending chunk"
        return {"type": "http.request", "body": chunk, "more_body": True}

    request = Request({"type": "http", "headers": headers}, receive)
    with pytest.raises(UploadError, match=limit):
        asyncio.run(read_uploads(request, limits))


def test_busy_prediction_times_out_and_recovers(client: TestClient) -> None:
    predictor: Predictor = client.app.state.predictor
    headers = PARTIAL
    files = {"screenshots": ("photo.png", image_bytes())}
    with predictor.lock:
        response = client.post("/predict?lang=en", headers=headers, files=files)
    assert response.status_code == 503
    assert "The model is busy. Try again." in response.text
    assert client.post("/predict?lang=en", headers=headers, files=files).status_code == 200


@pytest.fixture
def worker_settings(make_settings: Callable[[dict[str, Any]], Settings]) -> Settings:
    settings = make_settings({"predict": {"idle_unload_s": 1}})
    directory = settings.predict.bundle_dir
    directory.mkdir(parents=True)
    (directory / "visual.safetensors").write_bytes(b"unused by fake worker")
    np.savez(
        directory / "head.npz",
        classes=AGE_GROUPS,
        coef=np.zeros((3, 1024)),
        intercept=np.zeros(3),
        scaler_mean=np.zeros(1024),
        scaler_scale=np.ones(1024),
    )
    manifest = manifest_data()
    manifest["files"] = {name: sha256(directory / name) for name in manifest["files"]}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return settings


def test_worker_starts_lazily_reuses_and_unloads_when_idle(
    worker_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(predict_worker, "worker_main", fake_worker)
    children_before = {child.pid for child in active_children()}
    predictor = load_predictor(worker_settings.predict)
    assert predictor is not None

    def worker_pids() -> set[int | None]:
        with predictor.lock:
            return {child.pid for child in active_children()} - children_before

    screenshots = (image_bytes(), bytearray(image_bytes()))
    try:
        assert not worker_pids()
        first = predictor.predict(screenshots).embeddings
        assert first.shape == (2, 1024)
        assert first.dtype == np.float32
        np.testing.assert_array_equal(np.linalg.norm(first, axis=1), [1, 1])
        original = worker_pids()
        assert len(original) == 1

        np.testing.assert_array_equal(predictor.predict(screenshots).embeddings, first)
        assert worker_pids() == original
        deadline = monotonic() + 5
        while worker_pids():
            assert monotonic() < deadline, "Worker did not stop after the idle timeout"
            sleep(0.02)

        np.testing.assert_array_equal(predictor.predict(screenshots).embeddings, first)
        restarted = worker_pids()
        assert len(restarted) == 1 and restarted != original
    finally:
        predictor.close()
    assert not worker_pids()


def test_worker_crash_returns_503_and_recovers(
    worker_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(predict_worker, "worker_main", fake_worker)
    children_before = {child.pid for child in active_children()}
    app = create_app(worker_settings, password="")
    with TestClient(app) as test_client:
        assert not ({child.pid for child in active_children()} - children_before)
        response = test_client.post(
            "/predict?lang=en", headers=PARTIAL, files={"screenshots": ("crash.png", b"exit")}
        )
        assert response.status_code == 503
        assert "The prediction model stopped responding. Try again." in response.text
        assert "crash.png" not in response.text
        assert not ({child.pid for child in active_children()} - children_before)

        response = test_client.post(
            "/predict?lang=en", headers=PARTIAL, files={"screenshots": ("bad.png", b"wrong")}
        )
        assert response.status_code == 415
        assert "Choose valid JPEG, PNG or WebP" in response.text
        recovered = {child.pid for child in active_children()} - children_before
        assert len(recovered) == 1

        response = test_client.post(
            "/predict?lang=en", headers=PARTIAL, files={"screenshots": ("ok.png", image_bytes())}
        )
        assert response.status_code == 200
        assert {child.pid for child in active_children()} - children_before == recovered
    assert not ({child.pid for child in active_children()} - children_before)


def test_web_process_stays_free_of_model_imports(worker_settings: Settings, tmp_path: Path) -> None:
    script = """
import sys
from pathlib import Path

from app.config import load_settings
from app.main import create_app
from app.services import predict_worker
from tests.predict_worker_helper import fake_worker

predict_worker.worker_main = fake_worker
app = create_app(load_settings(Path(sys.argv[1])), password="")
model_modules = {"torch", "timm", "open_clip"}
assert model_modules.isdisjoint(sys.modules)
predictor = app.state.predictor
try:
    assert predictor.predict([bytes.fromhex(sys.argv[2])]).embeddings.shape == (1, 1024)
    assert model_modules.isdisjoint(sys.modules)
finally:
    predictor.close()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "config.yaml"), image_bytes().hex()],
        cwd=PROJECT_ROOT,
        check=True,
        timeout=20,
    )


def test_large_image_upload_uses_no_temp_files(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = io.BytesIO()
    Image.new("RGB", (1920, 1640)).save(output, format="PNG", compress_level=0)
    image = output.getvalue()
    assert 9 * 1024 * 1024 <= len(image) < 10 * 1024 * 1024

    def forbid(*args: object, **kwargs: object) -> None:
        pytest.fail("Upload attempted to write a temporary file")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", forbid)
    for name in (
        "TemporaryFile",
        "NamedTemporaryFile",
        "SpooledTemporaryFile",
        "mkstemp",
        "mkdtemp",
    ):
        monkeypatch.setattr(tempfile, name, forbid)
    response = client.post("/predict", files={"screenshots": ("nine-megabytes.png", image)})
    assert response.status_code == 200
    assert "nine-megabytes.png" in response.text


def test_missing_bundle_starts_app_and_disables_prediction(settings: Settings) -> None:
    with TestClient(create_app(settings, password="")) as client:
        page = client.get("/predict?lang=en")
        assert page.status_code == 200
        assert "The prediction model is not available." in page.text
        assert "disabled" in page.text
        response = client.post("/predict?lang=en", headers=PARTIAL)
        assert response.status_code == 503
        assert "The prediction model is not available." in response.text


def test_head_math() -> None:
    head = Head(
        np.array([1.0, -2.0]),
        np.array([2.0, 4.0]),
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]]),
        np.array([2.0, 0.0, 1.0]),
    )
    # [5, 2] scales to [2, 1], which gives logits [4, 1, 2].
    expected = np.exp([4, 1, 2])
    np.testing.assert_allclose(
        head.probabilities(np.array([[5.0, 2.0]]))[0], expected / expected.sum()
    )
    np.testing.assert_allclose(
        softmax(np.array([[1004.0, 1001.0, 1002.0]]))[0], expected / expected.sum()
    )


@pytest.mark.parametrize(
    ("family", "params", "probabilities", "group"),
    [
        ("mean", {}, [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3]], "anak"),
        ("mean", {}, [[0.1, 0.7, 0.2], [0.1, 0.2, 0.7]], "remaja"),
        ("count", {"k": 3, "t_d": 0.5, "t_r": 0.5}, [[0.25, 0.25, 0.5]] * 2, "dewasa"),
        ("count", {"k": 2, "t_d": 0.5, "t_r": 0.5}, [[0.3, 0.3, 0.4], [0.5, 0.25, 0.25]], "remaja"),
        (
            "count",
            {"k": 2, "t_d": 0.5, "t_r": 0.5},
            [[0.3, 0.3, 0.4], [0.75, 0.125, 0.125]],
            "anak",
        ),
        ("mean_threshold", {"t_d": 0.5, "t_r": 0.5}, [[0.1, 0.1, 0.8], [0.6, 0.2, 0.2]], "dewasa"),
        (
            "mean_threshold",
            {"t_d": 0.5, "t_r": 0.5},
            [[0.75, 0.125, 0.125], [0.25, 0.375, 0.375]],
            "remaja",
        ),
        ("mean_threshold", {"t_d": 0.5, "t_r": 0.5}, [[0.7, 0.2, 0.1]], "anak"),
    ],
)
def test_game_rules(
    family: str, params: dict[str, int | float], probabilities: list[list[float]], group: AgeGroup
) -> None:
    rule = RULE_SCHEMA.validate_python({"family": family, "params": params, "cv": {"score": 0.8}})
    assert game_group(np.array(probabilities), rule) == group


@pytest.mark.parametrize(
    "bad_rule",
    [
        {"family": "vote", "params": {}},
        {"family": "mean"},
        {"family": "mean", "params": {"t_r": 0.1}},
        {"family": "mean", "params": {}, "other": 1},
        {"family": "mean_threshold", "params": {"t_d": 0.5}},
        {"family": "mean_threshold", "params": {"t_d": 2, "t_r": 0.5}},
        {"family": "count", "params": {"k": 0, "t_d": 0.5, "t_r": 0.5}},
        {"family": "count", "params": {"k": "1", "t_d": 0.5, "t_r": 0.5}},
    ],
)
def test_invalid_rule(bad_rule: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RULE_SCHEMA.validate_json(json.dumps(bad_rule))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        (None, "other", 1),
        (None, "timm_model", "vit_tiny_patch16_224"),
        ("create_kwargs", "pretrained", True),
        ("create_kwargs", "num_classes", 1024.0),
        ("preprocess", "image_size", 336),
        ("preprocess", "std", [0.5, 0, 0.5]),
        ("preprocess", "mean", [0.5, 0.5]),
        ("display", "cv_macro_f1", "0.7933"),
        ("files", "head.npz", "../../head"),
        ("files", "extra.bin", "f" * 64),
        ("files", "parity.csv", "f" * 64),
    ],
)
def test_invalid_manifest(section: str | None, key: str, value: object) -> None:
    manifest = manifest_data()
    container = manifest[section] if section else manifest
    container[key] = value
    with pytest.raises(ValidationError):
        BundleManifest.model_validate_json(json.dumps(manifest))


@pytest.mark.parametrize("missing", [True, False])
def test_startup_refuses_incomplete_or_corrupt_bundle(settings: Settings, missing: bool) -> None:
    directory = settings.predict.bundle_dir
    directory.mkdir(parents=True)
    manifest = manifest_data()
    weights = directory / "visual.safetensors"
    weights.write_bytes(b"unused")
    manifest["files"]["visual.safetensors"] = sha256(weights)
    if not missing:
        (directory / "head.npz").write_bytes(b"tampered")
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    message = "Missing bundle file" if missing else "SHA-256 mismatch"
    with pytest.raises(BundleError, match=message + r".*head\.npz"):
        create_app(settings, password="")


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("classes", ("remaja", "anak", "dewasa"), "classes in the order"),
        ("coef", np.zeros((2, 1024)), "coef must be finite floating-point values"),
        ("scaler_scale", np.zeros(1024), "scaler_scale must be positive"),
    ],
)
def test_startup_refuses_invalid_head(
    settings: Settings, name: str, value: object, message: str
) -> None:
    directory = settings.predict.bundle_dir
    directory.mkdir(parents=True)
    head = {
        "classes": ("anak", "remaja", "dewasa"),
        "coef": np.zeros((3, 1024)),
        "intercept": np.zeros(3),
        "scaler_mean": np.zeros(1024),
        "scaler_scale": np.ones(1024),
    }
    head[name] = value
    np.savez(directory / "head.npz", **head)
    (directory / "visual.safetensors").write_bytes(b"unused")
    manifest = manifest_data()
    manifest["files"] = {key: sha256(directory / key) for key in manifest["files"]}
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleError, match=message):
        create_app(settings, password="")


def test_direct_weight_load_matches_cpu_copy(tmp_path, monkeypatch, request) -> None:
    import timm
    import torch
    from safetensors.torch import load_file, save_file

    request.addfinalizer(partial(torch.set_num_threads, torch.get_num_threads()))
    torch.set_num_threads(1)
    create_small_model = partial(timm.create_model, embed_dim=64, depth=1, num_heads=4)
    monkeypatch.setattr(timm, "create_model", create_small_model)

    manifest = manifest_data()
    model_name = manifest["timm_model"]
    model_kwargs = manifest["create_kwargs"]
    weights = tmp_path / "visual.safetensors"
    random_model = create_small_model(model_name, pretrained=False, **model_kwargs)
    save_file(random_model.state_dict(), weights)
    reference = create_small_model(model_name, pretrained=False, **model_kwargs)
    reference.load_state_dict(load_file(weights), strict=True)
    reference.float().eval()
    embedder = build_embedder(
        PredictConfig(bundle_dir=tmp_path, threads=1),
        BundleManifest.model_validate_json(json.dumps(manifest)),
    )
    model = embedder.model
    assert not model.training
    assert {(p.device.type, p.dtype) for p in model.parameters()} == {("cpu", torch.float32)}
    torch.testing.assert_close(dict(model.named_buffers()), dict(reference.named_buffers()))

    image = Image.new("RGB", (32, 24), (53, 81, 194))
    expected = TorchEmbedder(reference, embedder.transform).embed([image])
    np.testing.assert_array_equal(embedder.embed([image]), expected)


def test_parity_with_trained_bundle() -> None:
    config = PROJECT_ROOT / "config.yaml"
    settings = load_settings(config if config.is_file() else PROJECT_ROOT / "config.example.yaml")
    if not settings.predict.bundle_dir.exists():
        pytest.skip("PE-Core B-16 bundle is unavailable")
    assert check_parity(settings)
