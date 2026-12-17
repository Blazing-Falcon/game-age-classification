"""Deletion masks, map statistics, the evaluation sample and the published results."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from app.config import PROJECT_ROOT
from app.core.faithfulness import (
    block_noise,
    curve_area,
    delete_pixels,
    deletion_order,
    spearman,
)
from scripts.xai_eval import select_shots, summarize

RESEARCH = PROJECT_ROOT / "research"


def test_deletion_removes_the_highest_scores_first() -> None:
    scores = np.array([[0.1, 0.9], [0.5, 0.5]])
    ties = np.array([[0.0, 0.0], [0.2, 0.7]])
    order = deletion_order(scores, ties)
    assert order.tolist() == [1, 3, 2, 0]

    frame = np.full((2, 2, 3), 10, dtype=np.uint8)
    half = delete_pixels(frame, order, 0.5, np.array([200.4, 0.0, 99.6]))
    assert half[0, 1].tolist() == half[1, 1].tolist() == [200, 0, 100]
    assert (half[0, 0] == 10).all() and (half[1, 0] == 10).all()
    assert (frame == 10).all()


def test_block_noise_keeps_blocks_and_crops_to_the_shape() -> None:
    noise = block_noise((20, 35), 16, np.random.default_rng(0))
    assert noise.shape == (20, 35)
    assert len(np.unique(noise)) == 6
    assert (noise[:16, :16] == noise[0, 0]).all()


def test_map_statistics() -> None:
    assert curve_area((0, 0.1, 0.5), np.array([1.0, 1.0, 0.0])) == pytest.approx(0.6)
    ramp = np.arange(12.0).reshape(3, 4)
    assert spearman(ramp, ramp**3) == pytest.approx(1)
    assert spearman(ramp, -ramp) == pytest.approx(-1)
    assert spearman(ramp, np.zeros_like(ramp)) is None


def test_summary_compares_each_map_with_random_masks() -> None:
    def row(step: float) -> dict:
        falling = [0.9, 0.7, 0.6, 0.4 - step, 0.3, 0.2]
        flat = [0.9, 0.9, 0.9, 0.8, 0.8, 0.8]
        rising = [0.9, 0.9, 0.9, 0.81 + step, 0.9, 0.9]
        names = ("gradcam_inverted", "lime_inverted", "random", "random_pixels")
        return {
            "predicted": "remaja",
            "curves": {"gradcam": falling, "lime": rising, **dict.fromkeys(names, flat)},
            "agreement": step,
            "seconds": {"gradcam": 1.0, "lime": 2.0},
        }

    correlations = {"gradcam": [0.1, None, 0.3], "lime": [0.2]}
    summary = summarize([row(i / 100) for i in range(10)], correlations, {"300": 2.0})
    assert summary["drop"]["gradcam"] == pytest.approx(0.545)
    assert summary["drop"]["random"] == pytest.approx(0.1)
    gradcam = summary["methods"]["gradcam"]
    assert gradcam["versus"]["random"]["p"] < 0.01
    assert gradcam["versus"]["random"]["share_larger"] == 1
    assert gradcam["randomization"]["n"] == 2
    assert gradcam["randomization"]["median"] == pytest.approx(0.2)
    assert summary["methods"]["lime"]["versus"]["random"]["share_larger"] == 0


def test_evaluation_games_were_never_trained_on() -> None:
    def rows(name: str) -> list[dict[str, str]]:
        with (RESEARCH / name).open(newline="", encoding="utf-8") as source:
            return list(csv.DictReader(source))

    shots, selection = select_shots({"e5", "holdout"})
    assert selection == "holdout_val_and_e5_test"
    games = {str(shot.appid) for shot in shots}
    assert (len(shots), len(games)) == (145, 29)
    e5_train = {
        row["appid"] for row in rows("dataset_v3/images_v3.csv") if row["exp1_split"] == "train"
    }
    h_train = {row["appid"] for row in rows("splits/holdout_split.csv") if row["role"] == "train"}
    assert games.isdisjoint(e5_train | h_train)

    results = json.loads((RESEARCH / "xai/results.json").read_bytes())
    assert results["image_ids"] == [shot.image_id for shot in shots]
