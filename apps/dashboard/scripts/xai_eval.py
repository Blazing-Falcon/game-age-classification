"""Check that the Grad-CAM and LIME maps are faithful to the served models.

Screenshots come from games that no served model was trained on. No label is read: every map
explains the class that the model predicts. Finished screenshots are cached under data/xai/, so an
interrupted run continues where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from app.config import PROJECT_ROOT, LimeConfig, Settings, load_settings
from app.core.faithfulness import (
    block_noise,
    curve_area,
    delete_pixels,
    deletion_order,
    spearman,
)
from app.core.labels import AGE_GROUPS
from app.services.explain import explain, gradcam_maps, lime_result
from app.services.predict import Predictor, decode_image, load_in_process, sha256
from app.services.predict_worker import TorchModel

LOG = logging.getLogger("xai_eval")
FRACTIONS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
TEST_FRACTION = 0.2
RANDOM_MASKS = 5
RANDOM_BLOCK = 16
SEED = 20261217
MINIMUM_SCREENSHOTS = 100
RANDOMIZED_SCREENSHOTS = 20
TIMED_SCREENSHOTS = 3
TIMED_SAMPLES = (100, 300, 1000)
INSPECTED_SCREENSHOTS = 10
METHODS = ("gradcam", "lime")
BATCH = 10


@dataclass(frozen=True)
class Shot:
    image_id: int
    appid: int
    order: int

    def read(self, settings: Settings) -> bytes:
        folder = settings.paths.images_dir / str(self.appid)
        return (folder / f"{self.appid}_{self.order}.jpg").read_bytes()


def select_shots(train_splits: set[str]) -> tuple[list[Shot], str]:
    """First five screenshots of the validation games of H that E5 also held out."""

    def rows(name: str) -> list[dict[str, str]]:
        with (PROJECT_ROOT / "research" / name).open(newline="", encoding="utf-8") as source:
            return list(csv.DictReader(source))

    images = rows("dataset_v3/images_v3.csv")
    validation = {row["appid"] for row in rows("splits/holdout_split.csv") if row["role"] == "val"}
    e5_test = {row["appid"] for row in images if row["exp1_split"] == "test"}

    def first_five(games: set[str]) -> list[Shot]:
        return [
            Shot(int(row["image_id"]), int(row["appid"]), int(row["order_idx"]))
            for row in images
            if row["appid"] in games and int(row["order_idx"]) < 5
        ]

    shots = first_five(validation & e5_test if "e5" in train_splits else validation)
    if len(shots) >= MINIMUM_SCREENSHOTS:
        return shots, "holdout_val_and_e5_test" if "e5" in train_splits else "holdout_val"
    return first_five(validation), "holdout_val"


def class_probability(model: TorchModel, frames: list[np.ndarray], target: int) -> np.ndarray:
    return np.concatenate(
        [
            model.probabilities(np.stack(frames[start : start + BATCH]))[:, target]
            for start in range(0, len(frames), BATCH)
        ]
    )


def evaluate_shot(
    model: TorchModel, shot: Shot, image: Image.Image, config: LimeConfig
) -> dict[str, Any]:
    frame = model.read(image)
    window = model.window(image.size)
    # Padding is not part of the screenshot, so it is neither ranked nor painted.
    seen = slice(max(window.left, 0), min(window.left + window.width, frame.shape[1]))
    inside = frame[:, seen]
    color = inside.reshape(-1, 3).mean(axis=0)
    probabilities = model.probabilities(frame[None])[0]
    target = int(probabilities.argmax())

    started = perf_counter()
    gradcam = gradcam_maps(model, frame)[target][:, seen]
    gradcam_seconds = perf_counter() - started
    started = perf_counter()
    lime = lime_result(model, frame, config).map(target)[:, seen]
    lime_seconds = perf_counter() - started

    rng = np.random.default_rng((SEED, shot.image_id))
    shape = inside.shape[:2]
    ties = block_noise(shape, RANDOM_BLOCK, rng)
    orders = {
        "gradcam": deletion_order(gradcam, ties),
        "gradcam_inverted": deletion_order(-gradcam, ties),
        "lime": deletion_order(lime, ties),
        "lime_inverted": deletion_order(-lime, ties),
    }
    for index in range(RANDOM_MASKS):
        orders[f"random_{index}"] = deletion_order(block_noise(shape, RANDOM_BLOCK, rng), ties)
        orders[f"random_pixels_{index}"] = rng.permutation(shape[0] * shape[1])

    frames = []
    for order in orders.values():
        for fraction in FRACTIONS[1:]:
            changed = frame.copy()
            changed[:, seen] = delete_pixels(inside, order, fraction, color)
            frames.append(changed)
    values = class_probability(model, frames, target).reshape(len(orders), -1)
    curves = {
        name: [float(probabilities[target]), *map(float, row)]
        for name, row in zip(orders, values, strict=True)
    }
    for name in ("random", "random_pixels"):
        parts = [curves.pop(f"{name}_{index}") for index in range(RANDOM_MASKS)]
        curves[name] = np.mean(parts, axis=0).tolist()
    return {
        "image_id": shot.image_id,
        "appid": shot.appid,
        "predicted": AGE_GROUPS[target],
        "curves": curves,
        "agreement": spearman(gradcam, lime),
        "seconds": {"gradcam": gradcam_seconds, "lime": lime_seconds},
    }


def randomize(predictor: Predictor) -> None:
    """Re-initialize the last block and the head in place."""
    import torch

    torch.manual_seed(SEED)
    net = predictor.model.net
    if predictor.bundle.head:
        block = net.trunk.blocks[-1]
        with torch.no_grad():
            net.coef.normal_(0, float(net.coef.std()))
            net.intercept.normal_(0, float(net.intercept.std()))
    else:
        block = net.base[-1][-1]
        net.head[-1].reset_parameters()
    for module in block.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()


def randomization_check(
    settings: Settings, directory: Path, shots: list[Shot], config: LimeConfig
) -> dict[str, list[float | None]]:
    trained = load_in_process(settings.predict, directory).model
    other = load_in_process(settings.predict, directory)
    randomize(other)
    result: dict[str, list[float | None]] = {method: [] for method in METHODS}
    for shot in shots:
        image = decode_image(shot.read(settings), settings.predict.max_image_pixels)
        frame = trained.read(image)
        window = trained.window(image.size)
        seen = slice(max(window.left, 0), min(window.left + window.width, frame.shape[1]))
        target = int(trained.probabilities(frame[None]).argmax())
        maps = [
            (gradcam_maps(model, frame)[target], lime_result(model, frame, config).map(target))
            for model in (trained, other.model)
        ]
        for index, method in enumerate(METHODS):
            result[method].append(spearman(maps[0][index][:, seen], maps[1][index][:, seen]))
    return result


def time_lime(model: TorchModel, images: list[Image.Image], config: LimeConfig) -> dict[str, float]:
    seconds = {}
    for samples in TIMED_SAMPLES:
        runs = []
        for image in images:
            started = perf_counter()
            changed = config.model_copy(update={"num_samples": samples})
            lime_result(model, model.read(image), changed)
            runs.append(perf_counter() - started)
        seconds[str(samples)] = float(np.median(runs))
    return seconds


def write_inspection(model: TorchModel, image: Image.Image, path: Path) -> None:
    """Local check sheet: one row per method, one column per age group."""
    sheets = []
    for method in METHODS:
        for overlay in explain(model, image, method).overlays:
            layer = Image.open(io.BytesIO(overlay))
            pixels = np.array(layer)
            pixels[..., 3] = pixels[..., 3] // 2
            base = image.resize(layer.size).convert("RGBA")
            sheets.append(Image.alpha_composite(base, Image.fromarray(pixels)).convert("RGB"))
    width, height = sheets[0].size
    sheet = Image.new("RGB", (3 * width, 2 * height))
    for index, part in enumerate(sheets):
        sheet.paste(part, (index % 3 * width, index // 3 * height))
    sheet.save(path)


def quartiles(values: list[float | None]) -> dict[str, float | int]:
    known = [value for value in values if value is not None]
    low, middle, high = np.percentile(known, (25, 50, 75))
    return {"median": float(middle), "q1": float(low), "q3": float(high), "n": len(known)}


def summarize(
    rows: list[dict[str, Any]],
    randomized: dict[str, list[float | None]],
    lime_seconds: dict[str, float],
) -> dict[str, Any]:
    from scipy.stats import wilcoxon

    curves = {name: np.array([row["curves"][name] for row in rows]) for name in rows[0]["curves"]}
    at = FRACTIONS.index(TEST_FRACTION)
    drops = {name: values[:, 0] - values[:, at] for name, values in curves.items()}
    methods = {}
    for method in METHODS:
        comparison = {}
        for baseline in ("random", "random_pixels"):
            difference = drops[method] - drops[baseline]
            comparison[baseline] = {
                "p": float(wilcoxon(difference).pvalue),
                "share_larger": float((difference > 0).mean()),
            }
        methods[method] = {
            "versus": comparison,
            "randomization": quartiles(randomized[method]),
        }
    methods["gradcam"]["seconds"] = float(np.median([row["seconds"]["gradcam"] for row in rows]))
    methods["lime"]["seconds"] = lime_seconds
    return {
        "curves": {name: values.mean(axis=0).tolist() for name, values in curves.items()},
        "area": {name: float(curve_area(FRACTIONS, v).mean()) for name, v in curves.items()},
        "drop": {name: float(values.mean()) for name, values in drops.items()},
        "methods": methods,
        "agreement": quartiles([row["agreement"] for row in rows]),
        "predicted": {
            group: sum(row["predicted"] == group for row in rows) for group in AGE_GROUPS
        },
    }


def cached(path: Path, compute: Any) -> Any:
    if not path.is_file():
        value = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(value), encoding="utf-8")
        partial.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(settings: Settings, work: Path, limit: int | None) -> dict[str, Any]:
    config = settings.predict.lime
    directories = [path for path in settings.predict.bundles if path.exists()]
    manifests = {path: load_in_process(settings.predict, path).manifest for path in directories}
    shots, selection = select_shots({manifest.train_split for manifest in manifests.values()})
    shots = shots[:limit]
    LOG.info("%d screenshots of %d games", len(shots), len({shot.appid for shot in shots}))
    picks = np.random.default_rng(SEED).permutation(len(shots))
    chosen = [shots[index] for index in picks[:RANDOMIZED_SCREENSHOTS]]

    models = []
    for directory, manifest in manifests.items():
        digest = manifest.files[manifest.weights][:12]
        lime_key = "-".join(str(value) for value in config.model_dump(exclude={"top_k"}).values())
        cache = work / "cache" / f"{directory.name}-{digest}-{lime_key}"
        model = load_in_process(settings.predict, directory).model

        def image(shot: Shot) -> Image.Image:
            return decode_image(shot.read(settings), settings.predict.max_image_pixels)

        rows = []
        for index, shot in enumerate(shots, 1):
            rows.append(
                cached(
                    cache / f"{shot.image_id}.json",
                    lambda m=model, s=shot: evaluate_shot(m, s, image(s), config),
                )
            )
            LOG.info("%s: %d of %d screenshots", directory.name, index, len(shots))
        for shot in chosen[:INSPECTED_SCREENSHOTS]:
            path = work / "overlays" / f"{directory.name}_{shot.image_id}.png"
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                write_inspection(model, image(shot), path)
        seconds = cached(
            cache / "lime_seconds.json",
            lambda m=model: time_lime(m, [image(s) for s in chosen[:TIMED_SCREENSHOTS]], config),
        )
        del model
        LOG.info("%s: randomization check", directory.name)
        randomized = cached(
            cache / "randomization.json",
            lambda d=directory: randomization_check(settings, d, chosen, config),
        )
        models.append(
            {
                "key": directory.name,
                "name": manifest.name,
                "bundle_sha256": manifest.files[manifest.weights],
                **summarize(rows, randomized, seconds),
            }
        )
    return {
        "selection": selection,
        "screenshots": len(shots),
        "games": len({shot.appid for shot in shots}),
        "image_ids": [shot.image_id for shot in shots],
        "fractions": list(FRACTIONS),
        "test_fraction": TEST_FRACTION,
        "random_masks": RANDOM_MASKS,
        "random_block": RANDOM_BLOCK,
        "seed": SEED,
        "lime": config.model_dump(),
        "models": models,
    }


def add_to_manifest(result: Path) -> None:
    """List the result in the research manifest with the commit that produced it."""
    manifest_file = PROJECT_ROOT / "research/MANIFEST.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    name = result.relative_to(PROJECT_ROOT / "research").as_posix()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
    ).strip()
    entry = {
        "path": name,
        "source_path": "scripts/xai_eval.py",
        "commit": commit,
        "sha256": sha256(result),
    }
    files = [item for item in manifest["files"] if item["path"] != name]
    manifest["files"] = sorted([*files, entry], key=lambda item: item["path"])
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int, help="use only the first screenshots, for a trial run")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "research/xai/results.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = evaluate(load_settings(args.config), PROJECT_ROOT / "data/xai", args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    if args.output.resolve().is_relative_to(PROJECT_ROOT / "research"):
        add_to_manifest(args.output.resolve())


if __name__ == "__main__":
    main()
