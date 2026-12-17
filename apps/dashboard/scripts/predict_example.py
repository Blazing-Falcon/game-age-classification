"""Write the Dashboard example from the PE-Core B-16 bundle and frozen test screenshots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from app.config import PROJECT_ROOT, Settings, load_settings
from app.core.labels import AGE_GROUPS
from app.core.predict import FloatArray
from app.services.predict import load_in_process

APPID = 1252330
BUNDLE = "pe_core_b16"


def write_example(settings: Settings, path: Path) -> None:
    directory = next(path for path in settings.predict.bundles if path.name == BUNDLE)
    predictor = load_in_process(settings.predict, directory)

    snapshot = PROJECT_ROOT / "research/dataset_v3/images_v3.csv"
    with snapshot.open(newline="", encoding="utf-8") as source:
        rows = {
            int(row["order_idx"]): int(row["image_id"])
            for row in csv.DictReader(source)
            if int(row["appid"]) == APPID
        }
    orders = range(5)
    prediction = predictor.predict(
        (settings.paths.images_dir / str(APPID) / f"{APPID}_{index}.jpg").read_bytes()
        for index in orders
    )

    def named(probabilities: FloatArray) -> dict[str, float]:
        return dict(zip(AGE_GROUPS, map(float, probabilities), strict=True))

    example = {
        "appid": APPID,
        "image_ids": [rows[index] for index in orders],
        "model": predictor.manifest.name,
        "bundle_sha256": predictor.manifest.files[predictor.manifest.weights],
        "per_image": [named(row) for row in prediction.probabilities],
        "mean": named(prediction.mean),
        "group": prediction.group,
    }
    path.write_text(json.dumps(example, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "research/predict_example.json"
    )
    args = parser.parse_args()
    write_example(load_settings(args.config), args.output)


if __name__ == "__main__":
    main()
