"""Compare all 20 frozen E5 parity rows with the app's predictions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import Settings, load_settings
from app.core.labels import AGE_GROUPS
from app.services.predict import InvalidImage, load_predictor, sha256


@dataclass(frozen=True)
class ParityRow:
    appid: int
    order_idx: int
    digest: str
    probabilities: tuple[float, ...]


def _find_screenshots(rows: list[ParityRow], images_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for row in rows:
        path = images_dir / str(row.appid) / f"{row.appid}_{row.order_idx}.jpg"
        if path.is_file() and sha256(path) == row.digest:
            found[row.digest] = path
    missing = {row.digest for row in rows} - found.keys()
    if missing:
        for path in images_dir.rglob("*"):
            if path.is_file():
                digest = sha256(path)
                if digest in missing:
                    found[digest] = path
                    missing.remove(digest)
                    if not missing:
                        break
    return found


def check_parity(settings: Settings) -> bool:
    config = settings.predict
    predictor = load_predictor(config, in_process=True)
    if predictor is None:
        raise ValueError(f"No bundle at {config.bundle_dir}")
    if "parity.csv" not in predictor.manifest.files:
        raise ValueError("The bundle has no parity files")

    with (config.bundle_dir / "parity.csv").open(newline="", encoding="utf-8") as source:
        rows = [
            ParityRow(
                int(row["appid"]),
                int(row["order_idx"]),
                row["sha256"],
                tuple(float(row[f"p_{group}"]) for group in AGE_GROUPS),
            )
            for row in csv.DictReader(source)
        ]
    reference = np.load(config.bundle_dir / "parity_embeddings.npy", allow_pickle=False)
    dimensions = predictor.manifest.create_kwargs.num_classes
    if (
        len(rows) != 20
        or not isinstance(reference, np.ndarray)
        or reference.shape != (20, dimensions)
        or reference.dtype.kind != "f"
    ):
        raise ValueError(
            f"Expected 20 parity rows and floating-point embeddings of shape (20, {dimensions})"
        )
    reference = reference.astype(np.float64, copy=False)
    refs = np.array([row.probabilities for row in rows])
    ref_norms = np.linalg.norm(reference, axis=1)
    if (
        not np.isfinite(reference).all()
        or not np.isfinite(ref_norms).all()
        or (ref_norms == 0).any()
        or not ((refs >= 0) & (refs <= 1)).all()
        or not np.allclose(refs.sum(axis=1), 1, rtol=0, atol=0.001)
    ):
        raise ValueError(
            "Parity embeddings must be finite and nonzero and probabilities must sum to one"
        )

    found = _find_screenshots(rows, settings.paths.images_dir)
    cosines: list[float] = []
    differences: list[float] = []
    matches = 0
    print("| App ID | Order | Cosine | App class | E5 class | Max probability difference |")
    print("| ---: | ---: | ---: | --- | --- | ---: |")
    for index, row in enumerate(rows):
        path = found.get(row.digest)
        if path is None:
            print(f"| {row.appid} | {row.order_idx} | missing screenshot | | | |")
            continue

        try:
            prediction = predictor.predict((path.read_bytes(),))
        except InvalidImage:
            print(f"| {row.appid} | {row.order_idx} | unreadable screenshot | | | |")
            continue
        embedding = prediction.embeddings[0].astype(np.float64, copy=False)
        norm = float(np.linalg.norm(embedding)) * float(ref_norms[index])
        cosine = float(embedding @ reference[index]) / norm if norm else float("-inf")
        probabilities = prediction.probabilities[0]
        reference_probs = refs[index]
        expected_class = AGE_GROUPS[int(reference_probs.argmax())]
        actual_class = AGE_GROUPS[int(probabilities.argmax())]
        difference = float(np.max(np.abs(probabilities - reference_probs)))
        cosines.append(cosine)
        differences.append(difference)
        matches += actual_class == expected_class
        print(
            f"| {row.appid} | {row.order_idx} | {cosine:.8f} | {actual_class} | "
            f"{expected_class} | {difference:.8f} |"
        )

    worst_cosine = min(cosines, default=float("nan"))
    largest_difference = max(differences, default=float("nan"))
    print(
        f"Lowest cosine {worst_cosine:.8f}, class matches {matches}/20, "
        f"largest probability difference {largest_difference:.8f}"
    )
    return (
        matches == 20
        and all(cosine >= 0.9999 for cosine in cosines)
        and all(difference <= 0.001 for difference in differences)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        passed = check_parity(load_settings(args.config))
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Parity check failed: {exc}\n")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
