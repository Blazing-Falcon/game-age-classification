"""Compare the 20 frozen parity rows of every bundle with the app's predictions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import Settings, load_settings
from app.core.labels import AGE_GROUPS
from app.core.predict import FloatArray
from app.services.predict import (
    Bundle,
    EmbeddingHeadManifest,
    InvalidImage,
    load_in_process,
    sha256,
)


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


def _reference_embeddings(bundle: Bundle, rows: int) -> FloatArray | None:
    if not isinstance(bundle.manifest, EmbeddingHeadManifest):
        return None
    reference = np.load(bundle.directory / "parity_embeddings.npy", allow_pickle=False)
    shape = (rows, bundle.manifest.create_kwargs.num_classes)
    if reference.shape != shape or reference.dtype.kind != "f":
        raise ValueError(f"Expected floating-point parity embeddings of shape {shape}")
    reference = reference.astype(np.float64, copy=False)
    norms = np.linalg.norm(reference, axis=1, keepdims=True)
    if not np.isfinite(reference).all() or (norms == 0).any():
        raise ValueError("Parity embeddings must be finite and nonzero")
    return reference / norms


def check_parity(settings: Settings, directory: Path) -> bool:
    predictor = load_in_process(settings.predict, directory)
    if "parity.csv" not in predictor.manifest.files:
        raise ValueError("The bundle has no parity files")

    with (directory / "parity.csv").open(newline="", encoding="utf-8") as source:
        rows = [
            ParityRow(
                int(row["appid"]),
                int(row["order_idx"]),
                row["sha256"],
                tuple(float(row[f"p_{group}"]) for group in AGE_GROUPS),
            )
            for row in csv.DictReader(source)
        ]
    refs = np.array([row.probabilities for row in rows])
    if (
        len(rows) != 20
        or not ((refs >= 0) & (refs <= 1)).all()
        or not np.allclose(refs.sum(axis=1), 1, rtol=0, atol=0.001)
    ):
        raise ValueError("Expected 20 parity rows with probabilities that sum to one")
    reference = _reference_embeddings(predictor.bundle, len(rows))

    found = _find_screenshots(rows, settings.paths.images_dir)
    cosines: list[float] = []
    differences: list[float] = []
    matches = 0
    print(f"{predictor.manifest.name}")
    print("| App ID | Order | Cosine | App class | Reference class | Max probability difference |")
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
        shown_cosine = ""
        if reference is not None:
            embedding = prediction.embeddings[0].astype(np.float64, copy=False)
            cosines.append(float(embedding @ reference[index] / np.linalg.norm(embedding)))
            shown_cosine = f"{cosines[-1]:.8f}"
        probabilities = prediction.probabilities[0]
        expected_class = AGE_GROUPS[int(refs[index].argmax())]
        actual_class = AGE_GROUPS[int(probabilities.argmax())]
        differences.append(float(np.max(np.abs(probabilities - refs[index]))))
        matches += actual_class == expected_class
        print(
            f"| {row.appid} | {row.order_idx} | {shown_cosine} | {actual_class} | "
            f"{expected_class} | {differences[-1]:.8f} |"
        )

    if cosines:
        print(f"Lowest cosine {min(cosines):.8f}")
    print(
        f"Class matches {matches}/20, "
        f"largest probability difference {max(differences, default=float('nan')):.8f}"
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
        settings = load_settings(args.config)
        bundles = [path for path in settings.predict.bundles if path.exists()]
        if not bundles:
            raise ValueError("No bundle is available")
        passed = all([check_parity(settings, path) for path in bundles])
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Parity check failed: {exc}\n")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
