"""Benchmark the app prediction pipeline on local screenshots."""

from __future__ import annotations

import argparse
import resource
from pathlib import Path
from statistics import median
from time import perf_counter

from app.config import Settings, load_settings
from app.services.predict import load_predictor


def benchmark(settings: Settings) -> None:
    if not settings.predict.bundle_dir.exists():
        raise SystemExit(f"No bundle at {settings.predict.bundle_dir}")

    paths = sorted(settings.paths.images_dir.glob("*/*.jpg"))[:10]
    if len(paths) != 10:
        raise SystemExit(f"Need at least 10 JPEG screenshots under {settings.paths.images_dir}")
    screenshots = [path.read_bytes() for path in paths]

    timings: dict[int, list[str]] = {1: [], 5: [], 10: []}
    validations: list[str] = []
    cold_starts: list[str] = []
    for threads in (6, 10, 12):
        config = settings.predict.model_copy(update={"threads": threads})
        started = perf_counter()
        predictor = load_predictor(config)
        if predictor is None:
            raise SystemExit(f"No bundle at {config.bundle_dir}")
        validations.append(f"{perf_counter() - started:.2f}")
        try:
            cold_starts.append(f"{predictor.predict(screenshots[:1]).seconds:.2f}")
            for count, cells in timings.items():
                durations = [predictor.predict(screenshots[:count]).seconds for _ in range(5)]
                cells.append(f"{median(durations) / count:.4f}")
        finally:
            predictor.close()
    web_peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    worker_peak_mib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024

    print("| Measure | 6 threads | 10 threads | 12 threads | Overall |")
    print("| --- | ---: | ---: | ---: | ---: |")
    print("| Bundle validation (s) | " + " | ".join(validations) + " | |")
    print("| Cold first prediction (s) | " + " | ".join(cold_starts) + " | |")
    for count, cells in timings.items():
        print(f"| Warm, {count} screenshot(s) (s/image) | " + " | ".join(cells) + " | |")
    print(f"| Parent peak RSS (MiB) | | | | {web_peak_mib:.1f} |")
    print(f"| Worker peak RSS (MiB) | | | | {worker_peak_mib:.1f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    benchmark(load_settings(args.config))


if __name__ == "__main__":
    main()
