"""Benchmark prediction, model switching and explanations on local screenshots."""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

from app.config import Settings, load_settings
from app.services.predict import ModelWorker, Predictor, load_predictors

SINGLE_RUNS = 20


def benchmark(settings: Settings) -> None:
    paths = sorted(settings.paths.images_dir.glob("*/*.jpg"))[:SINGLE_RUNS]
    if len(paths) != SINGLE_RUNS:
        raise SystemExit(f"Need {SINGLE_RUNS} JPEG screenshots under {settings.paths.images_dir}")
    screenshots = [path.read_bytes() for path in paths]

    predictors = load_predictors(settings.predict)
    if not predictors:
        raise SystemExit(f"No bundle at {', '.join(map(str, settings.predict.bundles))}")
    rows: list[tuple[str, str]] = []

    def timed(action: Callable[[], object]) -> float:
        started = perf_counter()
        action()
        return perf_counter() - started

    worker = next(iter(predictors.values()))
    try:
        for key, predictor in predictors.items():
            predictor.close()
            cold = timed(lambda p=predictor: p.predict(screenshots[:1]))
            single = [timed(lambda p=predictor, s=s: p.predict([s])) for s in screenshots]
            batch = [timed(lambda p=predictor: p.predict(screenshots[:10])) for _ in range(5)]
            rows += [
                (f"{key}: cold first prediction (s)", f"{cold:.2f}"),
                (f"{key}: one screenshot, median of {SINGLE_RUNS} (s)", f"{median(single):.3f}"),
                (f"{key}: 10 screenshots, median of 5 (s/image)", f"{median(batch) / 10:.3f}"),
                (f"{key}: worker peak RSS after predictions (MiB)", f"{_peak_mib(predictor):.0f}"),
            ]
            for method in ("gradcam", "lime"):
                seconds = timed(lambda p=predictor, m=method: p.explain(screenshots[0], m))
                rows.append((f"{key}: first {method} explanation (s)", f"{seconds:.2f}"))
            rows.append(
                (f"{key}: worker peak RSS after explanations (MiB)", f"{_peak_mib(predictor):.0f}")
            )
        for key, predictor in predictors.items():
            seconds = timed(lambda p=predictor: p.predict(screenshots[:1]))
            rows.append((f"switch to {key} and predict (s)", f"{seconds:.2f}"))
    finally:
        worker.close()

    print("| Measure | Value |")
    print("| --- | ---: |")
    for name, value in rows:
        print(f"| {name} | {value} |")


def _peak_mib(predictor: Predictor) -> float:
    worker = predictor.model
    assert isinstance(worker, ModelWorker) and worker.pid is not None
    status = Path(f"/proc/{worker.pid}/status").read_text(encoding="ascii")
    return int(re.search(r"VmHWM:\s+(\d+) kB", status)[1]) / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    benchmark(load_settings(args.config))


if __name__ == "__main__":
    main()
