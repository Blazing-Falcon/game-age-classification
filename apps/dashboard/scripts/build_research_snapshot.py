"""Rebuild the M2 snapshot from the pinned local checkout."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "Blazing-Falcon/game-age-prediction"
BRANCH = "exp-holdout"
COMMIT = "98ee986a952632e31f20912e7b764619b4c12a1a"
SCREENSHOT_FIGURES = {"augmentasi_contoh.png", "keluaran_filter.png"}

SOURCE_PATTERNS = (
    "dataset_v2/games_v2.csv",
    "dataset_v3/images_v3.csv",
    "splits/holdout_split.csv",
    "results/cv/main__linear_svc.folds.csv",
    "results/cv/main__linear_svc.preds.csv",
    "results/cv/main__svc_rbf.folds.csv",
    "results/cv/main__svc_rbf.preds.csv",
    *(
        f"results/augment/cv/{arm}__{model}.{kind}.csv"
        for arm in ("aug", "dup")
        for model in ("linear_svc", "svc_rbf")
        for kind in ("folds", "preds")
    ),
    "results/augment/gate.json",
    "results/dl/fold_scores.csv",
    "results/dl/experiments.csv",
    "results/dl/confusion_*.csv",
    "results/dl/runs/t2/*/*/fold*/done.json",
    "results/dl/runs/t2/*/*/fold*/log.csv",
    "results/dl/runs/t3/stock/*/fold*/done.json",
    "results/dl/runs/t3/stock/*/fold*/log.csv",
    "results/dl/runs/t4/*/*/fold*/done.json",
    "results/dl/runs/t4/*/*/fold*/log.csv",
    "results/dl/gate.json",
    "results/dl/test/metrics.json",
    "results/dl/test/preds.csv",
    "results/test_all_images_predictions*.csv",
    "results/holdout/split_counts.csv",
    "results/holdout/test_summary.csv",
    "results/holdout/runs/*.json",
    "results/holdout/test_preds/*.csv",
    "results/holdout/bootstrap_diffs.csv",
    "results/holdout/dl_units/**/config.json",
    "results/holdout/dl_units/**/done.json",
    "results/holdout/dl_units/**/log.csv",
    "results/holdout/head_c_choices.csv",
    "results/holdout/aug_params.csv",
    "reports/figures_dl/*.png",
    "reports/figures_holdout/**/*.png",
)


def build() -> None:
    source = ROOT / ".agent/research_src"
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=source, text=True
    ).strip()
    if head != COMMIT or branch not in ("", BRANCH):
        raise SystemExit(f"{source} must be at {BRANCH} {COMMIT}, found {branch} {head}")

    paths: set[Path] = set()
    for pattern in SOURCE_PATTERNS:
        matches = list(source.glob(pattern))
        if not matches:
            raise SystemExit(f"Missing research source: {pattern}")
        paths.update(matches)

    references = ROOT / "reference/dashboard_app/report_figures"
    report_figures = sorted(references.glob("*.png"))
    if not SCREENSHOT_FIGURES.issubset(path.name for path in report_figures):
        raise SystemExit(f"Missing screenshot figures in {references}")

    destination = ROOT / "research"
    entries = []
    copies = [
        (path, path.relative_to(source), path.relative_to(source), COMMIT) for path in sorted(paths)
    ]
    copies.extend(
        (path, Path("figures/report") / path.name, path.relative_to(ROOT), None)
        for path in report_figures
        if path.name not in SCREENSHOT_FIGURES
    )
    for path, relative, source_path, commit in copies:
        output = destination / relative
        output.parent.mkdir(parents=True, exist_ok=True)
        data = path.read_bytes()
        output.write_bytes(data)
        entries.append(
            {
                "path": relative.as_posix(),
                "source_path": source_path.as_posix(),
                "commit": commit,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    local = ROOT / "data/research/figures"
    local.mkdir(parents=True, exist_ok=True)
    for name in sorted(SCREENSHOT_FIGURES):
        shutil.copyfile(references / name, local / name)

    manifest = {
        "repository": REPOSITORY,
        "branch": BRANCH,
        "commit": COMMIT,
        "files": sorted(entries, key=lambda entry: entry["path"]),
    }
    (destination / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Copied {len(entries)} snapshot files to {destination}")


if __name__ == "__main__":
    build()
