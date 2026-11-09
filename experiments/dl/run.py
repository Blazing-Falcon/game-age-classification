"""Run resumable T2, T3 and T4 units, or measure one epoch per phase."""
import argparse
from copy import deepcopy
import json
import shutil
import traceback

import pandas as pd

from dl.common import CONFIGS, RESULTS_DL, RUNS, SEED, TARGET_COL, atomic_to_csv
from dl.train import AUGMENTATION, train_unit, unit_dir

LR_GRID = {"mobilenet_v3_large": [1e-4, 3e-4], "resnet50": [1e-4, 3e-4],
           "vgg16": [3e-5, 1e-4]}
TIMING_COLUMNS = ["arm", "backbone", "config_index", "lr", "phase", "train_seconds",
                  "val_seconds", "peak_mem_gb", "micro_batch", "accum"]
TIMING_KEYS = TIMING_COLUMNS[:5]


def t2_configs(target_col) -> list[dict]:
    return [{"arm": "t2", "backbone": "stock", "width_mult": 1, "dropout": 0.3,
             "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 40,
             "patience": 8, "warmup_epochs": 2, "phase1_epochs": 0, "phase1_lr": None,
             "seed": SEED, "target_col": target_col, "augmentation": deepcopy(AUGMENTATION),
             "subset": None}]


def t3_configs(target_col) -> list[dict]:
    search = json.loads((CONFIGS / "t3_search.json").read_text(encoding="utf-8"))
    return [{**t2_configs(target_col)[0], **cfg, "arm": "t3"} for cfg in search["configs"]]


def t4_configs(backbone, target_col) -> list[dict]:
    return [{"arm": "t4", "backbone": backbone, "lr": lr, "weight_decay": 1e-4,
             "batch_size": 32, "max_epochs": 25, "patience": 5, "warmup_epochs": 0,
             "phase1_epochs": 3, "phase1_lr": 1e-3, "dropout": 0.2, "seed": SEED,
             "target_col": target_col, "augmentation": deepcopy(AUGMENTATION), "subset": None}
            for lr in LR_GRID[backbone]]


def arm_configs(arm, backbone, target_col) -> list[dict]:
    if arm == "t2":
        return t2_configs(target_col)
    if arm == "t3":
        return t3_configs(target_col)
    if arm == "t4":
        return t4_configs(backbone, target_col)
    raise ValueError(f"unknown arm: {arm}")


def time_config(cfg, index, runtime):
    scratch = deepcopy(cfg)
    scratch.update(timing=True, max_epochs=1)
    if cfg["arm"] == "t4":
        scratch["phase1_epochs"] = 1
    directory = unit_dir(scratch, 0)
    try:
        epochs = train_unit(scratch, 0, runtime)
        rows = [{"arm": cfg["arm"], "backbone": cfg["backbone"],
                 "config_index": index, "lr": cfg["lr"],
                 **{key: epoch[key] for key in TIMING_COLUMNS[4:]}} for epoch in epochs]
        path = RESULTS_DL / "timing.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=TIMING_COLUMNS)
        combined = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if len(old) else pd.DataFrame(rows)
        atomic_to_csv(combined.drop_duplicates(TIMING_KEYS, keep="last")[TIMING_COLUMNS], path)
        print(f"wrote {len(rows)} timing rows to {path}", flush=True)
    finally:
        # Only remove this scratch unit and its empty ancestors inside the timing root.
        root = (RUNS / "_timing").resolve()
        resolved = directory.resolve()
        if not resolved.is_relative_to(root) or resolved == root:
            raise ValueError(f"invalid timing directory: {resolved}")
        if resolved.exists():
            shutil.rmtree(resolved)
        parent = resolved.parent
        while parent.is_relative_to(root):
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
            else:
                break
            parent = parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=["t2", "t3", "t4"])
    parser.add_argument("--backbone")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--configs", nargs="+", type=int)
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--time-epoch", action="store_true")
    args = parser.parse_args()
    if args.arm == "t4" and args.backbone not in LR_GRID:
        parser.error("T4 requires --backbone " + ", ".join(LR_GRID))
    if args.arm != "t4" and args.backbone not in (None, "stock"):
        parser.error("T2 and T3 use backbone stock")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    configs = arm_configs(args.arm, args.backbone, args.target_col)
    indices = list(dict.fromkeys(args.configs)) if args.configs is not None else list(range(len(configs)))
    if any(index < 0 or index >= len(configs) for index in indices):
        parser.error(f"--configs indices must be between 0 and {len(configs) - 1}")
    failed = False
    runtime = {"num_workers": args.num_workers}
    for fold in ([0] if args.time_epoch else dict.fromkeys(args.folds)):
        for index in indices:
            try:
                print(f"{args.arm} {configs[index]['backbone']} config {index} fold {fold}", flush=True)
                if args.time_epoch:
                    time_config(configs[index], index, runtime)
                else:
                    train_unit(configs[index], fold, runtime)
            except Exception:
                traceback.print_exc()
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
