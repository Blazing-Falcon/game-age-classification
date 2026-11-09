"""Report completed, partial and pending T2 to T4 run units."""
import argparse
import json

import pandas as pd

from dl.common import RESULTS_DL, RUNS, TARGET_COL
from dl.run import LR_GRID, arm_configs
from dl.train import unit_dir


def timing_minutes(timing, cfg, index):
    if timing.empty:
        return None
    rows = timing.loc[(timing.arm == cfg["arm"]) & (timing.backbone == cfg["backbone"])
                      & (timing.config_index == index)]
    rows = rows.loc[(rows.lr - cfg["lr"]).abs() < 1e-12]
    phase = 2 if cfg["arm"] == "t4" else 1
    rows = rows.loc[rows.phase == phase]
    if rows.empty:
        return None
    last = rows.iloc[-1]
    epochs = cfg["max_epochs"] + cfg["phase1_epochs"]
    return (last.train_seconds + last.val_seconds) * epochs / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-col", default=TARGET_COL)
    args = parser.parse_args()
    timing_path = RESULTS_DL / "timing.csv"
    timing = pd.read_csv(timing_path) if timing_path.exists() else pd.DataFrame()
    totals = {"done": 0, "partial": 0, "pending": 0}
    total_used, total_left = 0.0, 0.0
    all_known, any_timing = True, False
    partials = []
    for arm, backbone in [("t2", "stock"), ("t3", "stock"), *[("t4", b) for b in LR_GRID]]:
        counts = dict.fromkeys(totals, 0)
        used, done_minutes = 0.0, []
        unfinished = []
        configs = arm_configs(arm, backbone, args.target_col)
        for index, cfg in enumerate(configs):
            for fold in range(5):
                directory = unit_dir(cfg, fold)
                archive = RESULTS_DL / "runs" / directory.relative_to(RUNS)
                done_path = next((p / "done.json" for p in (directory, archive)
                                  if (p / "done.json").exists()), None)
                if done_path is not None:
                    done = json.loads(done_path.read_text(encoding="utf-8"))
                    counts["done"] += 1
                    minutes = done["minutes"]
                    done_minutes.append(minutes)
                    used += minutes
                elif (directory / "progress.json").exists():
                    progress = json.loads((directory / "progress.json").read_text(encoding="utf-8"))
                    counts["partial"] += 1
                    used += progress["minutes"]
                    unfinished.append((cfg, index, 0.5))
                    partials.append(f"partial {arm}/{backbone} config {index} fold {fold}: "
                                    f"last epoch {progress['epoch']}, best score {progress['best_score']:.4f}")
                else:
                    counts["pending"] += 1
                    unfinished.append((cfg, index, 1.0))
        known, from_timing = True, False
        if done_minutes:
            left = sum(done_minutes) / len(done_minutes) * (counts["pending"] + 0.5 * counts["partial"])
        else:
            left = 0.0
            estimates = [timing_minutes(timing, cfg, index) for index, cfg in enumerate(configs)]
            available = [value for value in estimates if value is not None]
            fallback = sum(available) / len(available) if available else None
            for cfg, index, fraction in unfinished:
                estimate = estimates[index] if estimates[index] is not None else fallback
                if estimate is None:
                    known = False
                else:
                    left += estimate * fraction
                    from_timing = True
        projection = f"{left:.1f}" if known else "unknown"
        note = " (from timing, upper bound)" if from_timing else ""
        print(f"{arm}/{backbone}: done {counts['done']}, partial {counts['partial']}, "
              f"pending {counts['pending']}; GPU minutes used {used:.1f}; "
              f"projected minutes left {projection}{note}", flush=True)
        for key in totals:
            totals[key] += counts[key]
        total_used += used
        total_left += left
        all_known = all_known and known
        any_timing = any_timing or from_timing
    projection = f"{total_left:.1f}" if all_known else "unknown"
    note = " (includes timing upper bounds)" if any_timing else ""
    print(f"total: done {totals['done']}, partial {totals['partial']}, pending {totals['pending']}; "
          f"GPU minutes used {total_used:.1f}; projected minutes left {projection}{note}", flush=True)
    for line in partials:
        print(line, flush=True)


if __name__ == "__main__":
    main()
