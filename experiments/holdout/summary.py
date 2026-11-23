"""Render reports/holdout_summary.md from the saved Experiment H results."""
import glob
import json

import pandas as pd

from holdout.common import RESULTS_H, ROOT, read_json

FAMILIES = ["C", "D", "H", "TL"]
FAMILY_NAMES = {"C": "Classical", "D": "Stock CNN (T2)", "H": "Stock CNN search (T3)", "TL": "Transfer learning"}
LIMITS = [
    "One split and one seed per run; with 40 runs on one test set the intervals are descriptive, not tests.",
    "Noisy dewasa labels: a blind check found that only 6 of 45 dewasa-tagged images fit the codebook. The test part has 110 dewasa images, the validation part 62.",
    "The test part shares 262 images with the old E5 test set, and the model list was chosen after the E5 results were known; this is not an untouched confirmation of E5.",
    "Games of the old test set have only their first 5 screenshots in the pool.",
    "PE-Core and CLIP squash 16:9 frames to a square through their own preprocessing.",
    "T2 to T4 trained without the random transforms E5 used, in both arms; several T2 and T3 aug trainings ran to the 40-epoch cap.",
    "No duplicate-only control arm: the aug effect mixes the transforms with the higher dewasa share (7.9% to 20.5% of training images).",
    "The one-epoch timing check was skipped.",
]


def f3(value):
    return f"{value:.3f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def gpu_hours():
    hours = {"D": 0.0, "H": 0.0, "TL": 0.0}
    for path in glob.glob(str(RESULTS_H / "dl_units" / "*" / "*" / "*" / "done.json")):
        done = json.loads(open(path, encoding="utf-8").read())
        hours[{"t2": "D", "t3": "H", "t4": "TL"}[done["cfg"]["arm"]]] += done["minutes"] / 60
    return hours


def main():
    summary = pd.read_csv(RESULTS_H / "test_summary.csv")
    diffs = pd.read_csv(RESULTS_H / "bootstrap_diffs.csv")
    opening = read_json(RESULTS_H / "test_opening.json")
    choices = pd.read_csv(RESULTS_H / "head_c_choices.csv")
    split = pd.read_csv(RESULTS_H / "split_counts.csv").set_index("role")
    summary["order"] = summary.family.map(FAMILIES.index)
    summary = summary.sort_values(["order"], kind="stable")
    baseline = summary.set_index("run").loc["C__linear_svc__none"]

    test_rows = [[r.family, r.model, r.arm, f3(r.val_macro_f1), f3(r.test_accuracy),
                  f"{f3(r.test_macro_f1)} [{f3(r.test_macro_f1_lo)}, {f3(r.test_macro_f1_hi)}]",
                  f3(r.f1_anak), f3(r.f1_remaja), f3(r.f1_dewasa)] for r in summary.itertuples()]
    aug = diffs.loc[diffs.comparison == "aug_minus_none"]
    aug_rows = [[r.run_a.rsplit("__", 1)[0].replace("__", " "), f"{r.diff:+.3f}", f"[{r.lo:+.3f}, {r.hi:+.3f}]"]
                for r in aug.itertuples()]
    base = diffs.loc[diffs.comparison == "minus_linear_svc_none"]
    best_rows = []
    for family in FAMILIES:
        group = summary.loc[summary.family == family]
        r = group.loc[group.val_macro_f1.idxmax()]
        d = base.loc[base.run_a == r.run].iloc[0]
        best_rows.append([FAMILY_NAMES[family], f"{r.model} ({r.arm})", f3(r.val_macro_f1),
                          f"{f3(r.test_macro_f1)} [{f3(r.test_macro_f1_lo)}, {f3(r.test_macro_f1_hi)}]",
                          f"{d['diff']:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}]"])
    hours = gpu_hours()
    hour_rows = [[FAMILY_NAMES[f], f"{hours[f]:.2f}"] for f in ("D", "H", "TL")]
    hour_rows.append(["Total", f"{sum(hours.values()):.2f}"])
    above = int((base.lo > 0).sum())
    excluded = aug.loc[(aug.lo > 0) | (aug.hi < 0)]

    text = f"""# Experiment H Summary: One Train, Validation and Test Split for All Models

Side experiment. Its numbers are not comparable with the CV or E5 test numbers and never share a table with them.

## Setup

- Pool of {split.loc['pool', 'images']:,} target images (anak, remaja, dewasa) from {split.loc['pool', 'games']:,} games, split by cv_group into train {split.loc['train', 'images']:,}, validation {split.loc['val', 'images']:,} and test {split.loc['test', 'images']:,} images (seed 20261123).
- Two training arms: `none` (originals) and `aug` (originals plus 754 saved augmented copies of the dewasa training images, 5,522 images); validation and test hold originals only.
- 40 runs: 16 classical (handcrafted features), 14 frozen-feature heads, 2 T2, 2 T3, 6 T4; every config chosen by validation macro F1, no refit on train plus validation.
- The test targets were read once, by `python -m holdout.score` at {opening['time'][:16].replace('T', ' ')} UTC (commit {opening['commit']}).
- Intervals: paired bootstrap over the 391 test games, 2,000 resamples, 95% percentile.

## Test Results per Run

Test macro F1 with its 95% interval. Validation macro F1 is that of the chosen config. Classification reports: `results/holdout/classification_reports.txt`; confusion matrices: `reports/figures_holdout/confusion/`.

{table(["Family", "Model", "Arm", "Val macro F1", "Test accuracy", "Test macro F1 [95% CI]", "F1 anak", "F1 remaja", "F1 dewasa"], test_rows)}

![Test macro F1](figures_holdout/test_macro_f1.png)

## Best Run per Family (by Validation Macro F1)

{table(["Family", "Run", "Val macro F1", "Test macro F1 [95% CI]", "Minus LinearSVC none [95% CI]"], best_rows)}

LinearSVC arm none scores {f3(baseline.test_macro_f1)} on test; {above} of the other 39 runs have a paired interval above it.

## Augmentation: aug Minus none

{table(["Model", "Test macro F1 difference", "95% CI"], aug_rows)}

Intervals excluding zero: {len(excluded)} of 19 ({', '.join(excluded.run_a.str.rsplit('__', n=1).str[0])}). Without a duplicate-only arm the effect of the transforms cannot be separated from the higher dewasa share.

![aug minus none](figures_holdout/aug_minus_none.png)

![Per-class test F1](figures_holdout/per_class_f1_heatmap.png)

![Validation versus test](figures_holdout/val_vs_test.png)

## Frozen-Head Regularization

{table(["C", "Runs chosen"], [[f"{r.C:g}", r.count] for r in choices.itertuples()])}

## GPU Hours

{table(["Family", "Hours"], hour_rows)}

Classical runs and frozen heads ran on the CPU in parallel, about 10 minutes in total.

## Limits

""" + "\n".join(f"- {line}" for line in LIMITS) + "\n"
    (ROOT / "reports" / "holdout_summary.md").write_bytes(text.encode("utf-8"))
    print(text)


if __name__ == "__main__":
    main()
