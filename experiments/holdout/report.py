"""Validation tables and figures for Experiment H, without reading split targets."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from holdout.common import FIG_H, RESULTS_H, atomic_to_csv, read_json

FAMILIES = ("C", "D", "H", "TL")
COLORS = dict(zip(FAMILIES, ("#4c78a8", "#f58518", "#54a24b", "#b279a2")))
SUMMARY_COLUMNS = ["run", "family", "model", "arm", "chosen", "val_macro_f1",
                   "val_accuracy", "n_configs", "minutes"]


def save_figure(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        fig.tight_layout()
        fig.savefig(temporary, format="png", dpi=150)
        os.replace(temporary, path)
    finally:
        plt.close(fig)


def ordered(frame):
    return frame.assign(_family=frame.family.map({f: i for i, f in enumerate(FAMILIES)}),
                        _arm=frame.arm.map({"none": 0, "aug": 1})).sort_values(
                            ["_family", "model", "_arm"]).drop(columns=["_family", "_arm"])


def validation_report(results_dir, figures_dir):
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    runs = [read_json(p) for p in sorted((results_dir / "runs").glob("*.json"))]
    rows, choices = [], []
    for run in runs:
        chosen = next((c for c in run["configs"] if c["config"] == run["chosen"] or
                       ("config_id" in run["chosen"] and c.get("config_id") == run["chosen"]["config_id"])), {})
        rows.append({**{k: run[k] for k in ("run", "family", "model", "arm", "val_macro_f1", "minutes")},
                     "chosen": json.dumps(run["chosen"], sort_keys=True),
                     "val_accuracy": chosen.get("val_accuracy", np.nan), "n_configs": len(run["configs"])})
        if run["family"] == "TL" and run["model"].startswith(("t1_", "t5_", "r_")):
            choices.append(run["chosen"]["C"])
    summary = ordered(pd.DataFrame(rows, columns=SUMMARY_COLUMNS))
    atomic_to_csv(summary, results_dir / "validation_summary.csv")
    counts = pd.Series(choices, dtype=float).value_counts().reindex([.0001, .001, .01, .1, 1.], fill_value=0)
    atomic_to_csv(counts.rename_axis("C").reset_index(name="count"), results_dir / "head_c_choices.csv")

    fig, ax = plt.subplots(figsize=(10, max(3, len(summary) * .25)))
    ax.barh(summary.run, summary.val_macro_f1, color=[COLORS[f] for f in summary.family])
    ax.invert_yaxis()
    ax.set(xlabel="Validation macro F1", xlim=(0, 1), title="Experiment H: validation by family")
    save_figure(fig, figures_dir / "val_macro_f1_runs.png")

    units = {stage: [] for stage in ("t2", "t3", "t4")}
    for stage in units:
        for path in sorted((results_dir / "dl_units" / stage).glob("*/*/config.json")):
            log = path.with_name("log.csv")
            if log.exists():
                units[stage].append((path, read_json(path), pd.read_csv(log)))
    fig, ax = plt.subplots(figsize=(10, 4))
    for arm, offset in (("none", -.2), ("aug", .2)):
        points = [(cfg["config_index"], log.val_macro_f1.max())
                  for _, cfg, log in units["t3"] if cfg["data_arm"] == arm]
        if points:
            x, y = zip(*sorted(points))
            ax.bar(np.asarray(x) + offset, y, width=.4, label=arm)
    ax.set(xlabel="Config index", ylabel="Validation macro F1", title="Experiment H: T3 configs", ylim=(0, 1))
    if ax.containers:
        ax.legend()
    save_figure(fig, figures_dir / "val_t3_configs.png")
    for stage in ("t2", "t4"):
        fig, ax = plt.subplots(figsize=(11, 5))
        settings = sorted({(p.parent.parent.name, cfg["lr"]) for p, cfg, _ in units[stage]})
        color_map = {setting: f"C{i}" for i, setting in enumerate(settings)}
        phase_spans = set()
        for path, cfg, log in units[stage]:
            backbone = path.parent.parent.name
            label = f"{backbone}, {cfg['data_arm']}, lr={cfg['lr']} ({path.parent.name[:8]})"
            ax.plot(log.epoch, log.val_macro_f1, label=label, color=color_map[backbone, cfg["lr"]],
                    linestyle="-" if cfg["data_arm"] == "none" else "--", alpha=.8)
            if stage == "t4":
                phase1 = log.loc[log.phase == 1, "epoch"]
                if len(phase1):
                    phase_spans.add((phase1.min() - .5, phase1.max() + .5))
        for start, end in sorted(phase_spans):
            ax.axvspan(start, end, color="grey", alpha=.15)
        ax.set(xlabel="Epoch", ylabel="Validation macro F1", ylim=(0, 1), title=f"Experiment H: {stage.upper()}")
        if units[stage]:
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
        save_figure(fig, figures_dir / f"val_curves_{stage}.png")
    print(f"Validation report: {len(summary)} runs; tables in {results_dir}; figures in {figures_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["val"])
    parser.add_argument("--results", type=Path, default=RESULTS_H)
    parser.add_argument("--figures", type=Path, default=FIG_H)
    args = parser.parse_args()
    validation_report(args.results, args.figures)


if __name__ == "__main__":
    main()
