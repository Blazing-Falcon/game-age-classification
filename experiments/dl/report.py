"""Generate E5 candidate selection, gate, tables and figures from saved CV results."""
from datetime import datetime, timezone
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from dl.common import (CLASSES, FIG_DL, RESULTS_DL, ROOT, TARGET_COL,
                       atomic_to_csv, atomic_write_json, atomic_write_text)
from dl.run import arm_configs
from dl.train import config_id
from evaluate import confusion, corrected_ttest

RUNS_DIR = RESULTS_DL / "runs"
OUTPUT_DIR = RESULTS_DL
FIGURES_DIR = FIG_DL
LINEAR_FOLDS = ROOT / "results/cv/main__linear_svc.folds.csv"
LINEAR_PREDS = ROOT / "results/cv/main__linear_svc.preds.csv"
FOLDS = list(range(5))
BACKBONES = ["mobilenet_v3_large", "resnet50", "vgg16"]
CANDIDATES = ([f"t1_{b}" for b in BACKBONES] + ["t1_vgg16_fc7", "t2", "t3"]
              + [f"t4_{b}" for b in BACKBONES] + ["t5_pe_core_b16", "t5_pe_core_l14_336"])
REFERENCE = "r_clip_vitb16"
NAMES = CANDIDATES + [REFERENCE, "linear_svc"]
METRICS = (["accuracy", "macro_precision", "macro_recall", "macro_f1"]
           + [f"{metric}_{c}" for c in CLASSES for metric in ("precision", "recall", "f1")])


def load_units():
    units = {name: {fold: [] for fold in FOLDS} for name in NAMES[:-1]}
    expected = {}
    search = []
    for name in units:
        arm = name.split("_", 1)[0]
        backbone = name.split("_", 1)[1] if "_" in name else "stock"
        root = RUNS_DIR / arm / backbone
        if arm in ("t1", "r", "t5"):
            directories = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
            assert len(directories) <= 1, f"{name}: expected one config_id directory, found {directories}"
            configs = [(p, None) for p in directories]
            expected[name] = 1
        else:
            cfgs = arm_configs(arm, backbone, TARGET_COL)
            configs = [(root / config_id(cfg), cfg) for cfg in cfgs]
            expected[name] = len(cfgs)
        for directory, cfg in configs:
            for fold in FOLDS:
                path = directory / f"fold{fold}"
                if not (path / "done.json").exists():
                    continue
                done = json.loads((path / "done.json").read_text(encoding="utf-8"))
                assert done["fold"] == fold, f"fold mismatch: {path}"
                assert done["cfg"]["arm"] == arm and done["cfg"]["backbone"] == backbone, path
                if cfg is not None:
                    assert done["cfg"] == cfg, f"config mismatch: {path}"
                inner = float(done["inner_macro_f1"] if arm in ("t1", "r", "t5")
                              else done["best_val_macro_f1"])
                assert np.isfinite(inner), f"non-finite inner score: {path}"
                choice = (done["best_C"] if arm in ("t1", "r", "t5") else
                          done["cfg"]["config_index"] if arm == "t3" else
                          done["cfg"]["lr"] if arm == "t4" else 0)
                units[name][fold].append({"path": path, "done": done,
                                          "inner": inner, "choice": choice})
                if arm == "t3":
                    search.append({"fold": fold, "config_index": choice, "inner_score": inner})
    return units, expected, search


def fold_scores(units, expected, baseline):
    rows, selected = [], {}
    for name, folds in units.items():
        for fold, available in folds.items():
            if len(available) != expected[name]:
                continue
            unit = min(available, key=lambda u: (-u["inner"], u["choice"]))
            outer = unit["done"]["outer"]
            assert all(np.isfinite(outer[key]) for key in METRICS), unit["path"]
            rows.append({"candidate": name, "fold": fold, "selected": unit["choice"],
                         "inner_score": unit["inner"],
                         **{f"outer_{key}": value for key, value in outer.items()}})
            selected[name, fold] = unit
    for row in baseline.to_dict("records"):
        rows.append({"candidate": "linear_svc", "fold": row["fold"], "selected": row.get("C"),
                     "inner_score": None,
                     **{f"outer_{key}": value for key, value in row.items()
                        if key not in ("fold", "n_train", "n_test", "C")}})
    return pd.DataFrame(rows), selected


def selection_table(scores):
    rows = []
    for name in NAMES:
        values = scores.loc[scores.candidate == name, "outer_macro_f1"]
        rows.append({"candidate": name, "n_folds": len(values), "complete": len(values) == 5,
                     "mean": values.mean(), "sd": values.std(ddof=1)})
    return pd.DataFrame(rows).set_index("candidate", drop=False)


def make_gate(selection, scores, baseline):
    incomplete = [name for name in CANDIDATES if not selection.loc[name, "complete"]]
    complete = [name for name in CANDIDATES if selection.loc[name, "complete"]]
    gate = {"best": None, "best_mean": None, "best_sd": None, "final_model": None,
            "final_folds": [], "linear_svc_folds": baseline.sort_values("fold").macro_f1.tolist(),
            "diffs": [], "mean_diff": None, "t": None, "p": None, "passed": None,
            "incomplete_candidates": incomplete, "computed": datetime.now(timezone.utc).isoformat()}
    if incomplete:
        gate["partial"] = True
    if complete:
        best = max(complete, key=lambda name: selection.loc[name, "mean"])
        mean, sd = float(selection.loc[best, "mean"]), float(selection.loc[best, "sd"])
        final = next(name for name in complete if selection.loc[name, "mean"] >= mean - sd)
        final_folds = scores.loc[scores.candidate == final].sort_values("fold").outer_macro_f1.tolist()
        stats = corrected_ttest(final_folds, gate["linear_svc_folds"],
                                int(baseline.iloc[0].n_train), int(baseline.iloc[0].n_test))
        gate.update(best=best, best_mean=mean, best_sd=sd, final_model=final,
                    final_folds=final_folds,
                    diffs=(np.array(final_folds) - gate["linear_svc_folds"]).tolist(), **stats)
        gate["t"] = stats["t"] if np.isfinite(stats["t"]) else None
        # A partial comparison cannot authorize the test opening.
        if not incomplete:
            gate["passed"] = bool(stats["mean_diff"] >= 0.02 and stats["p"] < 0.05)
    filename = "gate_partial.json" if incomplete else "gate.json"
    atomic_write_json(OUTPUT_DIR / filename, gate)
    (OUTPUT_DIR / ("gate.json" if incomplete else "gate_partial.json")).unlink(missing_ok=True)
    return gate


def save_figure(fig, name):
    path = FIGURES_DIR / name
    temporary = path.with_name(path.name + ".tmp")
    fig.tight_layout()
    fig.savefig(temporary, format="png", dpi=150)
    plt.close(fig)
    os.replace(temporary, path)


def predictions(name, selected, baseline_preds):
    if name == "linear_svc":
        assert not baseline_preds.idx.duplicated().any(), "duplicate LinearSVC idx"
        frame = baseline_preds.rename(columns={"y_true": "true", "y_pred": "pred"})
    else:
        parts = []
        for fold in FOLDS:
            frame = pd.read_csv(selected[name, fold]["path"] / "preds.csv")
            assert not frame.image_id.duplicated().any(), f"duplicate image_id: {name}, fold {fold}"
            parts.append(frame)
        frame = pd.concat(parts, ignore_index=True)
        assert not frame.image_id.duplicated().any(), f"overlapping folds: {name}"
    assert frame["true"].isin(CLASSES).all() and frame.pred.isin(CLASSES).all(), name
    return frame


def complete_reports(selection, scores, selected, baseline_preds):
    summary, reports = [], []
    for name in NAMES:
        if not selection.loc[name, "complete"]:
            (OUTPUT_DIR / f"confusion_{name}.csv").unlink(missing_ok=True)
            (FIGURES_DIR / f"confusion_{name}.png").unlink(missing_ok=True)
            continue
        folds = scores.loc[scores.candidate == name]
        row = {"candidate": name}
        for key in METRICS:
            values = folds[f"outer_{key}"]
            row.update({f"{key}_mean": values.mean(), f"{key}_sd": values.std(ddof=1)})
        summary.append(row)
        pred = predictions(name, selected, baseline_preds)
        reports.append(name + "\n" + classification_report(
            pred["true"], pred.pred, labels=CLASSES, digits=4, zero_division=0))
        counts, _ = confusion(pred["true"], pred.pred)
        atomic_write_text(OUTPUT_DIR / f"confusion_{name}.csv", counts.to_csv(index_label="true"))
        fig, ax = plt.subplots(figsize=(5, 4))
        cells = ax.imshow(counts, cmap="Blues", vmin=0)
        fig.colorbar(cells, ax=ax, label="Count")
        ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted", ylabel="True", title=name)
        for i in range(3):
            for j in range(3):
                value = counts.iloc[i, j]
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if value > counts.to_numpy().max() / 2 else "black")
        save_figure(fig, f"confusion_{name}.png")
    atomic_to_csv(pd.DataFrame(summary), OUTPUT_DIR / "cv_summary.csv")
    atomic_write_text(OUTPUT_DIR / "classification_reports.txt", "\n".join(reports))
    return pd.DataFrame(summary).set_index("candidate")


def comparison_figures(selection, summary, gate):
    names = [name for name in NAMES[:-1] if selection.loc[name, "complete"]]
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.3), 5))
    colors = ["#b9cde5" if name == REFERENCE else
              "#df8b25" if not gate.get("partial") and name == gate["final_model"] else "#4279ad"
              for name in names]
    ax.bar(names, [selection.loc[n, "mean"] for n in names],
           yerr=[selection.loc[n, "sd"] for n in names], color=colors, capsize=4)
    ax.axhline(0.5442, color="#333333", linestyle="--", label="LinearSVC (0.5442)")
    ax.set(ylabel="Outer CV macro F1", ylim=(0, 1), title="Macro F1 (fold mean ± SD)")
    ax.tick_params(axis="x", labelrotation=35)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.legend()
    save_figure(fig, "macro_f1.png")
    names = [name for name in NAMES if name in summary.index]
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.3), 5))
    x = np.arange(len(names))
    for i, c in enumerate(CLASSES):
        ax.bar(x + (i - 1) * 0.25, summary.loc[names, f"f1_{c}_mean"], width=0.25, label=c)
    ax.set(xticks=x, xticklabels=names, ylabel="Outer CV class F1", ylim=(0, 1), title="Per-class F1")
    ax.tick_params(axis="x", labelrotation=35)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.legend()
    save_figure(fig, "per_class_f1.png")


def search_figures(selected, search):
    for backbone in BACKBONES:
        name = f"t4_{backbone}"
        fig, ax = plt.subplots(figsize=(8, 4))
        found = False
        for fold in FOLDS:
            if (name, fold) not in selected:
                continue
            unit = selected[name, fold]
            log = pd.read_csv(unit["path"] / "log.csv").sort_values("epoch")
            ax.plot(log.epoch, log.val_macro_f1, label=f"Fold {fold}, lr={unit['choice']:g}")
            found = True
        ax.axvline(3.5, linestyle=":", color="gray", label="End of phase 1")
        ax.set(xlabel="Epoch", ylabel="Inner validation macro F1", title=backbone)
        if found:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "No finished folds", transform=ax.transAxes, ha="center")
        save_figure(fig, f"t4_curves_{backbone}.png")
    cfgs = arm_configs("t3", "stock", TARGET_COL)
    fig, ax = plt.subplots(figsize=(12, 5))
    if search:
        table = pd.DataFrame(search)
        for fold, group in table.groupby("fold"):
            ax.scatter(group.config_index + (fold - 2) * 0.04, group.inner_score,
                       alpha=0.7, label=f"Fold {fold}")
        means = table.groupby("config_index").inner_score.mean()
        ax.scatter(means.index, means, marker="D", color="black", label="Available-fold mean")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No finished configs", transform=ax.transAxes, ha="center")
    ax.set(xticks=[cfg["config_index"] for cfg in cfgs],
           xticklabels=[f"{cfg['config_index']}\nw={cfg['width_mult']:g}\nb={cfg['batch_size']}" for cfg in cfgs],
           xlabel="Config index, width multiplier, batch size", ylabel="Inner validation macro F1",
           title="T3 search (finished units)")
    save_figure(fig, "t3_search.png")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    baseline = pd.read_csv(LINEAR_FOLDS)
    assert sorted(baseline.fold.tolist()) == FOLDS, "LinearSVC must have exactly folds 0 to 4"
    baseline_preds = pd.read_csv(LINEAR_PREDS)
    assert sorted(baseline_preds.fold.unique().tolist()) == FOLDS, "LinearSVC prediction folds differ"
    units, expected, search = load_units()
    scores, selected = fold_scores(units, expected, baseline)
    atomic_to_csv(scores, OUTPUT_DIR / "fold_scores.csv")
    selection = selection_table(scores)
    atomic_to_csv(selection.reset_index(drop=True), OUTPUT_DIR / "selection.csv")
    for arm in ("t3", "t4"):
        choices = scores.loc[scores.candidate.str.match(arm + r"(?:_|$)"),
                             ["candidate", "fold", "selected"]].rename(columns={"selected": "choice"})
        atomic_to_csv(choices, OUTPUT_DIR / f"{arm}_choices.csv")
    gate = make_gate(selection, scores, baseline)
    summary = complete_reports(selection, scores, selected, baseline_preds)
    comparison_figures(selection, summary, gate)
    search_figures(selected, search)
    print(selection[["candidate", "n_folds", "mean", "sd"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    if gate.get("partial"):
        print("Gate pending; missing finished folds:")
        for name in gate["incomplete_candidates"]:
            missing = [fold for fold in FOLDS if (name, fold) not in selected]
            detail = ", ".join(f"{fold} ({len(units[name][fold])}/{expected[name]} units)" for fold in missing)
            print(f"  {name}: {detail}")
    else:
        print(f"Gate: final={gate['final_model']}, mean_diff={gate['mean_diff']:.4f}, "
              f"p={gate['p']:.6g}, passed={gate['passed']}")


if __name__ == "__main__":
    main()
