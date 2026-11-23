"""Guarded, paired game-bootstrap test scoring for Experiment H."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from holdout.common import (CLASSES, FIG_H, RESULTS_H, ROOT, SEED, SPLIT_FILE,
                            atomic_to_csv, atomic_write_json, git_commit, read_json, sha256_file)
from dl.common import atomic_write_text
from holdout.report import COLORS, FAMILIES, ordered, plt, save_figure
from src.evaluate import confusion, metrics

N_BOOTSTRAP = 2000
BASELINE = "C__linear_svc__none"


def preflight(split_file, selection_file, results_dir, opening_file, resume_opening=False):
    if opening_file.exists():
        if not resume_opening or read_json(opening_file).get("status") != "started":
            raise ValueError(f"Refusing test opening: {opening_file} already exists; only a started opening can resume.")
    selection = read_json(selection_file)
    if len(selection["runs"]) != 40 or len({r["run"] for r in selection["runs"]}) != 40:
        raise ValueError("selection must contain 40 distinct runs")
    if selection["split_sha256"] != sha256_file(split_file):
        raise ValueError("selection split_sha256 differs from split file hash")
    blind = pd.read_csv(split_file, usecols=["image_id", "appid", "role"])
    blind = blind.loc[blind.role == "test"].reset_index(drop=True)
    if len(blind) != 1392 or blind.image_id.duplicated().any():
        raise ValueError("test split must contain 1,392 distinct image ids")
    predictions = {}
    for run in selection["runs"]:
        path = Path(run["test_preds"])
        if not path.is_absolute():
            # Run writers record repository-relative paths; fixtures may use local paths.
            path = results_dir / "test_preds" / path.name
        pred = pd.read_csv(path, usecols=["image_id", "pred"])
        if len(pred) != 1392 or not np.array_equal(pred.image_id, blind.image_id):
            raise ValueError(f"{run['run']}: predictions must have 1,392 ids in test split order")
        if not pred.pred.isin(CLASSES).all():
            raise ValueError(f"{run['run']}: unknown predicted class")
        predictions[run["run"]] = pred.pred.to_numpy()
    if BASELINE not in predictions:
        raise ValueError(f"selection must include {BASELINE}")
    return selection["runs"], blind, predictions


def bootstrap_weights(appids):
    game_indices, games = pd.factorize(appids, sort=True)
    assert len(games) == 391, f"expected 391 test games, got {len(games)}"
    draws = np.random.default_rng(SEED).integers(len(games), size=(N_BOOTSTRAP, len(games)))
    weights = np.zeros((N_BOOTSTRAP, len(games)), dtype=np.int64)
    np.add.at(weights, (np.arange(N_BOOTSTRAP)[:, None], draws), 1)
    return game_indices, weights


def bootstrap_f1(y_true, y_pred, game_indices, weights):
    lookup = {c: i for i, c in enumerate(CLASSES)}
    cells = np.array([3 * lookup[t] + lookup[p] for t, p in zip(y_true, y_pred)])
    counts = np.zeros((weights.shape[1], 9), dtype=np.int64)
    np.add.at(counts, (game_indices, cells), 1)
    sampled = (weights @ counts).reshape(-1, 3, 3)
    numerator = 2 * np.diagonal(sampled, axis1=1, axis2=2)
    denominator = sampled.sum(axis=1) + sampled.sum(axis=2)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0).mean(axis=1)


def paired_differences(summary, samples):
    by_run = summary.set_index("run")
    pairs = []
    for (family, model), group in summary.groupby(["family", "model"], sort=False):
        arms = dict(zip(group.arm, group.run))
        if "none" in arms and "aug" in arms:
            pairs.append(("aug_minus_none", arms["aug"], arms["none"]))
    pairs.extend(("minus_linear_svc_none", run, BASELINE) for run in summary.run if run != BASELINE)
    rows = []
    for comparison, a, b in pairs:
        lo, hi = np.percentile(samples[a] - samples[b], [2.5, 97.5])
        rows.append(dict(comparison=comparison, run_a=a, run_b=b,
                         diff=by_run.loc[a, "test_macro_f1"] - by_run.loc[b, "test_macro_f1"], lo=lo, hi=hi))
    return pd.DataFrame(rows)


def draw_confusion(ax, counts, title):
    ax.imshow(counts, cmap="Blues", vmin=0)
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title=title)
    for (i, j), count in np.ndenumerate(np.asarray(counts)):
        ax.text(j, i, str(count), ha="center", va="center",
                color="white" if count > np.asarray(counts).max() / 2 else "black")


def test_figures(summary, differences, matrices, figures_dir):
    frame = ordered(summary).reset_index(drop=True)
    models = frame[["family", "model"]].drop_duplicates().reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(15, 7))
    for arm, offset, alpha in (("none", -.2, 1), ("aug", .2, .55)):
        for x, row in models.iterrows():
            selected = frame.loc[(frame.family == row.family) & (frame.model == row.model) & (frame.arm == arm)]
            if selected.empty:
                continue
            r = selected.iloc[0]
            ax.bar(x + offset, r.test_macro_f1, width=.4, color=COLORS[row.family], alpha=alpha,
                   label=arm if x == 0 or (arm == "aug" and x == 2) else None)
            ax.vlines(x + offset, r.test_macro_f1_lo, r.test_macro_f1_hi, color="black")
            ax.hlines([r.test_macro_f1_lo, r.test_macro_f1_hi], x + offset - .07, x + offset + .07, color="black")
    for family, group in models.groupby("family", sort=False):
        ax.text(np.mean(group.index), 1.02, family, ha="center", transform=ax.get_xaxis_transform())
        ax.axvline(group.index.max() + .5, color="grey", linewidth=.5)
    ax.axhline(float(frame.loc[frame.run == BASELINE, "test_macro_f1"].iloc[0]), linestyle="--", color="black")
    ax.set(xticks=models.index, xticklabels=models.model, ylabel="Test macro F1", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=70)
    ax.legend()
    save_figure(fig, figures_dir / "test_macro_f1.png")

    diffs = differences.loc[differences.comparison == "aug_minus_none"].copy()
    diffs = diffs.set_index("run_a").loc[frame.loc[frame.arm == "aug", "run"]].reset_index()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.hlines(np.arange(len(diffs)), diffs.lo, diffs.hi)
    ax.plot(diffs["diff"], np.arange(len(diffs)), "o")
    ax.axvline(0, linestyle="--", color="grey")
    ax.set(yticks=np.arange(len(diffs)), yticklabels=[r.rsplit("__", 1)[0] for r in diffs.run_a],
           xlabel="Test macro F1: aug minus none")
    ax.invert_yaxis()
    save_figure(fig, figures_dir / "aug_minus_none.png")

    values = frame[[f"f1_{c}" for c in CLASSES]].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 13))
    im = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(3), xticklabels=CLASSES, yticks=range(len(frame)), yticklabels=frame.run)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7,
                color="white" if value > .6 else "black")
    fig.colorbar(im, ax=ax, label="Test F1")
    save_figure(fig, figures_dir / "per_class_f1_heatmap.png")
    for row in frame.itertuples():
        fig, ax = plt.subplots(figsize=(5, 4))
        draw_confusion(ax, matrices[row.run], row.run)
        save_figure(fig, figures_dir / "confusion" / f"{row.run}.png")
    for family in FAMILIES:
        group = frame.loc[frame.family == family]
        nrows = (len(group) + 3) // 4
        fig, axes = plt.subplots(nrows, 4, figsize=(20, 4 * nrows), squeeze=False)
        for ax, row in zip(axes.flat, group.itertuples()):
            draw_confusion(ax, matrices[row.run], f"{row.model} | {row.arm}")
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        save_figure(fig, figures_dir / f"confusion_grid_{family}.png")
    fig, ax = plt.subplots(figsize=(6, 6))
    for family, marker in zip(FAMILIES, ("o", "s", "^", "D")):
        group = frame.loc[frame.family == family]
        ax.scatter(group.val_macro_f1, group.test_macro_f1, marker=marker, color=COLORS[family], label=family)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="Validation macro F1", ylabel="Test macro F1", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    save_figure(fig, figures_dir / "val_vs_test.png")


def score(split_file, selection_file, results_dir, figures_dir, opening_file, resume_opening=False):
    split_file, selection_file, results_dir, figures_dir, opening_file = map(
        Path, (split_file, selection_file, results_dir, figures_dir, opening_file))
    runs, blind, predictions = preflight(split_file, selection_file, results_dir, opening_file, resume_opening)
    opening = (read_json(opening_file) if opening_file.exists() else
               dict(status="started", time=datetime.now(timezone.utc).isoformat(), commit=git_commit(), n_runs=len(runs)))
    atomic_write_json(opening_file, opening)
    table = pd.read_csv(split_file)
    test = table.loc[table.role == "test"].reset_index(drop=True)
    if not np.array_equal(test.image_id, blind.image_id) or not test.target.isin(CLASSES).all():
        raise ValueError("test ids changed or unknown test target")
    game_indices, weights = bootstrap_weights(test.appid)
    rows, reports, samples, matrices = [], [], {}, {}
    for run in runs:
        name, pred = run["run"], predictions[run["run"]]
        values = metrics(test.target, pred, labels=CLASSES)
        matrices[name], _ = confusion(test.target, pred, labels=CLASSES)
        atomic_to_csv(matrices[name].rename_axis("true").reset_index(), results_dir / f"confusion_{name}.csv")
        samples[name] = bootstrap_f1(test.target, pred, game_indices, weights)
        lo, hi = np.percentile(samples[name], [2.5, 97.5])
        rows.append({**{k: run[k] for k in ("run", "family", "model", "arm")},
                     "chosen": json.dumps(run["chosen"], sort_keys=True), "val_macro_f1": run["val_macro_f1"],
                     **{f"test_{k}": values[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                     "test_macro_f1_lo": lo, "test_macro_f1_hi": hi,
                     **{f"{m}_{c}": values[f"{m}_{c}"] for c in CLASSES for m in ("precision", "recall", "f1")}})
        reports.append(f"{run['family']} | {run['model']} | arm {run['arm']}\n" +
                       classification_report(test.target, pred, labels=CLASSES, digits=4, zero_division=0))
    summary = pd.DataFrame(rows)
    differences = paired_differences(summary, samples)
    atomic_to_csv(summary, results_dir / "test_summary.csv")
    atomic_to_csv(differences, results_dir / "bootstrap_diffs.csv")
    atomic_write_text(results_dir / "classification_reports.txt", "\n\n".join(r.rstrip() for r in reports) + "\n")
    test_figures(summary, differences, matrices, figures_dir)
    atomic_write_json(opening_file, {**opening, "status": "finished", "finish_time": datetime.now(timezone.utc).isoformat()})
    print(summary[["run", "val_macro_f1", "test_macro_f1", "test_macro_f1_lo", "test_macro_f1_hi"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return summary, differences


def selftest(directory, source_split=SPLIT_FILE):
    directory = Path(directory).resolve()
    if directory == ROOT.resolve() or ROOT.resolve() in directory.parents and not any(
            p in directory.relative_to(ROOT).parts for p in ("cache", "runs")):
        raise ValueError("selftest directory must be outside tracked repository paths")
    results, figures = directory / "results", directory / "figures"
    split, selection, opening = directory / "split.csv", results / "selection.json", directory / "opening.json"
    if opening.exists():
        raise ValueError(f"Refusing to overwrite existing selftest opening: {opening}")
    table = pd.read_csv(source_split, usecols=["image_id", "appid", "cv_group", "role"])
    rng = np.random.default_rng(0)
    table["target"] = rng.choice(CLASSES, len(table), p=[.48, .44, .08])
    atomic_to_csv(table, split)
    test = table.loc[table.role == "test"]
    models = {"C": ["dummy_most_frequent", "dummy_stratified", "linear_svc", "svc_rbf", "logreg", "random_forest", "hist_gb", "knn", "gaussian_nb"],
              "TL": ["t1_mobilenet_v3_large", "t1_resnet50", "t1_vgg16", "t1_vgg16_fc7", "r_clip_vitb16", "t5_pe_core_b16", "t5_pe_core_l14_336", "t4_mobilenet_v3_large", "t4_resnet50", "t4_vgg16"],
              "D": ["t2_stock"], "H": ["t3_stock"]}
    runs = []
    for family in FAMILIES:
        for model in models[family]:
            for arm in (("none",) if model.startswith("dummy_") else ("none", "aug")):
                name = f"{family}__{model}__{arm}"
                probability = .4 + .5 * len(runs) / 39
                true_indices = pd.Categorical(test.target, categories=CLASSES).codes
                wrong = (true_indices + rng.integers(1, 3, len(test))) % 3
                pred = np.asarray(CLASSES)[np.where(rng.random(len(test)) < probability, true_indices, wrong)]
                path = results / "test_preds" / f"{name}.csv"
                atomic_to_csv(pd.DataFrame({"image_id": test.image_id, "pred": pred}), path)
                chosen = {"C": .001} if model.startswith(("t1_", "t5_", "r_")) else {"config_index": 0}
                run = dict(run=name, family=family, model=model, arm=arm, chosen=chosen,
                           val_macro_f1=probability, test_preds=str(path))
                atomic_write_json(results / "runs" / f"{name}.json", {**run, "minutes": 1.,
                                  "configs": [{"config": chosen, "val_macro_f1": probability, "val_accuracy": probability}]})
                runs.append(run)
    atomic_write_json(selection, {"split_sha256": sha256_file(split), "runs": runs})
    summary, differences = score(split, selection, results, figures, opening)
    assert len(summary) == 40 and len(differences) == 58
    assert ((summary.test_macro_f1_lo <= summary.test_macro_f1) & (summary.test_macro_f1 <= summary.test_macro_f1_hi)).all()
    assert ((differences.lo <= differences["diff"]) & (differences["diff"] <= differences.hi)).all()
    try:
        score(split, selection, results, figures, opening)
    except ValueError as error:
        assert "already exists" in str(error)
        print(f"Second call correctly refused: {error}")
    else:
        raise AssertionError("second scoring call did not refuse")
    expected = ([results / p for p in ("test_summary.csv", "bootstrap_diffs.csv", "classification_reports.txt")]
                + [results / f"confusion_{r['run']}.csv" for r in runs]
                + [figures / p for p in ("test_macro_f1.png", "aug_minus_none.png", "per_class_f1_heatmap.png", "val_vs_test.png")]
                + [figures / f"confusion_grid_{f}.png" for f in FAMILIES]
                + [figures / "confusion" / f"{r['run']}.png" for r in runs] + [opening])
    assert all(p.exists() for p in expected)
    print("Selftest passed: 40 summaries, 58 paired differences; all intervals contain point estimates.")
    print("Scoring outputs:\n" + "\n".join(str(p.relative_to(directory)) for p in expected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-opening", action="store_true")
    parser.add_argument("--selftest", type=Path)
    args = parser.parse_args()
    if args.selftest is not None:
        if args.resume_opening:
            parser.error("--selftest cannot be combined with --resume-opening")
        selftest(args.selftest)
    else:
        score(SPLIT_FILE, RESULTS_H / "selection.json", RESULTS_H, FIG_H,
              RESULTS_H / "test_opening.json", args.resume_opening)


if __name__ == "__main__":
    main()
