"""Guarded, paired game-bootstrap test scoring for Experiment L, the second opening of the H test set."""
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from dl.common import CLASSES, atomic_to_csv, atomic_write_json, atomic_write_text, git_commit
from evaluate import confusion, metrics
from holdout.common import ARMS, RESULTS_H, RUN_RESULTS, SPLIT_FILE, TEST_PREDS, read_json, split_hash
from holdout.score import bootstrap_f1, bootstrap_weights
from lora.common import BACKBONES, CNNS, DIMS, H_FROZEN, H_FULL, RESULTS_L, check_split, h_run, run_name

OPENING = RESULTS_L / "test_opening.json"
BASELINE = "C__linear_svc__none"
LARGE = "pe_core_l14_336"
METRIC_COLUMNS = (["test_accuracy", "test_macro_precision", "test_macro_recall", "test_macro_f1",
                   "test_macro_f1_lo", "test_macro_f1_hi"] +
                  [f"{m}_{c}" for c in CLASSES for m in ("precision", "recall", "f1")])


def full_params(backbone):
    from lora.models import feature_net

    return sum(p.numel() for p in feature_net(backbone, pretrained=False).parameters()) + 3 * DIMS[backbone] + 3


def run_list():
    """(run, family, backbone, method, arm, prediction file) of every scored run."""
    runs = []
    for arm in ARMS:
        for backbone in BACKBONES:
            runs.append((h_run(H_FROZEN[backbone], arm), "TL", backbone, "frozen", arm))
            runs.append((run_name(backbone, arm), "L", backbone, "lora", arm))
            if backbone in H_FULL:
                runs.append((h_run(H_FULL[backbone], arm), "TL", backbone, "full", arm))
    runs.append((BASELINE, "C", "linear_svc", "classical", "none"))
    return runs


def preflight():
    if OPENING.exists():
        raise ValueError(f"Refusing test opening: {OPENING} already exists")
    check_split()
    selection = read_json(RESULTS_L / "selection.json")
    if selection["split_sha256"] != split_hash() or len({r["run"] for r in selection["runs"]}) != 2 * len(BACKBONES):
        raise ValueError(f"selection must hold {2 * len(BACKBONES)} distinct runs on the current split")
    blind = pd.read_csv(SPLIT_FILE, usecols=["image_id", "role"])
    blind = blind.loc[blind.role == "test"].reset_index(drop=True)
    entries = {r["run"]: r for r in selection["runs"]}
    rows, predictions = [], {}
    for run, family, backbone, method, arm in run_list():
        if family == "L":
            entry = entries[run]
            path = RESULTS_L / "test_preds" / f"{run}.csv"
            chosen, val, params = entry["chosen"], entry["val_macro_f1"], entry["trainable_params"]
        else:
            h = read_json(RUN_RESULTS / f"{run}.json")
            path = TEST_PREDS / f"{run}.csv"
            chosen, val = h["chosen"], h["val_macro_f1"]
            params = (3 * DIMS.get(backbone, 1024) + 3 if method == "frozen" else
                      full_params(backbone) if method == "full" else np.nan)
        pred = pd.read_csv(path, usecols=["image_id", "pred"])
        if len(pred) != 1392 or not np.array_equal(pred.image_id, blind.image_id) or not pred.pred.isin(CLASSES).all():
            raise ValueError(f"{run}: predictions must hold 1,392 known classes in test split order")
        predictions[run] = pred.pred.to_numpy()
        rows.append({"run": run, "family": family, "backbone": backbone, "method": method, "arm": arm,
                     "chosen": json.dumps(chosen, sort_keys=True), "trainable_params": params, "val_macro_f1": val})
    return pd.DataFrame(rows), predictions


def differences(summary, samples):
    by = summary.set_index(["backbone", "method", "arm"])["run"]
    pairs = [("lora_minus_frozen", by[b, "lora", a], by[b, "frozen", a]) for a in ARMS for b in BACKBONES]
    pairs += [("lora_minus_full", by[b, "lora", a], by[b, "full", a]) for a in ARMS for b in CNNS]
    pairs += [("lora_b16_minus_frozen_l14", by["pe_core_b16", "lora", a], by[LARGE, "frozen", a]) for a in ARMS]
    pairs += [("lora_l14_minus_lora_b16", by[LARGE, "lora", a], by["pe_core_b16", "lora", a]) for a in ARMS]
    pairs += [("lora_aug_minus_none", by[b, "lora", "aug"], by[b, "lora", "none"]) for b in BACKBONES]
    pairs += [("lora_minus_linear_svc_none", by[b, "lora", a], BASELINE) for a in ARMS for b in BACKBONES]
    f1 = summary.set_index("run").test_macro_f1
    rows = []
    for comparison, a, b in pairs:
        lo, hi = np.percentile(samples[a] - samples[b], [2.5, 97.5])
        rows.append({"comparison": comparison, "run_a": a, "run_b": b, "diff": f1[a] - f1[b], "lo": lo, "hi": hi})
    assert len(rows) == 4 * len(BACKBONES) + 2 * len(CNNS) + 4 + len(BACKBONES)
    return pd.DataFrame(rows)


def compute(summary, predictions, test):
    """Metrics, confusion counts, bootstrap intervals and paired differences for test rows in split order."""
    game_indices, weights = bootstrap_weights(test.appid)
    values, samples, matrices, reports = [], {}, {}, []
    for row in summary.itertuples():
        pred = predictions[row.run]
        m = metrics(test.target, pred, labels=CLASSES)
        matrices[row.run], _ = confusion(test.target, pred, labels=CLASSES)
        samples[row.run] = bootstrap_f1(test.target, pred, game_indices, weights)
        lo, hi = np.percentile(samples[row.run], [2.5, 97.5])
        values.append({**{f"test_{k}": m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                       "test_macro_f1_lo": lo, "test_macro_f1_hi": hi,
                       **{f"{k}_{c}": m[f"{k}_{c}"] for c in CLASSES for k in ("precision", "recall", "f1")}})
        if row.family == "L":
            reports.append(f"Experiment L | LoRA {row.backbone} | arm {row.arm}\n" +
                           classification_report(test.target, pred, labels=CLASSES, digits=4, zero_division=0))
    summary = pd.concat([summary, pd.DataFrame(values)], axis=1)
    return summary, differences(summary, samples), matrices, reports


def main():
    summary, predictions = preflight()
    opening = {"status": "started", "time": datetime.now(timezone.utc).isoformat(), "commit": git_commit(),
               "n_runs": len(summary), "runs": summary.run.tolist(), "note": "second opening of the H test set"}
    atomic_write_json(OPENING, opening)
    table = pd.read_csv(SPLIT_FILE)
    test = table.loc[table.role == "test"].reset_index(drop=True)
    if not test.target.isin(CLASSES).all():
        raise ValueError("unknown test target")
    summary, diffs, matrices, reports = compute(summary, predictions, test)
    h = pd.read_csv(RESULTS_H / "test_summary.csv").set_index("run")
    for row in summary.loc[summary.family != "L"].itertuples():
        gap = np.abs(np.array([getattr(row, c) for c in METRIC_COLUMNS]) - h.loc[row.run, METRIC_COLUMNS].to_numpy(float))
        if gap.max() > 1e-9:
            raise ValueError(f"{row.run}: recomputed H numbers differ from results/holdout/test_summary.csv ({gap.max()})")
    for run, counts in matrices.items():
        atomic_to_csv(counts.rename_axis("true").reset_index(), RESULTS_L / f"confusion_{run}.csv")
    atomic_to_csv(summary, RESULTS_L / "test_summary.csv")
    atomic_to_csv(diffs, RESULTS_L / "bootstrap_diffs.csv")
    atomic_write_text(RESULTS_L / "classification_reports.txt", "\n\n".join(r.rstrip() for r in reports) + "\n")
    from lora import report
    report.test_figures(summary, diffs, matrices)
    atomic_write_json(OPENING, {**opening, "status": "finished", "finish_time": datetime.now(timezone.utc).isoformat()})
    print(summary[["run", "method", "val_macro_f1", "test_macro_f1", "test_macro_f1_lo", "test_macro_f1_hi"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(diffs.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))


if __name__ == "__main__":
    main()
