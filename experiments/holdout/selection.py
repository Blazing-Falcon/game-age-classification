"""Collect the 40 planned runs into results/holdout/selection.json."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from dl.common import atomic_write_json, git_commit
from holdout.common import CLASSES, RESULTS_H, ROOT, RUN_RESULTS, read_json, run_name, split_hash, test_table

CLASSICAL = ["linear_svc", "svc_rbf", "logreg", "random_forest", "hist_gb", "knn", "gaussian_nb"]
FROZEN = ["t1_mobilenet_v3_large", "t1_resnet50", "t1_vgg16", "t1_vgg16_fc7",
          "t5_pe_core_b16", "t5_pe_core_l14_336", "r_clip_vitb16"]
FINE = ["t4_mobilenet_v3_large", "t4_resnet50", "t4_vgg16"]
ARMS = ("none", "aug")


def preregistered():
    runs = [("C", "dummy_most_frequent", "none"), ("C", "dummy_stratified", "none")]
    runs += [("C", m, a) for m in CLASSICAL for a in ARMS]
    runs += [("D", "t2_stock", a) for a in ARMS] + [("H", "t3_stock", a) for a in ARMS]
    runs += [("TL", m, a) for m in FROZEN + FINE for a in ARMS]
    return runs


def main():
    expected = preregistered()
    assert len(expected) == 40
    names = [run_name(*r) for r in expected]
    found = sorted(p.stem for p in RUN_RESULTS.glob("*.json"))
    assert sorted(names) == found, f"run results differ: missing {set(names) - set(found)}, extra {set(found) - set(names)}"
    digest = split_hash()
    test_ids = test_table().image_id.to_numpy()
    runs = []
    for (family, model, arm), name in zip(expected, names):
        result = read_json(RUN_RESULTS / f"{name}.json")
        assert (result["family"], result["model"], result["arm"]) == (family, model, arm)
        assert result["split_sha256"] == digest, f"{name}: split hash differs"
        preds = pd.read_csv(ROOT / result["test_preds"])
        assert len(preds) == 1392 and np.array_equal(preds.image_id, test_ids), f"{name}: test ids"
        assert preds.pred.isin(CLASSES).all() and not {"target", "true"} & set(preds.columns)
        runs.append({"run": name, "family": family, "model": model, "arm": arm, "chosen": result["chosen"],
                     "val_macro_f1": result["val_macro_f1"], "test_preds": result["test_preds"]})
    atomic_write_json(RESULTS_H / "selection.json", {
        "split_sha256": digest, "created": datetime.now(timezone.utc).isoformat(), "commit": git_commit(),
        "rule": "validation macro F1, ties to the first config in listed order; no refit", "runs": runs})
    print(f"selection: {len(runs)} runs, each with 1,392 blind test predictions")


if __name__ == "__main__":
    main()
