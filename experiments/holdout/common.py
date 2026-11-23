"""Shared constants, split tables, run results and logging for Experiment H."""
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from dl.common import (CACHE, CLASSES, ROOT, SPLITS, TARGET_COL, atomic_to_csv, atomic_write_json,
                       git_commit, sha256_file)

SEED = 20261123
ROLES = ("train", "val", "test")
ARMS = ("none", "aug")
SPLIT_FILE = SPLITS / "holdout_split.csv"
RESULTS_H = ROOT / "results" / "holdout"
RUN_RESULTS = RESULTS_H / "runs"
TEST_PREDS = RESULTS_H / "test_preds"
FIG_H = ROOT / "reports" / "figures_holdout"
AUG_DIR = CACHE / "holdout_aug"
AUG_INDEX = AUG_DIR / "index.csv"
EXPERIMENT_COLUMNS = ["timestamp", "family", "model", "arm", "config_id", "epochs", "best_epoch",
                      "val_macro_f1", "minutes", "notes"]


def split_hash() -> str:
    return sha256_file(SPLIT_FILE)


def _files() -> pd.Series:
    return pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv", usecols=["image_id", "file"]).set_index("image_id")["file"]


def labelled_table(role) -> pd.DataFrame:
    """Original train or val images with targets; test rows are skipped while parsing, so their targets are never read."""
    if role not in ("train", "val"):
        raise ValueError("labelled_table only serves train and val")
    roles = pd.read_csv(SPLIT_FILE, usecols=["role"])["role"].to_numpy()
    keep = set((np.flatnonzero(roles == role) + 1).tolist()) | {0}
    table = pd.read_csv(SPLIT_FILE, skiprows=lambda line: line not in keep)
    assert (table.role == role).all()
    table["file"] = _files().loc[table.image_id].to_numpy()
    return table[["image_id", "appid", "cv_group", "file", "target"]].reset_index(drop=True)


def test_table() -> pd.DataFrame:
    """Test images in split order, without a target column."""
    table = pd.read_csv(SPLIT_FILE, usecols=["image_id", "appid", "cv_group", "role"])
    table = table.loc[table.role == "test"].reset_index(drop=True)
    table["file"] = _files().loc[table.image_id].to_numpy()
    return table[["image_id", "appid", "cv_group", "file"]]


def aug_index() -> pd.DataFrame:
    return pd.read_csv(AUG_INDEX)


def train_table(arm) -> pd.DataFrame:
    """Training rows as fed to a model: originals in split order, then (arm aug) the saved copies in index order.

    Columns: sample_id (image_id of an original, aug_id of a copy), image_id (source image), appid, cv_group,
    file (repository-relative path), target, copy (-1 for originals)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    table = labelled_table("train")
    table.insert(0, "sample_id", table.image_id.astype(str))
    table["copy"] = -1
    if arm == "none":
        return table
    copies = aug_index()
    copies = pd.DataFrame({"sample_id": copies.aug_id, "image_id": copies.image_id, "appid": copies.appid,
                           "cv_group": copies.cv_group, "file": copies.file, "target": copies.target,
                           "copy": copies["copy"]})
    return pd.concat([table, copies], ignore_index=True)


def balanced_weights(targets) -> np.ndarray:
    """Balanced class weights in CLASSES order: n / (3 * count)."""
    counts = pd.Series(targets).value_counts().reindex(CLASSES).fillna(0).to_numpy()
    if (counts == 0).any():
        raise ValueError("training part must contain all three classes")
    return len(targets) / (3 * counts)


def run_name(family, model, arm) -> str:
    return f"{family}__{model}__{arm}"


def log_experiment(family, model, arm, notes="", **values):
    path = RESULTS_H / "experiments.csv"
    row = dict.fromkeys(EXPERIMENT_COLUMNS, "")
    row.update(timestamp=datetime.now(timezone.utc).isoformat(), family=family, model=model, arm=arm, notes=notes)
    unknown = set(values) - set(EXPERIMENT_COLUMNS)
    if unknown:
        raise KeyError(f"unknown experiment columns: {sorted(unknown)}")
    row.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Append instead of rewrite: the CPU and GPU runners log at the same time.
    pd.DataFrame([row], columns=EXPERIMENT_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def write_test_preds(run, image_ids, pred, scores=None, score_kind=None):
    """Blind test predictions: image_id, pred and optional per-class scores (score_<class>) in CLASSES order."""
    expected = test_table().image_id.to_numpy()
    image_ids = np.asarray(image_ids)
    if not np.array_equal(image_ids, expected):
        raise ValueError("test prediction ids differ from the split test order")
    pred = np.asarray(pred)
    if not np.isin(pred, CLASSES).all():
        raise ValueError("unknown predicted class")
    frame = pd.DataFrame({"image_id": image_ids, "pred": pred})
    if scores is not None:
        scores = np.asarray(scores, dtype=np.float64)
        assert scores.shape == (len(image_ids), len(CLASSES))
        frame[[f"score_{c}" for c in CLASSES]] = scores
    path = TEST_PREDS / f"{run}.csv"
    atomic_to_csv(frame, path)
    return path


def write_run_result(family, model, arm, chosen, val_macro_f1, configs, minutes, extra=None):
    """One run's validation outcome. configs: list of dicts, each with at least config and val_macro_f1, in listed order."""
    run = run_name(family, model, arm)
    result = {"run": run, "family": family, "model": model, "arm": arm, "chosen": chosen,
              "val_macro_f1": float(val_macro_f1), "configs": configs, "minutes": float(minutes),
              "test_preds": f"results/holdout/test_preds/{run}.csv", "split_sha256": split_hash(),
              "finished": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(), **(extra or {})}
    atomic_write_json(RUN_RESULTS / f"{run}.json", result)
    return result


def run_done(family, model, arm) -> bool:
    run = run_name(family, model, arm)
    return (RUN_RESULTS / f"{run}.json").exists() and (TEST_PREDS / f"{run}.csv").exists()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
