"""Classical models on Experiment H's fixed train/validation split."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from dl import common as dl_common
import train

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

import features
from evaluate import metrics
from holdout import common


def feature_frame(path, id_col):
    frame = pd.read_parquet(path)
    assert list(frame.columns) == [id_col, *features.COLUMNS], f"feature column order differs: {path}"
    assert frame[id_col].is_unique, f"duplicate {id_col}: {path}"
    assert not frame[features.COLUMNS].isna().any().any(), f"NaN features: {path}"
    return frame.set_index(id_col)


def load_data(arm, directory, originals):
    if arm == "aug" and not common.AUG_INDEX.exists():
        raise FileNotFoundError("arm aug requires cache/holdout_aug/index.csv from task 01; fixture features alone do not supply the training copy table")
    table = common.train_table(arm)
    copies = table["copy"].to_numpy() >= 0
    n_copies = 754 if arm == "aug" else 0
    assert len(table) == 4768 + n_copies, f"unexpected train size: {len(table)}"
    assert int(copies.sum()) == n_copies, f"expected {n_copies} training copies"
    assert (table.loc[copies, "target"] == "dewasa").all()
    X = np.empty((len(table), len(features.COLUMNS)), dtype=np.float32)
    X[~copies] = originals.loc[table.loc[~copies, "image_id"]].to_numpy(np.float32)
    if n_copies:
        augmented = feature_frame(directory / "holdout_aug.parquet", "aug_id")
        assert len(augmented) == 754, f"expected 754 copy features, got {len(augmented)}"
        missing = set(table.loc[copies, "sample_id"]) - set(augmented.index)
        if missing:
            raise ValueError(f"copy features missing {len(missing)} training sample_ids")
        X[copies] = augmented.loc[table.loc[copies, "sample_id"]].to_numpy(np.float32)
    assert X.shape == (4768 + n_copies, len(features.COLUMNS))
    assert not np.isnan(X).any()
    return X, table.target.to_numpy()


def fit_point(pipe, point, X_train, y_train, X_val, y_val, keep=False):
    started = time.perf_counter()
    # One BLAS thread in workers and in the parent refit, so both give identical numbers.
    with threadpool_limits(limits=1):
        fitted = clone(pipe).set_params(**point).fit(X_train, y_train)
        measured = metrics(y_val, fitted.predict(X_val), common.CLASSES)
    # Workers return scores only: a grid of fitted forests would not fit in memory.
    return fitted if keep else None, measured, (time.perf_counter() - started) / 60


def run(name, arm, data, X_val, y_val, X_test, test_ids, grp, is_hog, n_jobs):
    started = time.perf_counter()
    X_train, y_train = data
    estimator = train.SPEC[name][2]()
    pipe, has_hog = train.build_pipeline(estimator, grp, is_hog, "all")
    pipe.set_params(memory=None)
    if "random_state" in estimator.get_params():
        pipe.set_params(clf__random_state=common.SEED)
    if has_hog:
        pipe.set_params(prep__hog__pca__random_state=common.SEED)
    points = list(ParameterGrid(train.full_grid(name, has_hog)))
    fitted = joblib.Parallel(n_jobs=n_jobs, backend="loky")(
        joblib.delayed(fit_point)(pipe, point, X_train, y_train, X_val, y_val)
        for point in points)
    best = max(range(len(points)), key=lambda i: fitted[i][1]["macro_f1"])
    chosen = points[best]
    # Every estimator has a fixed random state, so the refit reproduces the scored fit.
    model, measured, _ = fit_point(pipe, chosen, X_train, y_train, X_val, y_val, keep=True)
    assert measured["macro_f1"] == fitted[best][1]["macro_f1"], "refit of the chosen point differs"
    with threadpool_limits(limits=1):
        pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            scores, score_kind = model.predict_proba(X_test), "proba"
        else:
            scores, score_kind = model.decision_function(X_test), "decision"
    order = [list(model.classes_).index(label) for label in common.CLASSES]
    scores = scores[:, order]
    common.write_test_preds(common.run_name("C", name, arm), test_ids, pred, scores, score_kind)
    minutes = (time.perf_counter() - started) / 60
    configs = [{"config": point, "val_macro_f1": m["macro_f1"],
                "val_accuracy": m["accuracy"], "minutes": elapsed}
               for point, (_, m, elapsed) in zip(points, fitted)]
    common.write_run_result("C", name, arm, chosen=chosen, val_macro_f1=measured["macro_f1"],
                            configs=configs, minutes=minutes,
                            extra={"score_kind": score_kind, "n_train": len(y_train),
                                   "val_metrics": measured})
    common.log_experiment("C", name, arm, config_id=json.dumps(chosen),
                          val_macro_f1=measured["macro_f1"], minutes=minutes,
                          notes=f"{len(points)} configs")
    print(f"{name} {arm}: {len(points)} configs, chosen={json.dumps(chosen)}, "
          f"val macro F1={measured['macro_f1']:.6f}, minutes={minutes:.3f}", flush=True)


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def make_fixture(directory):
    rng = np.random.default_rng(0)
    tables = [common.labelled_table("train"), common.labelled_table("val"), common.test_table()]
    ids = pd.concat([table[["image_id"]] for table in tables], ignore_index=True)
    params = common.ROOT / "results" / "holdout" / "aug_params.csv"
    if params.exists():
        aug_ids = pd.read_csv(params, usecols=["aug_id"]).aug_id.to_list()
    else:
        adults = tables[0].loc[tables[0].target == "dewasa", "image_id"]
        aug_ids = [f"{image_id}_c{copy}" for image_id in adults for copy in (0, 1)]
    for filename, id_col, values in [("handcrafted.parquet", "image_id", ids.image_id),
                                     ("holdout_aug.parquet", "aug_id", aug_ids)]:
        frame = pd.DataFrame(rng.random((len(values), len(features.COLUMNS)), dtype=np.float32),
                             columns=features.COLUMNS)
        frame.insert(0, id_col, list(values))
        atomic_parquet(frame, directory / filename)
        print(f"wrote {directory / filename}: {frame.shape}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "make-fixture":
        parser = argparse.ArgumentParser(description="Write random feature fixtures")
        parser.add_argument("directory", type=Path)
        args = parser.parse_args(sys.argv[2:])
        make_fixture(args.directory)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(train.SPEC), default=list(train.SPEC))
    parser.add_argument("--arms", nargs="+", choices=common.ARMS, default=list(common.ARMS))
    parser.add_argument("--n-jobs", type=int, default=6)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    directory = args.fixture if args.fixture is not None else train.FEATURES
    if args.fixture is not None:
        common.RESULTS_H = args.fixture / "results"
        common.RUN_RESULTS = common.RESULTS_H / "runs"
        common.TEST_PREDS = common.RESULTS_H / "test_preds"
    pending = []
    for _, name, _, _ in train.MODEL_SPECS:
        if name not in args.models:
            continue
        for arm in common.ARMS:
            if arm not in args.arms or (name.startswith("dummy") and arm != "none"):
                continue
            if common.run_done("C", name, arm):
                print(f"{name} {arm}: skip (done)", flush=True)
            else:
                pending.append((name, arm))
    if not pending:
        return
    prepared = False
    data = {}
    failures = []
    for name, arm in pending:
        started = time.perf_counter()
        try:
            if not prepared:
                originals = feature_frame(directory / "handcrafted.parquet", "image_id")
                groups = json.loads((train.FEATURES / "feature_groups.json").read_text())
                grp = np.array([groups[c] for c in features.COLUMNS])
                is_hog = np.array([c.startswith("hog") for c in features.COLUMNS])
                val = common.labelled_table("val")
                test = common.test_table()
                assert "target" not in test.columns
                X_val = originals.loc[val.image_id].to_numpy(np.float32)
                X_test = originals.loc[test.image_id].to_numpy(np.float32)
                assert X_val.shape == (795, len(features.COLUMNS))
                assert X_test.shape == (1392, len(features.COLUMNS))
                prepared = True
            if arm not in data:
                data[arm] = load_data(arm, directory, originals)
            run(name, arm, data[arm], X_val, val.target.to_numpy(), X_test,
                test.image_id.to_numpy(), grp, is_hog, args.n_jobs)
        except Exception as exc:
            common.log_experiment("C", name, arm, notes=f"failed: {type(exc).__name__}: {exc}",
                                  minutes=(time.perf_counter() - started) / 60)
            print(f"{name} {arm}: failed: {type(exc).__name__}: {exc}", flush=True)
            failures.append(exc)
    if failures:
        raise failures[0]


if __name__ == "__main__":
    main()
