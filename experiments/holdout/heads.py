"""Frozen-feature logistic heads on Experiment H's fixed split."""
import argparse
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from holdout import common
from dl import embed
from evaluate import metrics

C_GRID = [0.0001, 0.001, 0.01, 0.1, 1]
N_COPIES = 754


def model_name(name):
    prefix = "t5" if name.startswith("pe_core_") else "r" if name == "clip_vitb16" else "t1"
    return f"{prefix}_{name}"


def copy_rows(name, manifest, index):
    """holdout.augment embeds the copies in cache/holdout_aug/index.csv order; its manifest check covers the inputs."""
    from holdout import augment

    if not augment.copy_embedding_check(name):
        raise ValueError(f"copy embedding of {name} is missing or stale")
    rows = pd.read_csv(augment.IMAGE_INDEX)
    assert np.array_equal(rows.row, np.arange(N_COPIES)), "copy row index is not sequential"
    assert np.array_equal(rows.aug_id.astype(str), index.aug_id.astype(str)), "copy embedding order differs from copy index"
    return rows


def load_embeddings(name, arm, fixture):
    directory = fixture if fixture else common.CACHE
    path = directory / f"emb_{name}.npy"
    if fixture:
        original_hash = common.sha256_file(path)
        params = None
    else:
        inputs, params = embed.embedding_spec(name)
        valid, reason = embed.embedding_check(name, inputs, params)
        if not valid:
            raise ValueError(f"original embedding failed validation: {reason}")
        original_hash = common.read_json(path.with_suffix(".manifest.json"))["content_hash"]
    original = np.load(path, mmap_mode="r")
    assert original.shape == (embed.N_ROWS, embed.DIMS[name]) and original.dtype == np.float32
    index = pd.read_csv(directory / "images_index.csv", usecols=["row", "image_id", "split"])
    assert len(index) == len(original) and index.image_id.is_unique
    assert np.array_equal(index.row, np.arange(len(original))), "original row index is not sequential"
    original_rows = pd.Series(index.row.to_numpy(), index=index.image_id)
    copies, rows, copy_hash = None, None, None
    if arm == "aug":
        index = common.aug_index()
        assert len(index) == N_COPIES and index.aug_id.is_unique
        path = directory / f"emb_{name}_holdout_aug.npy"
        if fixture:
            row_index = pd.read_csv(directory / "holdout_aug.index.csv")
            assert np.array_equal(row_index.aug_id.astype(str), index.aug_id.astype(str))
            copy_hash = common.sha256_file(path)
        else:
            manifest = common.read_json(path.with_suffix(".manifest.json"))
            assert manifest["params"] == params, "copy embedding parameters differ"
            assert manifest["inputs"]["n_rows"] == N_COPIES, "copy embedding row count differs"
            copy_hash = common.sha256_file(path)
            assert copy_hash == manifest["content_hash"], "copy embedding hash differs"
            row_index = copy_rows(name, manifest, index)
        copies = np.load(path, mmap_mode="r")
        assert copies.shape == (N_COPIES, embed.DIMS[name]) and copies.dtype == np.float32
        rows = pd.Series(np.arange(N_COPIES), index=row_index.aug_id.astype(str))
    return original, original_rows, copies, rows, original_hash, copy_hash


def materialize(table, original, original_rows, copies=None, copy_rows=None):
    is_copy = table["copy"].to_numpy() >= 0 if "copy" in table else np.zeros(len(table), dtype=bool)
    values = np.empty((len(table), original.shape[1]), dtype=np.float32)
    values[~is_copy] = original[original_rows.loc[table.loc[~is_copy, "image_id"]].to_numpy()]
    if is_copy.any():
        values[is_copy] = copies[copy_rows.loc[table.loc[is_copy, "sample_id"].astype(str)].to_numpy()]
    assert np.isfinite(values).all(), "non-finite embedding values"
    return values


def fit_point(C, X_train, y_train, X_val, y_val):
    started = time.monotonic()
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                                random_state=common.SEED))])
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X_train, y_train)
        val = metrics(y_val, pipe.predict(X_val))
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    result = {"config": {"C": C}, "val_macro_f1": float(val["macro_f1"]),
              "val_accuracy": float(val["accuracy"]), "converged": converged,
              "minutes": (time.monotonic() - started) / 60}
    return pipe, result, val


def run(name, arm, n_jobs, fixture):
    model = model_name(name)
    if common.run_done("TL", model, arm):
        print(f"{model} {arm}: skipping (done)", flush=True)
        return
    started = time.monotonic()
    original, rows, copies, copy_index, original_hash, copy_hash = load_embeddings(name, arm, fixture)
    train, val, test = common.train_table(arm), common.labelled_table("val"), common.test_table()
    assert len(train) == (4768 if arm == "none" else 5522)
    assert len(val) == 795 and len(test) == 1392 and "target" not in test
    assert int((train["copy"] >= 0).sum()) == (0 if arm == "none" else N_COPIES)
    assert np.isin(train.target, common.CLASSES).all() and np.isin(val.target, common.CLASSES).all()
    X_train = materialize(train, original, rows, copies, copy_index)
    X_val = materialize(val, original, rows)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        points = Parallel(n_jobs=n_jobs)(delayed(fit_point)(C, X_train, train.target.to_numpy(),
                                                          X_val, val.target.to_numpy()) for C in C_GRID)
    chosen = max(range(len(points)), key=lambda i: points[i][1]["val_macro_f1"])
    pipe, config, val_metrics = points[chosen]
    X_test = materialize(test, original, rows)
    with threadpool_limits(limits=1):
        pred = pipe.predict(X_test)
        scores = pipe.predict_proba(X_test)[:, [list(pipe.classes_).index(c) for c in common.CLASSES]]
    assert np.isfinite(scores).all()
    common.write_test_preds(common.run_name("TL", model, arm), test.image_id, pred, scores, "proba")
    minutes = (time.monotonic() - started) / 60
    C = config["config"]["C"]
    notes = f"{len(points)} configs; chosen converged={config['converged']}"
    common.log_experiment("TL", model, arm, config_id=f"C={C}",
                          val_macro_f1=config["val_macro_f1"], minutes=minutes, notes=notes)
    common.write_run_result("TL", model, arm, chosen={"C": C}, val_macro_f1=config["val_macro_f1"],
                            configs=[p[1] for p in points], minutes=minutes,
                            extra={"backbone": name, "embedding_hash": original_hash,
                                   "copy_embedding_hash": copy_hash, "val_metrics": val_metrics})
    print(f"{model} {arm}: {len(points)} configs, C={C}, val macro F1 {config['val_macro_f1']:.6f}, "
          f"minutes {minutes:.2f}", flush=True)


def print_counts():
    counts = dict.fromkeys(C_GRID, 0)
    for path in sorted(common.RUN_RESULTS.glob("TL__*.json")):
        result = common.read_json(path)
        if (result.get("family") == "TL" and result.get("model", "").startswith(("t1_", "t5_", "r_"))
                and common.run_done("TL", result["model"], result["arm"])):
            counts[result["chosen"]["C"]] += 1
    print("Chosen C across finished TL frozen heads:\nC        runs", flush=True)
    for C, count in counts.items():
        print(f"{C:<8g} {count}", flush=True)
    if counts[0.0001]:
        print(f"Lower grid edge C=0.0001 chosen in {counts[0.0001]} run(s).", flush=True)


def make_fixture(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    index = pd.read_csv(common.CACHE / "images_index.csv", usecols=["row", "image_id", "split"])
    common.atomic_to_csv(index, directory / "images_index.csv")
    params = common.RESULTS_H / "aug_params.csv"
    if common.AUG_INDEX.exists():
        ids = common.aug_index().aug_id.to_list()
    elif params.exists():
        ids = pd.read_csv(params, usecols=["aug_id"]).aug_id.to_list()
    else:
        train = common.labelled_table("train")
        ids = [f"{image_id}_c{copy}" for image_id in train.loc[train.target == "dewasa", "image_id"]
               for copy in (0, 1)]
    assert len(ids) == N_COPIES
    common.atomic_to_csv(pd.DataFrame({"row": np.arange(N_COPIES), "aug_id": ids}),
                         directory / "holdout_aug.index.csv")
    for suffix, n_rows in (("", embed.N_ROWS), ("_holdout_aug", N_COPIES)):
        path = directory / f"emb_{name}{suffix}.npy"
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.save(stream, rng.standard_normal((n_rows, embed.DIMS[name]), dtype=np.float32))
        os.replace(temporary, path)
    print(f"fixture: {name}, originals {(embed.N_ROWS, embed.DIMS[name])}, copies {(N_COPIES, embed.DIMS[name])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["make-fixture"]:
        parser.add_argument("command", choices=["make-fixture"])
        parser.add_argument("directory", type=Path)
        parser.add_argument("--backbone", choices=embed.BACKBONE_NAMES, required=True)
        args = parser.parse_args()
        make_fixture(args.directory, args.backbone)
        return 0
    parser.add_argument("--backbones", nargs="+", choices=embed.BACKBONE_NAMES, default=embed.BACKBONE_NAMES)
    parser.add_argument("--arms", nargs="+", choices=common.ARMS, default=common.ARMS)
    parser.add_argument("--n-jobs", type=int, default=5)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.n_jobs == 0:
        parser.error("--n-jobs must not be zero")
    if args.fixture:
        common.RESULTS_H = args.fixture / "results"
        common.RUN_RESULTS = common.RESULTS_H / "runs"
        common.TEST_PREDS = common.RESULTS_H / "test_preds"
    failed = False
    for name in embed.BACKBONE_NAMES:
        if name not in args.backbones:
            continue
        for arm in common.ARMS:
            if arm not in args.arms:
                continue
            started = time.monotonic()
            try:
                run(name, arm, args.n_jobs, args.fixture)
            except Exception as error:
                failed = True
                message = f"failed: {type(error).__name__}: {error}"
                common.log_experiment("TL", model_name(name), arm, notes=message,
                                      minutes=(time.monotonic() - started) / 60)
                print(f"{model_name(name)} {arm}: {message}", file=sys.stderr, flush=True)
    print_counts()
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
