"""Nested, grouped cross-validation of classical models on handcrafted features.

Usage: python train.py cv | extras | final
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from common import CLASSES, FEATURES, MODELS, RESULTS, SEED, SPLITS
from evaluate import metrics

N_JOBS = 4
PCA_GRID = [50, 100, 200]
CV_DIR = RESULTS / "cv"
CACHE = RESULTS.parent / ".cache"

# order, name, estimator factory, grid (without the PCA entry)
MODEL_SPECS = [
    (0, "dummy_most_frequent", lambda: DummyClassifier(strategy="most_frequent"), {}),
    (0, "dummy_stratified", lambda: DummyClassifier(strategy="stratified", random_state=SEED), {}),
    (1, "linear_svc", lambda: LinearSVC(class_weight="balanced", dual="auto", max_iter=5000, random_state=SEED),
     {"clf__C": [0.01, 0.1, 1, 10]}),
    (2, "svc_rbf", lambda: SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
     {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.001, 0.01]}),
    (3, "logreg", lambda: LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED),
     {"clf__C": [0.01, 0.1, 1, 10]}),
    (4, "random_forest", lambda: RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
     {"clf__n_estimators": [300, 600], "clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 5]}),
    (5, "hist_gb", lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
     {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [None, 6]}),
    (6, "knn", lambda: KNeighborsClassifier(),
     {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["uniform", "distance"]}),
    (7, "gaussian_nb", lambda: GaussianNB(), {}),
]
SPEC = {s[1]: s for s in MODEL_SPECS}
GROUPS = ["color", "texture", "edge", "global"]


def load():
    """Training images (targeted, training games) with features, in cv_folds.csv order."""
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    feats = pd.read_parquet(FEATURES / "handcrafted.parquet")
    groups = json.load(open(FEATURES / "feature_groups.json"))
    cols = [c for c in feats.columns if c != "image_id"]
    grp = np.array([groups[c] for c in cols])
    is_hog = np.array([c.startswith("hog") for c in cols])
    idx = pd.Series(np.arange(len(feats)), index=feats["image_id"])
    X_all = feats[cols].to_numpy(np.float32)
    return folds, feats["image_id"], X_all, idx, cols, grp, is_hog


def build_pipeline(estimator, grp, is_hog, feature_set):
    """Standard scaling on non-HOG columns of the chosen groups; scaler + PCA on HOG columns."""
    use = np.isin(grp, GROUPS) if feature_set == "all" else (grp == feature_set)
    if feature_set == "edge":  # edge group contains the HOG columns
        use = grp == "edge"
    num = np.where(use & ~is_hog)[0].tolist()
    hog = np.where(use & is_hog)[0].tolist()
    tr = []
    if num:
        tr.append(("num", StandardScaler(), num))
    if hog:
        tr.append(("hog", Pipeline([("scale", StandardScaler()), ("pca", PCA(random_state=SEED))]), hog))
    prep = ColumnTransformer(tr, remainder="drop")
    pipe = Pipeline([("prep", prep), ("clf", estimator)], memory=str(CACHE))
    return pipe, bool(hog)


def full_grid(name, has_hog):
    grid = dict(SPEC[name][3])
    if name.startswith("dummy"):
        return grid
    if has_hog:
        grid["prep__hog__pca__n_components"] = PCA_GRID
    return grid


def n_configs(grid):
    return int(np.prod([len(v) for v in grid.values()])) if grid else 1


def inner_cv():
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)


def log_run(step, target, feature_set, model, params, mean, sd, notes):
    path = RESULTS / "experiments.csv"
    row = pd.DataFrame([{
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": step,
        "target": target, "feature_set": feature_set, "model": model,
        "params": json.dumps(params), "cv_macro_f1_mean": mean, "cv_macro_f1_sd": sd, "notes": notes}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def with_extra(X, y, g, extra, keep):
    """Training rows plus the extra rows (augmented copies) whose source is in the training part.
    Inner CV splits are made on the original rows as without extras; each extra row joins the inner training
    part that holds its cv_group, so inner and outer validation parts only hold original screenshots."""
    Xe, ye, ge = (a[keep] for a in extra[:3])
    n = len(y)
    splits = []
    for itr, ite in inner_cv().split(X, y, groups=g):
        splits.append((np.concatenate([itr, n + np.where(np.isin(ge, g[itr]))[0]]), ite))
    return np.vstack([X, Xe]), np.concatenate([y, ye]), splits


def nested_cv(name, X, y, grp_ids, fold, grp, is_hog, feature_set="all", labels=CLASSES,
              undersample=False, extra=None):
    """Outer loop over the development folds; GridSearchCV with grouped 3-fold CV inside.
    extra: optional (X, y, cv_group, fold) of rows that are only ever added to training parts."""
    pipe0, has_hog = build_pipeline(SPEC[name][2](), grp, is_hog, feature_set)
    grid = full_grid(name, has_hog)
    fold_rows, preds, best_params = [], [], []
    rng = np.random.RandomState(SEED)
    for k in range(5):
        tr = np.where(fold != k)[0]
        te = np.where(fold == k)[0]
        if undersample:  # anak down to the remaja count, training part only
            n_min = (y[tr] == "remaja").sum()
            anak = tr[y[tr] == "anak"]
            keep = np.concatenate([tr[y[tr] != "anak"], rng.choice(anak, n_min, replace=False)])
            tr = np.sort(keep)
        pipe, _ = build_pipeline(SPEC[name][2](), grp, is_hog, feature_set)
        if extra is not None:
            X_tr, y_tr, splits = with_extra(X[tr], y[tr], grp_ids[tr], extra, extra[3] != k)
        else:
            X_tr, y_tr, splits = X[tr], y[tr], inner_cv()
        if grid:
            gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=splits, n_jobs=N_JOBS, refit=True)
            gs.fit(X_tr, y_tr, groups=None if extra is not None else grp_ids[tr])
            model, bp = gs.best_estimator_, gs.best_params_
        else:
            model = pipe.fit(X_tr, y_tr)
            bp = {}
        yp = model.predict(X[te])
        m = metrics(y[te], yp, labels)
        m.update(fold=k, n_train=len(tr), n_test=len(te), n_train_extra=len(y_tr) - len(tr))
        fold_rows.append(m)
        best_params.append({kk: (None if v is None else (v if isinstance(v, str) else float(v) if isinstance(v, float) else int(v)))
                            for kk, v in bp.items()})
        preds.append(pd.DataFrame({"idx": te, "y_true": y[te], "y_pred": yp, "fold": k}))
    return pd.DataFrame(fold_rows), pd.concat(preds), best_params, grid


def run_experiment(exp, name, target, feature_set, X, y, grp_ids, fold, grp, is_hog,
                   labels=CLASSES, undersample=False, step="cv", extra=None, cv_dir=CV_DIR):
    out = cv_dir / f"{exp}__{name}"
    if (out.with_suffix(".json")).exists():
        print("skip (done)", exp, name, flush=True)
        return
    t0 = time.time()
    try:
        folds_df, preds, bp, grid = nested_cv(name, X, y, grp_ids, fold, grp, is_hog, feature_set, labels, undersample, extra)
    except Exception as e:  # failures are logged as runs too
        log_run(step, target, feature_set, name, {}, np.nan, np.nan, f"FAILED: {e!r}")
        raise
    mean, sd = folds_df["macro_f1"].mean(), folds_df["macro_f1"].std(ddof=1)
    cfg = n_configs(grid)
    info = {"exp": exp, "model": name, "target": target, "feature_set": feature_set, "undersample": undersample,
            "configs": cfg, "inner_fits": cfg * 3 * 5, "seconds": time.time() - t0,
            "best_params": bp, "grid": {k: [None if v is None else v for v in vs] for k, vs in grid.items()}}
    folds_df.to_csv(out.with_suffix(".folds.csv"), index=False)
    preds.to_csv(out.with_suffix(".preds.csv"), index=False)
    json.dump(info, open(out.with_suffix(".json"), "w"), indent=1)
    log_run(step, target, feature_set, name, bp, mean, sd,
            f"{cfg} configs x 3 inner x 5 outer; {info['seconds']:.0f}s" + ("; undersampled anak" if undersample else ""))
    print(f"{exp} {name}: macro-F1 {mean:.4f} +- {sd:.4f} ({info['seconds']:.0f}s)", flush=True)
    shutil.rmtree(CACHE, ignore_errors=True)


def training_arrays():
    folds, image_ids, X_all, idx, cols, grp, is_hog = load()
    rows = idx.loc[folds["image_id"]].to_numpy()
    X = X_all[rows]
    y = folds["target"].to_numpy()
    return X, y, folds["cv_group"].to_numpy(), folds["fold"].to_numpy(), grp, is_hog, folds


def main_cv():
    X, y, g, fold, grp, is_hog, _ = training_arrays()
    CV_DIR.mkdir(parents=True, exist_ok=True)
    for order, name, _, _ in MODEL_SPECS:
        run_experiment("main", name, "3-class", "all", X, y, g, fold, grp, is_hog)


def ranked_models():
    rows = []
    for _, name, _, _ in MODEL_SPECS:
        f = pd.read_csv(CV_DIR / f"main__{name}.folds.csv")
        rows.append((name, f["macro_f1"].mean(), f["macro_f1"].std(ddof=1)))
    return pd.DataFrame(rows, columns=["model", "mean", "sd"])


def extras():
    X, y, g, fold, grp, is_hog, _ = training_arrays()
    r = ranked_models()
    top2 = r[~r["model"].str.startswith("dummy")].sort_values("mean", ascending=False)["model"].head(2).tolist()
    print("top two:", top2, flush=True)
    yb = np.where(y == "anak", "anak", "bukan_anak")
    for name in top2:
        run_experiment("binary", name, "binary anak vs bukan anak", "all", X, yb, g, fold, grp, is_hog,
                       labels=["anak", "bukan_anak"], step="binary")
        for fs in GROUPS:
            run_experiment(f"ablation_{fs}", name, "3-class", fs, X, y, g, fold, grp, is_hog, step="ablation")
        run_experiment("balanced_subset", name, "3-class", "all", X, y, g, fold, grp, is_hog,
                       undersample=True, step="balanced_subset")
    json.dump(top2, open(RESULTS / "top2_models.json", "w"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"cv": main_cv, "extras": extras}[cmd]()
