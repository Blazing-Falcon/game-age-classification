"""Experiment 1 v4: augmented copies of the dewasa training screenshots, added to training parts only.

Usage: python augment.py features   # features/augmented.parquet and results/augment/params.csv
       python augment.py cv         # nested CV: v3 check, duplicate control (dup) and augmentation (aug)
       python augment.py games      # out-of-fold game probabilities and the two-threshold game rule per arm
       python augment.py gate       # comparison with v3 and the test gate (results/augment/gate.json)

Each targeted dewasa screenshot of the CV folds (splits/cv_folds.csv) gets two copies. Copy 0 is flipped
horizontally, copy 1 is not; both get a crop that keeps 85 to 100% of the area (same aspect ratio, resized back),
brightness and contrast changes within +-10% and JPEG recompression at quality 75 to 95. The duplicate control adds
the same number of rows as exact copies of the original features. A copy keeps the fold and cv_group of its source,
is added only to training parts (outer and inner), and never to a validation part or the test set.

Test gate, fixed before any v4 result: the final model of the aug arm (choose_final rule of final.py) must beat the
v3 final model (linear_svc) by at least 0.02 mean macro-F1 over the same five outer folds, with corrected paired
t-test p < 0.05. Otherwise the test set stays closed and v4 reports CV only."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import CLASSES, DATASET_V2, FEATURES, RESULTS, ROOT, SEED, SPLITS
from evaluate import corrected_ttest, metrics
from features import COLUMNS, extract_bgr

OUT = RESULTS / "augment"
CV = OUT / "cv"
COPIES = 2
ARMS = ("dup", "aug")
MODELS = ["linear_svc", "svc_rbf", "logreg", "random_forest", "hist_gb", "knn", "gaussian_nb"]
GATE_DIFF, GATE_P = 0.02, 0.05


def draw_params():
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    src = folds[folds["target"] == "dewasa"].reset_index(drop=True)
    files = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv").set_index("image_id")["file"]
    rng = np.random.default_rng(SEED)
    rows = []
    for _, r in src.iterrows():
        for c in range(COPIES):
            rows.append({"image_id": r["image_id"], "copy": c, "appid": r["appid"], "cv_group": r["cv_group"],
                         "fold": r["fold"], "target": r["target"], "file": files[r["image_id"]], "flip": int(c == 0),
                         "area": rng.uniform(0.85, 1.0), "x0": rng.uniform(), "y0": rng.uniform(),
                         "brightness": rng.uniform(-0.1, 0.1), "contrast": rng.uniform(-0.1, 0.1),
                         "jpeg_quality": int(rng.integers(75, 96))})
    return pd.DataFrame(rows)


def transform(bgr, p):
    h, w = bgr.shape[:2]
    if p["flip"]:
        bgr = bgr[:, ::-1]
    s = np.sqrt(p["area"])
    ch, cw = int(round(h * s)), int(round(w * s))
    y, x = int(p["y0"] * (h - ch)), int(p["x0"] * (w - cw))
    bgr = cv2.resize(np.ascontiguousarray(bgr[y:y + ch, x:x + cw]), (w, h), interpolation=cv2.INTER_LINEAR)
    f = bgr.astype(np.float32)
    f = (f - f.mean()) * (1 + p["contrast"]) + f.mean()
    f = f * (1 + p["brightness"])
    bgr = np.clip(np.round(f), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _work(p):
    return extract_bgr(transform(cv2.imread(str(ROOT / p["file"]), cv2.IMREAD_COLOR), p))


def features(workers=4):
    """Augmented copies live in memory only; only their features are written."""
    params = draw_params()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_work, params.to_dict("records"), chunksize=16))
    df = pd.DataFrame(np.vstack(rows), columns=COLUMNS)
    df.insert(0, "copy", params["copy"].values)
    df.insert(0, "image_id", params["image_id"].values)
    df.to_parquet(FEATURES / "augmented.parquet", index=False)
    OUT.mkdir(parents=True, exist_ok=True)
    params.drop(columns="file").to_csv(OUT / "params.csv", index=False)
    feature_change(df)


def feature_change(aug):
    """How far a copy moves from its source, per feature group, in units of the training SD of each feature."""
    groups = json.load(open(FEATURES / "feature_groups.json"))
    base = pd.read_parquet(FEATURES / "handcrafted.parquet").set_index("image_id")
    tr = base.loc[pd.read_csv(SPLITS / "cv_folds.csv")["image_id"], COLUMNS]
    sd = tr.std().replace(0, np.nan)
    src = base.loc[aug["image_id"], COLUMNS].to_numpy()
    z = np.abs(aug[COLUMNS].to_numpy() - src) / sd.to_numpy()
    # reference: distance between two different dewasa screenshots of the same game
    d = pd.read_csv(SPLITS / "cv_folds.csv")
    d = d[d["target"] == "dewasa"]
    pairs = d.groupby("appid")["image_id"].apply(list)
    pairs = [(v[0], v[1]) for v in pairs if len(v) > 1]
    zp = np.abs(base.loc[[a for a, _ in pairs], COLUMNS].to_numpy() - base.loc[[b for _, b in pairs], COLUMNS].to_numpy()) / sd.to_numpy()
    grp = np.array([groups[c] for c in COLUMNS])
    rows = []
    for g in ["color", "texture", "edge", "global"]:
        m = grp == g
        rows.append({"group": g, "n_features": int(m.sum()),
                     "copy0_flip": float(np.nanmean(z[aug["copy"].to_numpy() == 0][:, m])),
                     "copy1_no_flip": float(np.nanmean(z[aug["copy"].to_numpy() == 1][:, m])),
                     "other_screenshot_same_game": float(np.nanmean(zp[:, m]))})
    rows.append({"group": "all", "n_features": len(COLUMNS), "copy0_flip": float(np.nanmean(z[aug["copy"].to_numpy() == 0])),
                 "copy1_no_flip": float(np.nanmean(z[aug["copy"].to_numpy() == 1])), "other_screenshot_same_game": float(np.nanmean(zp))})
    pd.DataFrame(rows).assign(n_pairs=len(pairs)).to_csv(OUT / "feature_change.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def extra_rows(arm, X_all, idx):
    """(X, y, cv_group, fold) of the rows an arm adds; dup repeats the source features."""
    params = pd.read_csv(OUT / "params.csv")
    if arm == "aug":
        aug = pd.read_parquet(FEATURES / "augmented.parquet")
        assert (aug["image_id"].to_numpy() == params["image_id"].to_numpy()).all()
        X = aug[COLUMNS].to_numpy(np.float32)
    else:
        X = X_all[idx.loc[params["image_id"]].to_numpy()]
    return X, params["target"].to_numpy(), params["cv_group"].to_numpy(), params["fold"].to_numpy()


def cv():
    from train import load, run_experiment, training_arrays
    X, y, g, fold, grp, is_hog, folds = training_arrays()
    _, _, X_all, idx, _, _, _ = load()
    CV.mkdir(parents=True, exist_ok=True)
    # regenerated features reproduce the v3 run
    run_experiment("v3check", "linear_svc", "3-class", "all", X, y, g, fold, grp, is_hog, step="v4_check", cv_dir=CV)
    a = pd.read_csv(CV / "v3check__linear_svc.folds.csv")["macro_f1"].to_numpy()
    b = pd.read_csv(RESULTS / "cv" / "main__linear_svc.folds.csv")["macro_f1"].to_numpy()
    assert np.allclose(a, b, atol=1e-9), (a, b)
    for arm in ARMS:
        extra = extra_rows(arm, X_all, idx)
        for name in MODELS:
            run_experiment(arm, name, "3-class", "all", X, y, g, fold, grp, is_hog, step=f"v4_{arm}", extra=extra, cv_dir=CV)


def choose(arm):
    """choose_final of final.py on one arm (v3: results/cv main)."""
    from train import MODEL_SPECS
    order = {s[1]: s[0] for s in MODEL_SPECS}
    rows = []
    for name in MODELS:
        f = pd.read_csv(RESULTS / "cv" / f"main__{name}.folds.csv" if arm == "v3" else CV / f"{arm}__{name}.folds.csv")
        rows.append((name, f["macro_f1"].mean(), f["macro_f1"].std(ddof=1), order[name]))
    r = pd.DataFrame(rows, columns=["model", "mean", "sd", "order"])
    best = r.sort_values("mean", ascending=False).iloc[0]
    return r[r["mean"] >= best["mean"] - best["sd"]].sort_values("order").iloc[0]["model"], r


def folds_of(arm, name):
    return pd.read_csv(RESULTS / "cv" / f"main__{name}.folds.csv" if arm == "v3" else CV / f"{arm}__{name}.folds.csv")


def games():
    """Out-of-fold probabilities of the arm's final model on order_idx 0 to 4 screenshots of all training games,
    then the two-threshold rule chosen on four folds and scored on the fifth (thresholds.py)."""
    from final import prob_pipeline, proba
    from thresholds import best, counts, labels, name as rule_name, originals, predict
    from train import load, training_arrays
    X, y, g, fold, grp, is_hog, folds = training_arrays()
    _, _, X_all, idx, _, _, _ = load()
    table = pd.read_csv(RESULTS / "image_table.csv")
    test_ids = set(pd.read_csv(SPLITS / "test_appids.csv")["appid"])
    gf = pd.read_csv(SPLITS / "cv_group_folds.csv").set_index("cv_group")["fold"]
    train_imgs = table[~table["appid"].isin(test_ids)].copy()
    train_imgs["fold"] = train_imgs["cv_group"].map(gf)
    lab = labels()
    out = {}
    for arm in ("v3",) + ARMS:
        name, _ = choose(arm)
        if arm == "v3":
            oof = pd.read_csv(RESULTS / "oof_game_probs.csv")
        else:
            bp = json.load(open(CV / f"{arm}__{name}.json"))["best_params"]
            extra = extra_rows(arm, X_all, idx)
            parts = []
            for k in range(5):
                tr = fold != k
                keep = extra[3] != k
                m = prob_pipeline(name, bp[k], grp, is_hog).fit(np.vstack([X[tr], extra[0][keep]]), np.concatenate([y[tr], extra[1][keep]]))
                sub = train_imgs[train_imgs["fold"] == k]
                P = proba(m, X_all[idx.loc[sub["image_id"]].to_numpy()])
                parts.append(sub[["image_id", "appid", "fold"]].assign(p_anak=P[:, 0], p_remaja=P[:, 1], p_dewasa=P[:, 2]))
            oof = pd.concat(parts, ignore_index=True)
            oof.to_csv(OUT / f"oof_game_probs_{arm}.csv", index=False)
        oof = originals(oof)
        oof = oof[oof["appid"].isin(lab.index)]
        ids = np.sort(oof["appid"].unique())
        yg = lab.loc[ids].to_numpy()
        gfold = oof.groupby("appid")["fold"].first().loc[ids].to_numpy()
        cd, cr = counts(oof, ids)
        rule, f1 = best(cd, cr, yg)
        pred = np.empty(len(ids), dtype=object)
        per_fold = []
        for k in range(5):
            m = gfold == k
            r_k, _ = best(cd[~m], cr[~m], yg[~m])
            pred[m] = predict(cd[m], cr[m], r_k)
            per_fold.append(metrics(yg[m], pred[m])["macro_f1"])
        nm = metrics(yg, pred)
        out[arm] = {"model": name, "n_games": len(ids), "rule": rule, "name": rule_name(rule), "oof_macro_f1_selected": f1,
                    "nested_macro_f1": nm["macro_f1"], "nested_accuracy": nm["accuracy"], "nested_f1_dewasa": nm["f1_dewasa"],
                    "nested_f1_remaja": nm["f1_remaja"], "nested_f1_anak": nm["f1_anak"], "nested_fold_macro_f1": per_fold,
                    "pred_dewasa": int((pred == "dewasa").sum()), "right_dewasa": int(((pred == "dewasa") & (yg == "dewasa")).sum()),
                    "n_dewasa": int((yg == "dewasa").sum())}
        print(arm, json.dumps(out[arm], default=float), flush=True)
    json.dump(json.loads(json.dumps(out, default=float)), open(OUT / "games_cv.json", "w"), indent=1)


def gate():
    rows = []
    for name in MODELS:
        v3 = folds_of("v3", name)
        row = {"model": name, "v3_mean": v3["macro_f1"].mean(), "v3_f1_dewasa": v3["f1_dewasa"].mean()}
        for arm in ARMS:
            f = folds_of(arm, name)
            assert (f["n_test"].to_numpy() == v3["n_test"].to_numpy()).all()
            t = corrected_ttest(f["macro_f1"], v3["macro_f1"], v3["n_train"].iloc[0], v3["n_test"].iloc[0])
            row |= {f"{arm}_mean": f["macro_f1"].mean(), f"{arm}_sd": f["macro_f1"].std(ddof=1),
                    f"{arm}_f1_dewasa": f["f1_dewasa"].mean(), f"{arm}_recall_dewasa": f["recall_dewasa"].mean(),
                    f"{arm}_minus_v3": t["mean_diff"], f"{arm}_p": t["p"]}
        t = corrected_ttest(folds_of("aug", name)["macro_f1"], folds_of("dup", name)["macro_f1"], v3["n_train"].iloc[0], v3["n_test"].iloc[0])
        row |= {"v3_recall_dewasa": v3["recall_dewasa"].mean(), "aug_minus_dup": t["mean_diff"], "aug_vs_dup_p": t["p"]}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cv_comparison.csv", index=False)
    finals = {arm: choose(arm)[0] for arm in ("v3",) + ARMS}
    v3 = folds_of("v3", finals["v3"])
    res = {"final_models": finals}
    for arm in ARMS:
        f = folds_of(arm, finals[arm])
        t = corrected_ttest(f["macro_f1"], v3["macro_f1"], v3["n_train"].iloc[0], v3["n_test"].iloc[0])
        res[arm] = {"mean": f["macro_f1"].mean(), "v3_mean": v3["macro_f1"].mean(), **t,
                    "fold_diffs": (f["macro_f1"] - v3["macro_f1"]).tolist()}
    res["rule"] = f"aug final model minus v3 final model >= {GATE_DIFF} and corrected t-test p < {GATE_P}"
    res["open_test"] = bool(res["aug"]["mean_diff"] >= GATE_DIFF and res["aug"]["p"] < GATE_P)
    json.dump(json.loads(json.dumps(res, default=float)), open(OUT / "gate.json", "w"), indent=1)
    print(df.round(4).to_string(index=False))
    print(json.dumps(res, default=float, indent=1))


def samples(n=3):
    """results/augment/contoh_data: three dewasa training screenshots and their two copies, before (source and
    transform parameters) and after feature extraction; kamus_kolom.csv as in sample_data.py."""
    from sample_data import OUT as KAMUS
    params = pd.read_csv(OUT / "params.csv")
    ids = params["image_id"].drop_duplicates().head(n).tolist()
    p = params[params["image_id"].isin(ids)]
    table = pd.read_csv(RESULTS / "image_table.csv").set_index("image_id")
    orig = table.loc[ids, ["appid", "cv_group", "file", "target"]].reset_index().assign(copy="asli")
    before = pd.concat([orig, p.assign(file=table.loc[p["image_id"], "file"].values)[
        ["image_id", "appid", "cv_group", "file", "target", "copy", "flip", "area", "x0", "y0", "brightness", "contrast", "jpeg_quality"]]])
    before["fold"] = before["image_id"].map(params.groupby("image_id")["fold"].first())
    before = before.sort_values(["image_id", "copy"], key=lambda s: s.map(lambda v: -1 if v == "asli" else v)).reset_index(drop=True)
    base = pd.read_parquet(FEATURES / "handcrafted.parquet").set_index("image_id").loc[ids, COLUMNS].reset_index().assign(copy="asli")
    aug = pd.read_parquet(FEATURES / "augmented.parquet")
    after = pd.concat([base, aug[aug["image_id"].isin(ids)]]).sort_values(["image_id", "copy"], key=lambda s: s.map(lambda v: -1 if v == "asli" else v))
    after = after[["image_id", "copy"] + COLUMNS]
    d = OUT / "contoh_data"
    d.mkdir(parents=True, exist_ok=True)
    before.to_csv(d / "sebelum.csv", index=False)
    after.to_csv(d / "sesudah.csv", index=False)
    pd.read_csv(KAMUS / "kamus_kolom.csv").to_csv(d / "kamus_kolom.csv", index=False)
    print(before.to_string(), after.shape)


if __name__ == "__main__":
    {"features": features, "cv": cv, "games": games, "gate": gate, "samples": samples}[sys.argv[1]]()
