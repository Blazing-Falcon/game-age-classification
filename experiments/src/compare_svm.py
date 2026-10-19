"""SVM RBF as a post hoc comparison on the test set.

The final model stays LinearSVC; this run only reports how SVM RBF would have scored. It reuses the
final-fit procedure and the game aggregation rule fixed at checkpoint 2, so nothing here is tuned on test.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from common import MODELS, RESULTS, SEED, SPLITS
from evaluate import confusion, game_predictions, metrics, under_rating
from final import prob_pipeline, proba
from train import CACHE, N_JOBS, SPEC, build_pipeline, full_grid, load, log_run, training_arrays

NAME = "svc_rbf"


def main():
    X, y, g, fold, grp, is_hog, folds_df = training_arrays()
    folds, image_ids, X_all, idx, cols, grp_all, is_hog_all = load()
    table = pd.read_csv(RESULTS / "image_table.csv")
    games = pd.read_csv(SPLITS.parent / "dataset" / "games.csv")
    test_ids = set(pd.read_csv(SPLITS / "test_appids.csv")["appid"])
    rule = json.load(open(RESULTS / "checkpoint_2_choice.json"))["aggregation"]

    pipe, has_hog = build_pipeline(SPEC[NAME][2](), grp, is_hog, "all")
    t0 = time.time()
    gs = GridSearchCV(pipe, full_grid(NAME, has_hog), scoring="f1_macro",
                      cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED), n_jobs=N_JOBS, refit=True)
    gs.fit(X, y, groups=g)
    shutil.rmtree(CACHE, ignore_errors=True)
    pm = prob_pipeline(NAME, gs.best_params_, grp, is_hog).fit(X, y)
    params = {k: (v if isinstance(v, (str, type(None))) else float(v)) for k, v in gs.best_params_.items()}
    log_run("compare_fit", "3-class", "all", NAME, params, gs.best_score_, np.nan,
            f"post hoc comparison, grid search on all training images, 5 grouped folds; {time.time() - t0:.0f}s")
    joblib.dump({"pipeline": gs.best_estimator_, "prob_pipeline": pm, "model": NAME, "params": params},
                MODELS / "svm_rbf_pipeline.joblib")

    te = table[table["appid"].isin(test_ids)].copy()
    Xte = X_all[idx.loc[te["image_id"]].to_numpy()]
    te["pred"] = gs.best_estimator_.predict(Xte)
    te[["p_anak", "p_remaja", "p_dewasa"]] = proba(pm, Xte)

    te.to_csv(RESULTS / "test_all_images_predictions_svm_rbf.csv", index=False)

    img = te[te["status"] == "targeted"]
    m = metrics(img["target"], img["pred"]) | under_rating(img["target"], img["pred"])
    pd.DataFrame([m]).to_csv(RESULTS / "test_image_metrics_svm_rbf.csv", index=False)
    c, _ = confusion(img["target"], img["pred"])
    c.to_csv(RESULTS / "test_image_confusion_counts_svm_rbf.csv")

    ann_g = pd.read_csv(SPLITS.parent / "dataset" / "annotations_games.csv")
    ann_g = ann_g[ann_g["round"] == 1].set_index("appid")
    gp = game_predictions(te, rule["rule"], None if rule["k"] is None else int(rule["k"]), rule["t"])
    gdf = pd.DataFrame({"pred": gp}).join(games.set_index("appid")["label"]).join(ann_g[["visual_age"]])
    out = []
    for ref_name, ref_col in [("model vs visual_age", "visual_age"), ("model vs label", "label")]:
        d = gdf.dropna(subset=[ref_col, "pred"])
        out.append(metrics(d[ref_col], d["pred"]) | under_rating(d[ref_col], d["pred"]) | {"comparison": ref_name})
    pd.DataFrame(out).to_csv(RESULTS / "test_game_metrics_svm_rbf.csv", index=False)
    # paired bootstrap over test games: macro-F1 of SVM RBF minus LinearSVC, per image
    lin = pd.read_csv(RESULTS / "test_all_images_predictions.csv").set_index("image_id")["pred"]
    b = img[["image_id", "appid", "target", "pred"]].assign(lin=lambda d: d["image_id"].map(lin))
    by_game = {a: d for a, d in b.groupby("appid")}
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        s = pd.concat([by_game[a] for a in rng.choice(list(by_game), len(by_game))])
        diffs.append(metrics(s["target"], s["pred"])["macro_f1"] - metrics(s["target"], s["lin"])["macro_f1"])
    diff = {"diff": m["macro_f1"] - metrics(b["target"], b["lin"])["macro_f1"],
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}
    json.dump(params | {"grid_cv_macro_f1": float(gs.best_score_), "test_macro_f1_diff_vs_linear_svc": diff}, open(RESULTS / "svm_rbf_params.json", "w"), indent=1)
    print("svm rbf done", params, f"test image macro-F1 {m['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
