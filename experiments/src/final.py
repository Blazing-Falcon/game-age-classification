"""Checkpoint 2 and the single test run.

Order matters: the final model and the aggregation rule are fixed from development data only;
test results are computed at the very end of this script, after checkpoint_2.md is written.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import SVC

from common import ASPECTS, CLASSES, DATASET_V2, FEATURES, MODELS, ORDER, REPORTS, RESULTS, SEED, SPLITS
from evaluate import (confusion, corrected_ttest, game_predictions, metrics, select_aggregation,
                      under_rating, aggregate, rule_name)
from train import (CACHE, CV_DIR, GROUPS, MODEL_SPECS, SPEC, N_JOBS, build_pipeline, full_grid, load, log_run,
                   n_configs, ranked_models, training_arrays)


def choose_final():
    """Highest mean CV macro-F1 among image-only models; the simplest model within one SD wins."""
    r = ranked_models()
    order = {s[1]: s[0] for s in MODEL_SPECS}
    r["order"] = r["model"].map(order)
    cand = r[~r["model"].str.startswith("dummy")]
    best = cand.sort_values("mean", ascending=False).iloc[0]
    close = cand[cand["mean"] >= best["mean"] - best["sd"]].sort_values("order")
    chosen = close.iloc[0]
    why = (f"best mean macro-F1 is {best['model']} ({best['mean']:.4f}, sd {best['sd']:.4f}); "
           f"models within one sd: {', '.join(close['model'])}; simplest is {chosen['model']} (order {int(chosen['order'])}).")
    return chosen["model"], why, r


def prob_pipeline(name, params, grp, is_hog):
    pipe, _ = build_pipeline(SPEC[name][2](), grp, is_hog, "all")
    pipe.set_params(**params)
    clf = pipe.named_steps["clf"]
    if name == "linear_svc":
        pipe.set_params(clf=CalibratedClassifierCV(clf, cv=3, method="sigmoid"))
    elif name == "svc_rbf":
        clf.set_params(probability=True)
    return pipe


def proba(model, X):
    p = model.predict_proba(X)
    cls = list(model.classes_)
    return p[:, [cls.index(c) for c in CLASSES]]


def oof_game_probs(name, best_params, X_all, idx, table, grp, is_hog):
    """Out-of-fold probabilities for every screenshot of every training game."""
    folds = pd.read_csv(SPLITS / "cv_folds.csv")
    gf = pd.read_csv(SPLITS / "cv_group_folds.csv").set_index("cv_group")["fold"]
    tr_rows = idx.loc[folds["image_id"]].to_numpy()
    X_tr, y_tr = X_all[tr_rows], folds["target"].to_numpy()
    train_imgs = table[table["split"] == "train"].copy()
    train_imgs["fold"] = train_imgs["cv_group"].map(gf)
    parts = []
    for k in range(5):
        tr = np.where(folds["fold"].to_numpy() != k)[0]
        m = prob_pipeline(name, best_params[k], grp, is_hog).fit(X_tr[tr], y_tr[tr])
        sub = train_imgs[train_imgs["fold"] == k]
        P = proba(m, X_all[idx.loc[sub["image_id"]].to_numpy()])
        parts.append(sub[["image_id", "appid", "label", "status", "target", "visual_age", "fold"]]
                     .assign(p_anak=P[:, 0], p_remaja=P[:, 1], p_dewasa=P[:, 2]))
        print("oof fold", k, flush=True)
    return pd.concat(parts, ignore_index=True)


def write_ttests(final_name):
    """Corrected paired t-tests on the five outer folds: best-mean model and final model against LinearSVC and the stratified dummy."""
    r = ranked_models()
    r = r[~r["model"].str.startswith("dummy")]
    best = r.sort_values("mean", ascending=False).iloc[0]["model"]
    pairs = [(best, "linear_svc"), (best, "dummy_stratified"), (final_name, "dummy_stratified")]
    tt = []
    for a, b in dict.fromkeys(pairs):
        if a == b:
            continue
        fa, fb = (pd.read_csv(CV_DIR / f"main__{x}.folds.csv") for x in (a, b))
        tt.append({"best": a, "other": b, **corrected_ttest(fa["macro_f1"], fb["macro_f1"], fa["n_train"].iloc[0], fa["n_test"].iloc[0])})
    pd.DataFrame(tt).to_csv(RESULTS / "ttests.csv", index=False)


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def cv_tables():
    rows = []
    for _, name, _, _ in MODEL_SPECS:
        f = pd.read_csv(CV_DIR / f"main__{name}.folds.csv")
        p = pd.read_csv(CV_DIR / f"main__{name}.preds.csv")
        info = json.load(open(CV_DIR / f"main__{name}.json"))
        row = {"model": name}
        for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "balanced_accuracy"):
            row[m + "_mean"], row[m + "_sd"] = f[m].mean(), f[m].std(ddof=1)
        ur = under_rating(p["y_true"], p["y_pred"])
        row.update({k: ur[k] for k in ("under_rate", "severe_under_rate")})
        row["configs"], row["inner_fits"] = info["configs"], info["inner_fits"]
        rows.append(row)
        counts, norm = confusion(p["y_true"], p["y_pred"])
        counts.to_csv(RESULTS / f"cv_confusion_counts_{name}.csv")
        norm.to_csv(RESULTS / f"cv_confusion_norm_{name}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "cv_summary.csv", index=False)
    return df


def extras_table():
    rows = []
    for fp in sorted(CV_DIR.glob("*.json")):
        info = json.load(open(fp))
        if info["exp"] == "main":
            continue
        f = pd.read_csv(fp.with_suffix(".folds.csv"))
        labels = ["anak", "bukan_anak"] if info["exp"] == "binary" else CLASSES
        row = {"experiment": info["exp"], "model": info["model"], "target": info["target"],
               "feature_set": info["feature_set"], "configs": info["configs"]}
        for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            row[m + "_mean"], row[m + "_sd"] = f[m].mean(), f[m].std(ddof=1)
        rows.append(row)
        if info["exp"] == "binary":
            p = pd.read_csv(fp.with_suffix(".preds.csv"))
            c, n = confusion(p["y_true"], p["y_pred"], labels)
            c.to_csv(RESULTS / f"binary_confusion_counts_{info['model']}.csv")
            n.to_csv(RESULTS / f"binary_confusion_norm_{info['model']}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "extras_summary.csv", index=False)
    return df


def main():
    X, y, g, fold, grp, is_hog, folds_df = training_arrays()
    folds, image_ids, X_all, idx, cols, grp_all, is_hog_all = load()
    table = pd.read_csv(RESULTS / "image_table.csv")
    games = pd.read_csv(DATASET_V2 / "games_v2.csv")
    test_ids = set(pd.read_csv(SPLITS / "test_appids.csv")["appid"])
    table["split"] = np.where(table["appid"].isin(test_ids), "test", "train")

    # --- checkpoint 2: everything below uses development data only
    name, why, rank = choose_final()
    cv = cv_tables()
    ex = extras_table()
    info = json.load(open(CV_DIR / f"main__{name}.json"))
    oof = oof_game_probs(name, info["best_params"], X_all, idx, table, grp, is_hog)
    oof.to_csv(RESULTS / "oof_game_probs.csv", index=False)
    labels = games.set_index("appid")["label_v2"]
    labelled = labels.dropna()
    agg_df, best = select_aggregation(oof[oof["appid"].isin(labelled.index)], labelled)
    agg_df.to_csv(RESULTS / "aggregation_candidates.csv", index=False)
    best_rule = {k: (None if pd.isna(best[k]) else best[k]) for k in ("rule", "k", "t", "name")}
    json.dump({"final_model": name, "why": why, "aggregation": best_rule}, open(RESULTS / "checkpoint_2_choice.json", "w"), indent=1)

    write_ttests(name)

    n_cfg_main = int(sum(json.load(open(CV_DIR / f"main__{s[1]}.json"))["configs"] for s in MODEL_SPECS))
    n_cfg_all = int(sum(json.load(open(fp))["configs"] for fp in CV_DIR.glob("*.json")))
    show = cv[["model", "accuracy_mean", "accuracy_sd", "macro_precision_mean", "macro_recall_mean",
               "macro_f1_mean", "macro_f1_sd"]]
    ex_show = ex[["experiment", "model", "feature_set", "accuracy_mean", "macro_f1_mean", "macro_f1_sd"]]
    note_seed = ("Data: dataset_v3 (dataset_v2 labels and target rule, plus the extra screenshots of dewasa training games). "
                 "The Experiment 1 test games and their original screenshots are reused unchanged (see splits/README.md); "
                 "this is the fourth time that test set is opened.")
    (REPORTS / "checkpoint_2.md").write_text(f"""# Checkpoint 2

Written before any test result was computed. {note_seed}

## CV on the 3-class target (5 outer folds, nested grouped CV)

{md_table(show)}

## Additional experiments (best two models)

{md_table(ex_show)}

## Choice

- Final model: **{name}**. Rule: {why}
- Aggregation rule for game level, chosen on out-of-fold training games by game-level macro-F1 against label_v2:
  **{best['name']}** ({len(labelled.index.intersection(oof['appid']))} training games with a label_v2; macro-F1 {best['macro_f1']:.4f}, accuracy {best['accuracy']:.4f}). All candidates: results/aggregation_candidates.csv.
- Configurations tried: {n_cfg_main} hyperparameter configurations in the main table (x 3 inner folds x 5 outer folds),
  {n_cfg_all} across all experiments including additional ones, plus one grid search on all training images for the final fit.
""")
    print("checkpoint 2 written:", name, best_rule, flush=True)

    # --- final fit on all training images (hyperparameters from grouped 5-fold CV inside the training set)
    pipe, has_hog = build_pipeline(SPEC[name][2](), grp, is_hog, "all")
    grid = full_grid(name, has_hog)
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED),
                      n_jobs=N_JOBS, refit=True)
    gs.fit(X, y, groups=g)
    shutil.rmtree(CACHE, ignore_errors=True)
    final = gs.best_estimator_
    pm = prob_pipeline(name, gs.best_params_, grp, is_hog).fit(X, y)
    log_run("final_fit", "3-class", "all", name, {k: (v if isinstance(v, (str, type(None))) else float(v)) for k, v in gs.best_params_.items()},
            gs.best_score_, np.nan, f"grid search on all training images, 5 grouped folds; {time.time() - t0:.0f}s")
    MODELS.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "prob_pipeline": pm, "classes": CLASSES, "feature_columns": cols,
                 "model": name, "params": {k: str(v) for k, v in gs.best_params_.items()},
                 "aggregation": best_rule}, MODELS / "final_pipeline.joblib")
    json.dump({k: str(v) for k, v in gs.best_params_.items()} | {"grid_cv_macro_f1": float(gs.best_score_)},
              open(RESULTS / "final_params.json", "w"), indent=1)

    # --- test, opened once
    te = table[(table["split"] == "test")].copy()
    rows_te = idx.loc[te["image_id"]].to_numpy()
    Xte = X_all[rows_te]
    te["pred"] = final.predict(Xte)
    P = proba(pm, Xte)
    te[["p_anak", "p_remaja", "p_dewasa"]] = P
    te.to_csv(RESULTS / "test_all_images_predictions.csv", index=False)

    img = te[te["status"] == "targeted"]
    m = metrics(img["target"], img["pred"])
    m.update(under_rating(img["target"], img["pred"]))
    pd.DataFrame([m]).to_csv(RESULTS / "test_image_metrics.csv", index=False)
    c, n = confusion(img["target"], img["pred"])
    c.to_csv(RESULTS / "test_image_confusion_counts.csv"); n.to_csv(RESULTS / "test_image_confusion_norm.csv")

    # game level, against label_v2; label_visible strata from games_v2.csv (against the export label) and recomputed against label_v2
    rule = best_rule
    gp = game_predictions(te, rule["rule"], None if rule["k"] is None else int(rule["k"]), rule["t"])
    gv = games.set_index("appid")
    gdf = pd.DataFrame({"pred": gp}).join(labels.rename("label")).join(
        gv[["visual_age_v2", "direct_call", "label_visible"]]).rename(columns={"visual_age_v2": "visual_age"})
    gdf["label_visible_v2"] = (gdf["visual_age"].fillna("anak").map(ORDER) >= gdf["label"].map(ORDER)).astype(int)
    gdf.loc[gdf["label"].isna(), "label_visible_v2"] = np.nan
    gdf.to_csv(RESULTS / "test_game_predictions.csv")
    out = []
    for ref_name, ref_col, pred_col, sub in [("model vs visual_age", "visual_age", "pred", None),
                                             ("model vs label", "label", "pred", None),
                                             ("model vs label, label_visible_v2 1", "label", "pred", ("label_visible_v2", 1)),
                                             ("model vs label, label_visible_v2 0", "label", "pred", ("label_visible_v2", 0)),
                                             ("model vs label, label_visible 1", "label", "pred", ("label_visible", 1)),
                                             ("model vs label, label_visible 0", "label", "pred", ("label_visible", 0)),
                                             ("annotator direct_call vs label", "label", "direct_call", None),
                                             ("annotator visual_age vs label", "label", "visual_age", None)]:
        d = gdf.dropna(subset=[ref_col, pred_col])
        if sub:
            d = d[d[sub[0]] == sub[1]]
        mm = metrics(d[ref_col], d[pred_col])
        mm.update(under_rating(d[ref_col], d[pred_col]))
        mm["comparison"] = ref_name
        out.append(mm)
        c, n = confusion(d[ref_col], d[pred_col])
        tag = ref_name.replace(", ", "_").replace(" ", "_")
        c.to_csv(RESULTS / f"test_game_confusion_counts_{tag}.csv"); n.to_csv(RESULTS / f"test_game_confusion_norm_{tag}.csv")
    pd.DataFrame(out).to_csv(RESULTS / "test_game_metrics.csv", index=False)

    # style diagnostic on excluded anak images (all games, split by source label)
    ex_img = table[table["status"] == "excluded_anak_from_older"].copy()
    ex_img["pred"] = final.predict(X_all[idx.loc[ex_img["image_id"]].to_numpy()])
    ex_img["label"] = ex_img["label"].fillna("tanpa_label")
    sd = pd.crosstab(ex_img["label"], ex_img["pred"]).reindex(columns=CLASSES, fill_value=0)
    sd_share = sd.div(sd.sum(axis=1), axis=0)
    sd_share["n"] = sd.sum(axis=1)
    sd_share.to_csv(RESULTS / "style_diagnostic.csv")
    ex_img[["image_id", "appid", "label", "split", "pred"]].to_csv(RESULTS / "style_diagnostic_images.csv", index=False)

    # error analysis: aspect levels in misclassified test images, by true class
    rows = []
    for tc in CLASSES:
        sub = img[img["target"] == tc]
        wrong, right = sub[sub["pred"] != tc], sub[sub["pred"] == tc]
        for a in ASPECTS:
            for lvl in sorted(sub[a].dropna().unique()):
                if lvl == "none":
                    continue
                rows.append({"true_class": tc, "aspect": a, "level": lvl,
                             "n_wrong": int((wrong[a] == lvl).sum()), "n_wrong_total": len(wrong),
                             "share_wrong": (wrong[a] == lvl).mean() if len(wrong) else np.nan,
                             "share_right": (right[a] == lvl).mean() if len(right) else np.nan})
    pd.DataFrame(rows).to_csv(RESULTS / "error_aspects.csv", index=False)
    print("test done", flush=True)


if __name__ == "__main__":
    main()
