"""Post hoc: separate dewasa and remaja thresholds per screenshot on the calibrated LinearSVC probabilities.

Usage: python thresholds_image.py checks   # start checks on the training out-of-fold files
       python thresholds_image.py select   # nested choice on training out-of-fold only; writes choice.json
       python thresholds_image.py gate     # writes gate.json from the nested per-fold scores
       python thresholds_image.py test     # one look at the test set with the final rule, only if gate.json allows

A screenshot is dewasa when p_dewasa > t_d; otherwise remaja when p_remaja + p_dewasa > t_r; otherwise anak.
The baseline is the reported uncalibrated LinearSVC prediction (results/cv/main__linear_svc.preds.csv)."""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score

from common import CLASSES, RESULTS, SEED, SPLITS
from evaluate import confusion, corrected_ttest, metrics

T = np.round(np.arange(0.02, 0.981, 0.02), 2)
OUT = RESULTS / "thresholds_image"
METHODS = ("rule", "baseline", "argmax_prob")
P_COLS = [f"p_{c}" for c in CLASSES]


def load_oof():
    oof = pd.read_csv(RESULTS / "oof_game_probs.csv")
    oof = oof[oof["status"] == "targeted"].reset_index(drop=True)
    base = pd.read_csv(RESULTS / "cv" / "main__linear_svc.preds.csv")
    split = pd.read_csv(SPLITS / "cv_folds.csv")
    base = base.join(split[["image_id"]], on="idx")
    m = oof.merge(base[["image_id", "y_true", "y_pred", "fold"]], on="image_id", how="left", suffixes=("", "_base"))
    return m.rename(columns={"y_pred": "pred_baseline"})


def checks():
    oof = load_oof()
    folds = pd.read_csv(RESULTS / "cv" / "main__linear_svc.folds.csv")
    out = {
        "n_targeted": len(oof),
        "class_counts": oof["target"].value_counts().reindex(CLASSES).astype(int).to_dict(),
        "fold_counts": oof["fold"].value_counts().sort_index().astype(int).to_dict(),
        "image_id_unique": bool(oof["image_id"].is_unique),
        "baseline_joined": int(oof["pred_baseline"].notna().sum()),
        "target_equal": bool((oof["target"] == oof["y_true"]).all()),
        "fold_equal": bool((oof["fold"] == oof["fold_base"]).all()),
    }
    per_fold = [metrics(d["target"], d["pred_baseline"])["macro_f1"] for _, d in oof.groupby("fold")]
    out["baseline_fold_macro_f1"] = per_fold
    out["baseline_fold_macro_f1_saved"] = folds.sort_values("fold")["macro_f1"].tolist()
    out["baseline_fold_equal"] = bool(np.allclose(per_fold, out["baseline_fold_macro_f1_saved"], atol=1e-12))
    out["baseline_mean_macro_f1"] = float(np.mean(per_fold))
    out["argmax_prob_pooled_macro_f1"] = metrics(oof["target"], argmax(oof))["macro_f1"]
    ok = (out["n_targeted"] == 5681 and out["class_counts"] == {"anak": 2653, "remaja": 2532, "dewasa": 496}
          and out["fold_counts"] == {0: 1137, 1: 1136, 2: 1136, 3: 1136, 4: 1136} and out["image_id_unique"]
          and out["baseline_joined"] == 5681 and out["target_equal"] and out["fold_equal"]
          and out["baseline_fold_equal"] and round(out["baseline_mean_macro_f1"], 4) == 0.5442
          and round(out["argmax_prob_pooled_macro_f1"], 4) == 0.4786)
    out["passed"] = bool(ok)
    print(json.dumps(out, indent=1, default=str))
    if not ok:
        sys.exit("start checks failed")
    return oof


def argmax(df):
    return np.array(CLASSES)[df[P_COLS].to_numpy().argmax(1)]


def above(df):
    """Boolean matrices (n, len(T)): p_dewasa > t and p_remaja + p_dewasa > t."""
    d = df["p_dewasa"].to_numpy()
    r = (df["p_remaja"] + df["p_dewasa"]).to_numpy()
    return d[:, None] > T, r[:, None] > T


def predict_idx(D, R, i, j):
    return np.where(D[:, i], 2, np.where(R[:, j], 1, 0))


def _f1_acc(y, p):
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return float(f1.mean()), float(tp.sum() / len(y))


def grid(D, R, y):
    """Macro-F1 and accuracy of every rule, in grid order (t_d ascending, then t_r ascending)."""
    return [(i, j, *_f1_acc(y, predict_idx(D, R, i, j))) for i in range(len(T)) for j in range(len(T))]


def best(D, R, y):
    """Highest macro-F1, ties broken by accuracy, then by grid order (max keeps the first maximum)."""
    i, j, f1, acc = max(grid(D, R, y), key=lambda s: (round(s[2], 10), round(s[3], 10)))
    return {"t_d": float(T[i]), "t_r": float(T[j])}, f1, acc


def name(r):
    return f"dewasa if p_dewasa > {r['t_d']:.2f}; else remaja if p_remaja + p_dewasa > {r['t_r']:.2f}; else anak"


def apply(df, r):
    D, R = above(df)
    return np.array(CLASSES)[predict_idx(D, R, T.searchsorted(r["t_d"]), T.searchsorted(r["t_r"]))]


def edge(r):
    return [k for k in ("t_d", "t_r") if r[k] in (T[0], T[-1])]


def row(y, p):
    m = metrics(y, p)
    m["weighted_f1"] = f1_score(y, p, labels=CLASSES, average="weighted", zero_division=0)
    return m


def log_run(step, params, mean, sd, notes):
    path = RESULTS / "experiments.csv"
    pd.DataFrame([{
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": step,
        "target": "3-class", "feature_set": "all", "model": "linear_svc", "params": json.dumps(params),
        "cv_macro_f1_mean": mean, "cv_macro_f1_sd": sd, "notes": notes}]).to_csv(path, mode="a", header=False, index=False)


def select():
    oof = checks()
    y = oof["target"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    D, R = above(oof)
    fold = oof["fold"].to_numpy()
    pred_rule = np.empty(len(oof), dtype=object)
    per_fold, rows = [], []
    for k in range(5):
        m = fold == k
        r_k, f1_sel, _ = best(D[~m], R[~m], y[~m])
        pred_rule[m] = apply(oof[m], r_k)
        per_fold.append({"fold": k, **r_k, "selection_macro_f1": f1_sel, "edge": edge(r_k)})
        d = oof[m]
        for method, p in (("rule", pred_rule[m]), ("baseline", d["pred_baseline"].to_numpy()), ("argmax_prob", argmax(d))):
            rows.append({"fold": k, "method": method, "t_d": r_k["t_d"] if method == "rule" else np.nan,
                         "t_r": r_k["t_r"] if method == "rule" else np.nan, **row(d["target"], p)})
    cv = pd.DataFrame(rows)
    keep = ["fold", "method", "t_d", "t_r", "accuracy", "macro_f1", "weighted_f1"] + [
        f"{s}_{c}" for c in CLASSES for s in ("precision", "recall", "f1", "support")]
    OUT.mkdir(exist_ok=True)
    cv[keep].to_csv(OUT / "cv_folds.csv", index=False)

    preds = {"rule": pred_rule, "baseline": oof["pred_baseline"].to_numpy(), "argmax_prob": argmax(oof)}
    for method, p in preds.items():
        confusion(oof["target"], p)[0].to_csv(OUT / f"cv_confusion_{method}.csv")
    pd.DataFrame({"image_id": oof["image_id"], "appid": oof["appid"], "fold": fold, "target": oof["target"],
                  **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(OUT / "oof_predictions.csv", index=False)

    g = pd.DataFrame(grid(D, R, y), columns=["i", "j", "macro_f1", "accuracy"])
    g.insert(0, "t_d", T[g.pop("i")])
    g.insert(1, "t_r", T[g.pop("j")])
    g.to_csv(OUT / "grid_oof.csv", index=False)
    final, f1_all, acc_all = best(D, R, y)

    nested = {mth: {"fold_macro_f1": cv.loc[cv["method"] == mth, "macro_f1"].tolist(),
                    "mean_macro_f1": float(cv.loc[cv["method"] == mth, "macro_f1"].mean()),
                    "sd_macro_f1": float(cv.loc[cv["method"] == mth, "macro_f1"].std(ddof=1)),
                    "pooled": {k: v for k, v in row(oof["target"], preds[mth]).items() if not k.startswith("support")}}
              for mth in METHODS}
    choice = {"final_rule": final, "final_rule_text": name(final), "final_rule_edge": edge(final),
              "final_rule_oof_macro_f1": f1_all, "final_rule_oof_accuracy": acc_all,
              "per_fold": per_fold, "nested": nested}
    json.dump(json.loads(json.dumps(choice, default=float)), open(OUT / "choice.json", "w"), indent=1)
    log_run("thresholds_image_select", [{"t_d": f["t_d"], "t_r": f["t_r"]} for f in per_fold],
            nested["rule"]["mean_macro_f1"], nested["rule"]["sd_macro_f1"],
            f"nested per-image two-threshold rule on calibrated OOF probs; baseline {nested['baseline']['mean_macro_f1']:.4f}; "
            f"final rule t_d={final['t_d']:.2f}, t_r={final['t_r']:.2f}")
    print(cv[["fold", "method", "t_d", "t_r", "accuracy", "macro_f1", "f1_anak", "f1_remaja", "f1_dewasa"]].to_string(index=False))
    print(json.dumps({k: choice[k] for k in ("final_rule_text", "final_rule_edge", "final_rule_oof_macro_f1")}))


def gate():
    choice = json.load(open(OUT / "choice.json"))
    folds = pd.read_csv(RESULTS / "cv" / "main__linear_svc.folds.csv").sort_values("fold")
    a = np.array(choice["nested"]["rule"]["fold_macro_f1"])
    b = np.array(choice["nested"]["baseline"]["fold_macro_f1"])
    assert np.allclose(b, folds["macro_f1"])
    n_train, n_test = int(folds["n_train"].iloc[0]), int(folds["n_test"].iloc[0])
    t = corrected_ttest(a, b, n_train, n_test)
    out = {"mean_diff": t["mean_diff"], "t": t["t"], "p": t["p"], "fold_diffs": (a - b).tolist(),
           "rule_fold_macro_f1": a.tolist(), "baseline_fold_macro_f1": b.tolist(), "n_train": n_train, "n_test": n_test,
           "rule": choice["final_rule"], "rule_text": choice["final_rule_text"],
           "criteria": "mean_diff >= 0.02 and p < 0.05 (two-sided)",
           "open_test": bool(t["mean_diff"] >= 0.02 and t["p"] < 0.05)}
    json.dump(out, open(OUT / "gate.json", "w"), indent=1)
    log_run("thresholds_image_gate", choice["final_rule"], choice["nested"]["rule"]["mean_macro_f1"],
            choice["nested"]["rule"]["sd_macro_f1"],
            f"gate: mean diff {t['mean_diff']:+.4f}, p {t['p']:.4f}, open_test {out['open_test']}")
    print(json.dumps(out, indent=1))


def _boot(df, a, b, n=2000):
    """Bootstrap over test games: macro-F1 of a, of b, and of a minus b."""
    d = df[["appid", "target"]].assign(a=a, b=b)
    by_game = {g: x for g, x in d.groupby("appid")}
    rng = np.random.default_rng(SEED)
    va, vb = [], []
    for _ in range(n):
        s = pd.concat([by_game[g] for g in rng.choice(list(by_game), len(by_game))])
        va.append(metrics(s["target"], s["a"])["macro_f1"])
        vb.append(metrics(s["target"], s["b"])["macro_f1"])
    va, vb = np.array(va), np.array(vb)
    pc = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"rule": pc(va), "baseline": pc(vb), "rule_minus_baseline": pc(va - vb),
            "point_rule": metrics(d["target"], a)["macro_f1"], "point_baseline": metrics(d["target"], b)["macro_f1"],
            "n_games": len(by_game), "n_resamples": n, "seed": SEED}


def test():
    if not json.load(open(OUT / "gate.json"))["open_test"]:
        sys.exit("gate not met: the test set stays closed")
    final = json.load(open(OUT / "choice.json"))["final_rule"]
    te = pd.read_csv(RESULTS / "test_all_images_predictions.csv")
    te = te[te["status"] == "targeted"].reset_index(drop=True)
    assert len(te) == 1274
    preds = {"rule": apply(te, final), "baseline": te["pred"].to_numpy(), "argmax_prob": argmax(te)}
    rows, reports = [], []
    for method, p in preds.items():
        m = row(te["target"], p)
        m["dewasa_correct"] = int(((p == "dewasa") & (te["target"] == "dewasa")).sum())
        m["pred_dewasa"] = int((p == "dewasa").sum())
        rows.append({"method": method, **m})
        rep = pd.DataFrame(classification_report(te["target"], p, labels=CLASSES, output_dict=True, zero_division=0)).T
        reports.append(rep.drop(index="accuracy", errors="ignore").rename_axis("class").reset_index().assign(method=method))
        confusion(te["target"], p)[0].to_csv(OUT / f"test_confusion_{method}.csv")
    pd.DataFrame(rows).to_csv(OUT / "test_metrics.csv", index=False)
    pd.concat(reports).to_csv(OUT / "test_report.csv", index=False)
    pd.DataFrame({"image_id": te["image_id"], "appid": te["appid"], "target": te["target"],
                  **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(OUT / "test_predictions.csv", index=False)
    boot = _boot(te, preds["rule"], preds["baseline"])
    json.dump(boot, open(OUT / "test_bootstrap.json", "w"), indent=1)
    log_run("thresholds_image_test", final, np.nan, np.nan,
            f"sixth test opening; test macro-F1 rule {boot['point_rule']:.4f}, baseline {boot['point_baseline']:.4f}")
    print(pd.DataFrame(rows)[["method", "accuracy", "macro_f1", "f1_anak", "f1_remaja", "f1_dewasa", "dewasa_correct"]].to_string(index=False))
    print(json.dumps(boot))


if __name__ == "__main__":
    {"checks": checks, "select": select, "gate": gate, "test": test}[sys.argv[1]]()
