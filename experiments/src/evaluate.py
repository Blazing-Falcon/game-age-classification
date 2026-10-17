"""Metrics, confusion matrices, corrected paired t-test, game-level aggregation."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from common import CLASSES, ORDER


def metrics(y_true, y_pred, labels=CLASSES):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_f1": f.mean(),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    for i, c in enumerate(labels):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"], out[f"support_{c}"] = p[i], r[i], f[i], int(s[i])
    out["n"] = len(y_true)
    return out


def confusion(y_true, y_pred, labels=CLASSES):
    """Counts and row-normalized shares as two DataFrames (rows true, columns predicted)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    counts = pd.DataFrame(cm, index=labels, columns=labels)
    norm = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return counts, norm


def under_rating(y_true, y_pred):
    """Share predicted younger than the target (anak < remaja < dewasa), overall and per true class;
    severe means dewasa predicted as anak."""
    t = np.array([ORDER[x] for x in y_true])
    p = np.array([ORDER[x] for x in y_pred])
    out = {"under_rate": float((p < t).mean())}
    for c in CLASSES:
        m = t == ORDER[c]
        out[f"under_rate_{c}"] = float((p[m] < t[m]).mean()) if m.any() else np.nan
    m = t == ORDER["dewasa"]
    out["severe_under_rate"] = float(((p == 0) & m).sum() / m.sum()) if m.any() else np.nan
    out["severe_under_n"] = int(((p == 0) & m).sum())
    return out


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau and Bengio corrected resampled paired t-test on per-fold scores a vs b."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return {"mean_diff": float(d.mean()), "t": np.nan, "p": 1.0 if d.mean() == 0 else 0.0}
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return {"mean_diff": float(d.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), k - 1))}


# ---------------------------------------------------------------- game level
def _agg_max(P):
    return P.argmax(1).max()


def aggregate(P, rule, k=None, t=None):
    """P: (n_screenshots, 3) probabilities in CLASSES order. Returns class index."""
    if rule == "max":
        return int(P.argmax(1).max())
    if rule == "mean":
        return int(P.mean(0).argmax())
    if (P[:, 2] > t).sum() >= k:
        return 2
    if (P[:, 1] + P[:, 2] > t).sum() >= k:
        return 1
    return 0


def candidate_rules():
    rules = [("max", None, None), ("mean", None, None)]
    for k in (1, 2):
        for t in np.round(np.arange(0.10, 0.951, 0.05), 2):
            rules.append(("kt", k, float(t)))
    return rules


def game_predictions(proba_df, rule, k=None, t=None):
    """proba_df has appid, p_anak, p_remaja, p_dewasa. Returns Series appid -> class name."""
    out = {}
    for appid, g in proba_df.groupby("appid"):
        out[appid] = CLASSES[aggregate(g[["p_anak", "p_remaja", "p_dewasa"]].to_numpy(), rule, k, t)]
    return pd.Series(out)


def rule_name(rule, k, t):
    return rule if rule in ("max", "mean") else f"k={k}, t={t:.2f}"


def select_aggregation(proba_df, game_labels):
    """Evaluate every candidate on out-of-fold training games; pick best game-level macro-F1."""
    rows = []
    arr = {a: g[["p_anak", "p_remaja", "p_dewasa"]].to_numpy() for a, g in proba_df.groupby("appid")}
    ids = list(arr)
    y = game_labels.loc[ids].to_numpy()
    for rule, k, t in candidate_rules():
        pred = [CLASSES[aggregate(arr[a], rule, k, t)] for a in ids]
        m = metrics(y, pred)
        rows.append({"rule": rule, "k": k, "t": t, "name": rule_name(rule, k, t),
                     **{x: m[x] for x in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                     **under_rating(y, pred)})
    df = pd.DataFrame(rows)
    best = df.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    return df, best
