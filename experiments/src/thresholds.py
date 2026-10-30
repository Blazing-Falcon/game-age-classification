"""Post hoc: game-level aggregation with separate dewasa and remaja thresholds, for the v3 model and the v2 model.

Usage: python thresholds.py select   # training out-of-fold only; writes results/thresholds_choice.json
       python thresholds.py test     # one look at the test set with the rules fixed by `select`

A game is dewasa when at least k_d screenshots have p_dewasa > t_d; otherwise remaja when at least k_r screenshots
have p_remaja + p_dewasa > t_r; otherwise anak. The shared rule of final.py is the case k_d = k_r, t_d = t_r.
Rules are chosen on the screenshots with order_idx 0 to 4, as many per game as the test games have."""
import json
import sys

import numpy as np
import pandas as pd

from common import DATASET_V2, DATASET_V3, RESULTS, SEED
from evaluate import confusion, metrics, under_rating

REF = RESULTS / "exp1_v2_ref"
RUNS = {"v3": RESULTS, "v2": REF}
T = np.round(np.arange(0.10, 0.951, 0.05), 2)
K = (1, 2)
OUT = RESULTS / "thresholds"


def labels():
    return pd.read_csv(DATASET_V2 / "games_v2.csv").set_index("appid")["label_v2"].dropna()


def originals(df):
    order = pd.read_csv(DATASET_V3 / "images_v3.csv")[["image_id", "order_idx"]]
    df = df.merge(order, on="image_id", how="left", suffixes=("", "_v3"))
    col = "order_idx" if "order_idx" in df and df["order_idx"].notna().all() else "order_idx_v3"
    return df[df[col] < 5]


def counts(df, ids):
    """Per game: screenshots above each threshold, for p_dewasa and for p_remaja + p_dewasa."""
    pos = pd.Series(np.arange(len(ids)), index=ids)[df["appid"]].to_numpy()
    cd, cr = np.zeros((len(ids), len(T))), np.zeros((len(ids), len(T)))
    np.add.at(cd, pos, df["p_dewasa"].to_numpy()[:, None] > T)
    np.add.at(cr, pos, (df["p_remaja"] + df["p_dewasa"]).to_numpy()[:, None] > T)
    return cd, cr


def predict(cd, cr, rule):
    i, j = T.searchsorted(rule["t_d"]), T.searchsorted(rule["t_r"])
    return np.where(cd[:, i] >= rule["k_d"], "dewasa", np.where(cr[:, j] >= rule["k_r"], "remaja", "anak"))


def rules(shared_only=False):
    for k_d in K:
        for t_d in T:
            for k_r in K:
                for t_r in T:
                    if shared_only and (k_d != k_r or t_d != t_r):
                        continue
                    yield {"k_d": k_d, "t_d": float(t_d), "k_r": k_r, "t_r": float(t_r)}


def _f1_acc(y, p):
    f1 = []
    for c in ("anak", "remaja", "dewasa"):
        tp, fp, fn = ((p == c) & (y == c)).sum(), ((p == c) & (y != c)).sum(), ((p != c) & (y == c)).sum()
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1)), float((p == y).mean())


def best(cd, cr, y, shared_only=False):
    """Highest game-level macro-F1, ties broken by accuracy, then by grid order."""
    scored = [(*_f1_acc(y, predict(cd, cr, r)), r) for r in rules(shared_only)]
    f1, acc, r = max(scored, key=lambda s: (round(s[0], 10), round(s[1], 10)))
    return r, f1


def name(r):
    return f"dewasa k={r['k_d']}, t={r['t_d']:.2f}; remaja k={r['k_r']}, t={r['t_r']:.2f}"


def select():
    lab = labels()
    out = {}
    for run, path in RUNS.items():
        oof = originals(pd.read_csv(path / "oof_game_probs.csv"))
        oof = oof[oof["appid"].isin(lab.index)]
        ids = np.sort(oof["appid"].unique())
        y = lab.loc[ids].to_numpy()
        fold = oof.groupby("appid")["fold"].first().loc[ids].to_numpy()
        cd, cr = counts(oof, ids)
        res = {"n_games": len(ids)}
        for kind, shared in (("separate", False), ("shared", True)):
            rule, f1 = best(cd, cr, y, shared)
            # nested: choose on four folds, score on the fifth
            pred = np.empty(len(ids), dtype=object)
            for k in range(5):
                m = fold == k
                r_k, _ = best(cd[~m], cr[~m], y[~m], shared)
                pred[m] = predict(cd[m], cr[m], r_k)
            nm = metrics(y, pred)
            res[kind] = {"rule": rule, "name": name(rule), "oof_macro_f1_selected": f1,
                         "nested_macro_f1": nm["macro_f1"], "nested_accuracy": nm["accuracy"],
                         "nested_f1_dewasa": nm["f1_dewasa"], "nested_f1_anak": nm["f1_anak"]}
        prev = json.load(open(path / "checkpoint_2_choice.json"))["aggregation"]
        pr = {"k_d": int(prev["k"]), "t_d": prev["t"], "k_r": int(prev["k"]), "t_r": prev["t"]}
        pm = metrics(y, predict(cd, cr, pr))
        res["previous"] = {"rule": pr, "name": name(pr), "oof_macro_f1": pm["macro_f1"], "oof_accuracy": pm["accuracy"]}
        out[run] = res
        print(run, json.dumps(res, default=float), flush=True)
    OUT.mkdir(exist_ok=True)
    json.dump(json.loads(json.dumps(out, default=float)), open(OUT / "thresholds_choice.json", "w"), indent=1)


def _boot(y, a, b, n=2000):
    rng = np.random.default_rng(SEED)
    f = lambda p, s: metrics(y[s], p[s])["macro_f1"]
    vals = [(f(a, s), f(b, s)) for s in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    v = np.array(vals)
    pc = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    return pc(v[:, 0]), pc(v[:, 1]), pc(v[:, 1] - v[:, 0])


def test():
    choice = json.load(open(OUT / "thresholds_choice.json"))
    lab = labels()
    rows, out = [], {}
    for run, path in RUNS.items():
        te = pd.read_csv(path / "test_all_images_predictions.csv")
        assert (te["order_idx"] < 5).all()
        ids = np.sort(te.loc[te["appid"].isin(lab.index), "appid"].unique())
        te = te[te["appid"].isin(ids)]
        y = lab.loc[ids].to_numpy()
        cd, cr = counts(te, ids)
        preds = {}
        for kind in ("previous", "shared", "separate"):
            r = choice[run][kind]["rule"]
            p = predict(cd, cr, r)
            preds[kind] = p
            m = metrics(y, p)
            m.update(under_rating(y, p))
            c, _ = confusion(y, p)
            c.to_csv(OUT / f"test_game_confusion_{run}_{kind}.csv")
            rows.append({"model": run, "rule_kind": kind, "rule": name(r), "n": len(ids),
                         "pred_dewasa": int((p == "dewasa").sum()), "right_dewasa": int(((p == "dewasa") & (y == "dewasa")).sum()),
                         "pred_anak": int((p == "anak").sum()), "right_anak": int(((p == "anak") & (y == "anak")).sum()), **m})
        ci_prev, ci_sep, ci_diff = _boot(y, preds["previous"], preds["separate"])
        out[run] = {"ci_previous": ci_prev, "ci_separate": ci_sep, "ci_diff_separate_minus_previous": ci_diff}
        pd.DataFrame({"appid": ids, "label": y, **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
            OUT / f"test_game_predictions_{run}.csv", index=False)
    a, b = (pd.read_csv(OUT / f"test_game_predictions_{run}.csv") for run in ("v2", "v3"))
    assert (a["appid"] == b["appid"]).all()
    out["ci_diff_v3_minus_v2_separate"] = _boot(a["label"].to_numpy(), a["pred_separate"].to_numpy(), b["pred_separate"].to_numpy())[2]
    pd.DataFrame(rows).to_csv(OUT / "test_game_metrics.csv", index=False)
    json.dump(out, open(OUT / "test_bootstrap.json", "w"), indent=1)
    print(pd.DataFrame(rows)[["model", "rule_kind", "rule", "accuracy", "macro_f1", "f1_dewasa", "pred_dewasa", "right_dewasa", "pred_anak", "right_anak"]].to_string(index=False))
    print(json.dumps(out))


if __name__ == "__main__":
    {"select": select, "test": test}[sys.argv[1]]()
