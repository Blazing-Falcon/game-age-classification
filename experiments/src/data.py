"""Working image table, target rule, game-level split and CV folds."""
import hashlib
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import ASPECTS, CLASSES, DATASET, RESULTS, SEED, SPLITS

EXPECTED = {
    "games": 3056, "images": 15243, "annotations": 15243,
    "anak": 3683, "remaja": 2806, "dewasa": 252, "targeted": 6741,
    "targeted_games": 2185, "targeted_groups": 1149,
    "excluded_anak_from_older": 6826, "excluded_empty": 1676,
}


def load_tables():
    games = pd.read_csv(DATASET / "games.csv")
    images = pd.read_csv(DATASET / "images.csv")
    ann_i = pd.read_csv(DATASET / "annotations_images.csv")
    ann_g = pd.read_csv(DATASET / "annotations_games.csv")
    return games, images, ann_i, ann_g


def build_table():
    """images.csv joined to round 1 annotations, game label and cv_group, with the target."""
    games, images, ann_i, ann_g = load_tables()
    ann1 = ann_i[ann_i["round"] == 1]
    t = images[["image_id", "appid", "order_idx", "file"]].merge(
        ann1[["image_id", "visual_age"] + ASPECTS], on="image_id", how="left")
    t = t.merge(games[["appid", "label", "cv_group"]], on="appid", how="left")
    t["status"] = "targeted"
    empty = t["visual_age"].isna()
    older_anak = (t["visual_age"] == "anak") & (t["label"] != "anak")
    t.loc[empty, "status"] = "excluded_empty"
    t.loc[older_anak, "status"] = "excluded_anak_from_older"
    t["target"] = np.where(t["status"] == "targeted", t["visual_age"], None)
    return t, games, ann_g, {"images": len(images), "annotations": len(ann1)}


def count_table(t, games, n):
    tg = t[t["status"] == "targeted"]
    counts = {
        "games": len(games), "images": n["images"], "annotations": n["annotations"],
        "anak": int((tg["target"] == "anak").sum()),
        "remaja": int((tg["target"] == "remaja").sum()),
        "dewasa": int((tg["target"] == "dewasa").sum()),
        "targeted": len(tg), "targeted_games": tg["appid"].nunique(),
        "targeted_groups": tg["cv_group"].nunique(),
        "excluded_anak_from_older": int((t["status"] == "excluded_anak_from_older").sum()),
        "excluded_empty": int((t["status"] == "excluded_empty").sum()),
    }
    bad = {k: (counts[k], EXPECTED[k]) for k in EXPECTED if counts[k] != EXPECTED[k]}
    assert not bad, f"count assertions failed (found, expected): {bad}"
    return counts


def make_game_split(games, t, seed=SEED):
    """Fold 0 of a grouped, label-stratified 5-fold split over all games is the test set."""
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, te = next(iter(sgk.split(games, games["label"], groups=games["cv_group"])))
    test_ids = set(games.loc[te, "appid"])
    tg = t[t["status"] == "targeted"]
    is_test = tg["appid"].isin(test_ids)
    shares_all = tg["target"].value_counts(normalize=True)
    shares_test = tg[is_test]["target"].value_counts(normalize=True)
    max_gap = max(abs(shares_all.get(c, 0) - shares_test.get(c, 0)) for c in CLASSES) * 100
    n_dewasa = int((tg[is_test]["target"] == "dewasa").sum())
    train_groups = set(games[~games["appid"].isin(test_ids)]["cv_group"])
    test_groups = set(games[games["appid"].isin(test_ids)]["cv_group"])
    assert not train_groups & test_groups
    return test_ids, {"seed": seed, "max_share_gap_pp": max_gap, "n_dewasa_test": n_dewasa,
                      "ok": n_dewasa >= 40 and max_gap <= 2.0}


def choose_split(games, t):
    log = []
    for seed in range(SEED, SEED + 50):
        test_ids, info = make_game_split(games, t, seed)
        log.append(info)
        if info["ok"]:
            return test_ids, info, log
    raise RuntimeError("no acceptable split found")


def make_cv_folds(train_t, train_games):
    """Development folds over targeted training images; every training game also gets the
    fold of its cv_group so that game-level out-of-fold predictions exist for all of them."""
    tg = train_t[train_t["status"] == "targeted"].reset_index(drop=True)
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold = np.full(len(tg), -1)
    for k, (_, va) in enumerate(sgk.split(tg, tg["target"], groups=tg["cv_group"])):
        fold[va] = k
    tg["fold"] = fold
    group_fold = tg.groupby("cv_group")["fold"].first()
    rest = sorted(set(train_games["cv_group"]) - set(group_fold.index))
    rng = np.random.RandomState(SEED)
    extra = pd.Series(rng.randint(0, 5, len(rest)), index=rest)
    group_fold = pd.concat([group_fold, extra])
    return tg[["image_id", "appid", "cv_group", "target", "fold"]], group_fold


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def repo_commit():
    try:
        return subprocess.check_output(["git", "-C", str(DATASET.parent), "log", "-1", "--format=%H", "--", "dataset"],
                                       text=True).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    t, games, ann_g, n = build_table()
    print(count_table(t, games, n))
    test_ids, info, log = choose_split(games, t)
    print(info, len(test_ids), log[:3])
