"""Working image table (dataset_v3: dataset_v2 target plus extra dewasa-game screenshots in training),
the reused Experiment 1 game split and CV folds."""
import hashlib
import subprocess

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import ASPECTS, CLASSES, DATASET, DATASET_V2, DATASET_V3, RESULTS, SEED, SPLITS

EXPECTED = {
    "games": 3056, "images": 17152, "annotations": 17152,
    "anak": 3332, "remaja": 3074, "dewasa": 549, "targeted": 6955,
    "targeted_games": 2107, "targeted_groups": 1104,
    "excluded_anak_from_older": 8188, "excluded_not_gameplay": 187, "excluded_empty": 1822,
}


def load_tables():
    games = pd.read_csv(DATASET_V2 / "games_v2.csv")
    images = pd.read_csv(DATASET_V3 / "images_v3.csv")
    return games, images


def build_table():
    """images_v3.csv with the v2 target. `label` is label_v2 and `visual_age` is visual_age_v2; the export
    columns are kept as label_v1 and visual_age_v1."""
    games, images = load_tables()
    t = images[["image_id", "appid", "order_idx", "file", "visual_age", "visual_age_v2", "is_gameplay",
                "in_target_v2", "extra"] + ASPECTS].rename(columns={"visual_age": "visual_age_v1", "visual_age_v2": "visual_age"})
    t = t.merge(games[["appid", "label_v2", "label", "cv_group"]].rename(columns={"label": "label_v1", "label_v2": "label"}),
                on="appid", how="left")
    t["status"] = "targeted"
    t.loc[(t["visual_age"] == "anak") & (t["label"] != "anak"), "status"] = "excluded_anak_from_older"
    t.loc[t["visual_age"].notna() & (t["is_gameplay"] == 0), "status"] = "excluded_not_gameplay"
    t.loc[t["visual_age"].isna(), "status"] = "excluded_empty"
    assert ((t["status"] == "targeted") == (t["in_target_v2"] == 1)).all()
    t["target"] = np.where(t["status"] == "targeted", t["visual_age"], None)
    games = games.rename(columns={"label": "label_v1", "label_v2": "label"})
    return t.drop(columns=["in_target_v2", "is_gameplay"]), games, None, {"images": len(images), "annotations": len(images)}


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
        "excluded_not_gameplay": int((t["status"] == "excluded_not_gameplay").sum()),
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


def exp1_split(games):
    """The Experiment 1 test games, reused unchanged; checked against exp1_split in games_v2.csv."""
    test_ids = set(pd.read_csv(SPLITS / "test_appids.csv")["appid"])
    assert test_ids == set(games.loc[games["exp1_split"] == "test", "appid"])
    return test_ids


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def repo_commit():
    try:
        return subprocess.check_output(["git", "-C", str(DATASET.parent), "log", "-1", "--format=%H", "--", "dataset", "dataset_v2", "dataset_v3"],
                                       text=True).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    t, games, ann_g, n = build_table()
    print(count_table(t, games, n))
    print(len(exp1_split(games)))
