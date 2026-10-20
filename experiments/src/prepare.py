"""Steps 1 and 2: counts, distributions, the reused game-level split and development folds."""
import json

import pandas as pd

from common import ASPECTS, CLASSES, RESULTS, SEED, SPLITS
from data import (build_table, count_table, exp1_split, make_cv_folds, repo_commit, sha256)

RESULTS.mkdir(exist_ok=True)
SPLITS.mkdir(exist_ok=True)

t, games, ann_g, n = build_table()
counts = count_table(t, games, n)
t.drop(columns=["target"]).assign(target=t["target"]).to_csv(RESULTS / "image_table.csv", index=False)

# T1: counts at each filtering step
tg = t[t["status"] == "targeted"]
t1 = pd.DataFrame([
    ("Games in games.csv", counts["games"], ""),
    ("Images in images.csv", counts["images"], ""),
    ("Round 1 image annotations", counts["annotations"], ""),
    ("Excluded: empty visual_age_v2 (no evidence)", counts["excluded_empty"], "not_gameplay: menu, logo, key art or text"),
    ("Excluded: non-gameplay with a remaja or dewasa tag", counts["excluded_not_gameplay"], "not_gameplay is not none"),
    ("Excluded: anak from games whose label_v2 is not anak", counts["excluded_anak_from_older"], "label_v2 remaja, dewasa or empty"),
    ("Images with a target", counts["targeted"], f"{counts['targeted_games']} games, {counts['targeted_groups']} cv_groups"),
    ("Target anak", counts["anak"], ""),
    ("Target remaja", counts["remaja"], ""),
    ("Target dewasa", counts["dewasa"], ""),
], columns=["item", "count", "note"])
t1.to_csv(RESULTS / "t1_counts.csv", index=False)

# class counts per image, game and cv_group
rows = []
for c in CLASSES:
    sub = tg[tg["target"] == c]
    rows.append({"class": c, "images": len(sub), "games_with_class": sub["appid"].nunique(),
                 "cv_groups_with_class": sub["cv_group"].nunique(),
                 "image_share": len(sub) / len(tg)})
pd.DataFrame(rows).to_csv(RESULTS / "t4_class_counts.csv", index=False)

# target by source game label
LAB = CLASSES + ["tanpa_label"]
tgl = tg.assign(label=tg["label"].fillna("tanpa_label"))
tb = pd.crosstab(tgl["target"], tgl["label"]).reindex(index=CLASSES, columns=LAB, fill_value=0)
tb.to_csv(RESULTS / "target_by_source_label.csv")
gb = (tgl.groupby(["target", "label"])["appid"].nunique().unstack().reindex(index=CLASSES, columns=LAB).fillna(0).astype(int))
gb.to_csv(RESULTS / "target_by_source_label_games.csv")

# aspect level frequency over all 15,243 round 1 annotations (tags are unchanged in v2)
rows = []
for a in ASPECTS:
    vc = t[a].value_counts(dropna=False)
    for lvl, cnt in vc.items():
        rows.append({"aspect": a, "level": lvl, "images": int(cnt), "share": cnt / len(t)})
pd.DataFrame(rows).to_csv(RESULTS / "t3_aspect_levels.csv", index=False)

# visual_age frequency before filtering
va = t["visual_age"].fillna("(empty)").value_counts()
va.to_csv(RESULTS / "visual_age_all.csv", header=["images"])

# split: the Experiment 1 test games, unchanged
test_ids = exp1_split(games)
tgt = t[t["status"] == "targeted"]
te_share = tgt[tgt["appid"].isin(test_ids)]["target"].value_counts(normalize=True)
all_share = tgt["target"].value_counts(normalize=True)
info = {"seed": 20261018, "reused": True,
        "max_share_gap_pp": float(max(abs(all_share[c] - te_share[c]) for c in CLASSES) * 100),
        "n_dewasa_test": int((tgt[tgt["appid"].isin(test_ids)]["target"] == "dewasa").sum())}
commit = repo_commit()
sha = sha256(SPLITS / "test_appids.csv")
games["split"] = games["appid"].isin(test_ids).map({True: "test", False: "train"})
t = t.merge(games[["appid", "split"]], on="appid")

train_t = t[t["split"] == "train"]
train_games = games[games["split"] == "train"]
folds, group_fold = make_cv_folds(train_t, train_games)
folds.to_csv(SPLITS / "cv_folds.csv", index=False)
group_fold.rename("fold").rename_axis("cv_group").reset_index().to_csv(SPLITS / "cv_group_folds.csv", index=False)

tg = t[t["status"] == "targeted"].merge(folds[["image_id", "fold"]], on="image_id", how="left")
tg["part"] = tg["split"].where(tg["split"] == "test", "fold " + tg["fold"].fillna(-1).astype(int).astype(str))
rows = []
for part, g in [("all targeted", tg)] + list(tg.groupby("part")):
    r = {"part": part, "images": len(g), "games": g["appid"].nunique(), "cv_groups": g["cv_group"].nunique()}
    for c in CLASSES:
        r[f"n_{c}"] = int((g["target"] == c).sum())
        r[f"share_{c}"] = (g["target"] == c).mean()
    rows.append(r)
pd.DataFrame(rows).to_csv(RESULTS / "t5_split_sizes.csv", index=False)

sizes = {"test_games": int((games["split"] == "test").sum()), "train_games": int((games["split"] == "train").sum()),
         "test_games_all_images": int(t[t["split"] == "test"].shape[0]),
         "train_images_targeted": int(len(folds)), "test_images_targeted": int(((t["split"] == "test") & (t["status"] == "targeted")).sum())}
json.dump({"counts": counts, "split": {k: (v if not hasattr(v, "item") else v.item()) for k, v in info.items()},
           "sizes": sizes, "repo_commit": commit, "test_appids_sha256": sha}, open(RESULTS / "step1_2.json", "w"), indent=1)

(SPLITS / "README.md").write_text(f"""# Splits

- `test_appids.csv`: the {sizes['test_games']} Experiment 1 test games, reused unchanged (fold 0 of StratifiedGroupKFold(n_splits=5, shuffle=True,
  random_state=20261018), y = export game label, groups = cv_group, over all {counts['games']} games). Equal to `exp1_split == test` in dataset_v2.
- SHA-256 of `test_appids.csv`: `{sha}`
- With the v2 target the image-level test set has a class-share gap of {info['max_share_gap_pp']:.2f} percentage points against the full
  targeted set and {info['n_dewasa_test']} dewasa test images.
- `cv_folds.csv`: development fold of every targeted training image (StratifiedGroupKFold(5, shuffle, random_state={SEED}), y = target, groups = cv_group).
- `cv_group_folds.csv`: fold of every training cv_group, including groups without targeted images, used for out-of-fold game-level predictions.
""")
print(json.dumps(counts), info, sizes, commit, sha)
