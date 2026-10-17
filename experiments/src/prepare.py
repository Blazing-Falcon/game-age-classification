"""Steps 1 and 2: counts, distributions, game-level split and development folds."""
import json

import pandas as pd

from common import ASPECTS, CLASSES, RESULTS, SEED, SPLITS
from data import (build_table, choose_split, count_table, make_cv_folds, repo_commit, sha256)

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
    ("Excluded: empty visual_age (no evidence)", counts["excluded_empty"], "not_gameplay: menu, logo, key art or text"),
    ("Excluded: anak from remaja or dewasa games", counts["excluded_anak_from_older"], "label not anak"),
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
tb = pd.crosstab(tg["target"], tg["label"]).reindex(index=CLASSES, columns=CLASSES)
tb.to_csv(RESULTS / "target_by_source_label.csv")
gb = (tg.groupby(["target", "label"])["appid"].nunique().unstack().reindex(index=CLASSES, columns=CLASSES))
gb.to_csv(RESULTS / "target_by_source_label_games.csv")

# aspect level frequency over all 15,243 round 1 annotations
rows = []
for a in ASPECTS:
    vc = t[a].value_counts(dropna=False)
    for lvl, cnt in vc.items():
        rows.append({"aspect": a, "level": lvl, "images": int(cnt), "share": cnt / len(t)})
pd.DataFrame(rows).to_csv(RESULTS / "t3_aspect_levels.csv", index=False)

# visual_age frequency before filtering
va = t["visual_age"].fillna("(empty)").value_counts()
va.to_csv(RESULTS / "visual_age_all.csv", header=["images"])

# split
test_ids, info, log = choose_split(games, t)
pd.DataFrame({"appid": sorted(test_ids)}).to_csv(SPLITS / "test_appids.csv", index=False)
pd.DataFrame(log).to_csv(RESULTS / "split_seed_log.csv", index=False)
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

- `test_appids.csv`: {sizes['test_games']} test games (fold 0 of StratifiedGroupKFold(n_splits=5, shuffle=True, random_state={info['seed']}),
  y = game label, groups = cv_group, over all {counts['games']} games).
- SHA-256 of `test_appids.csv`: `{sha}`
- Seed: the main seed {SEED} gave a gap of {log[0]['max_share_gap_pp']:.2f} percentage points in class share between the image-level
  test set and the full targeted set, above the 2 point limit, so seeds were tried in order; seed {info['seed']} is the first that passes
  (gap {info['max_share_gap_pp']:.2f} points, {info['n_dewasa_test']} dewasa test images). Only the split statistics were looked at, no model results.
- `cv_folds.csv`: development fold of every targeted training image (StratifiedGroupKFold(5, shuffle, random_state={SEED}), y = target, groups = cv_group).
- `cv_group_folds.csv`: fold of every training cv_group, including groups without targeted images, used for out-of-fold game-level predictions.
""")
print(json.dumps(counts), info, sizes, commit, sha)
