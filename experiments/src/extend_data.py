"""dataset_v3: dataset_v2 plus the extra screenshots (order_idx 5 to 9) of dewasa games from the 2026-10-29 export,
for training games only. Test games keep their original screenshots (order_idx 0 to 4), so the test set is the
one of Experiment 1 v2. Labels, the visual_age_v2 rule and the target rule are unchanged."""
import numpy as np
import pandas as pd

from common import ASPECTS, DATASET_V2, ROOT

V3 = ROOT / "dataset_v3"
EXPORT = V3 / "export_20261029"
W1 = ("blood", "realistic", "horror", "strong")


def visual_age_v2(r):
    """Rule v2 (dataset_v2/README.md): the export rule with R1 (gambling simulated is remaja) and W1."""
    if (r["violence"] == "gross" or r["gore"] == "present" or r["sexual"] == "explicit"
            or r["discrimination"] == "present" or (r["blood"] == "realistic" and r["horror"] == "strong")):
        return "dewasa"
    if (r["violence"] == "moderate" or r["blood"] == "realistic" or r["horror"] == "strong" or r["sexual"] == "suggestive"
            or r["tobacco"] == "present" or r["alcohol"] == "present" or r["drugs"] == "present"
            or r["gambling"] in ("theme", "simulated")):
        return "remaja"
    if r["not_gameplay"] in ("menu", "logo", "key_art", "text"):
        return None
    return "anak"


def build():
    games = pd.read_csv(DATASET_V2 / "games_v2.csv")
    base = pd.read_csv(DATASET_V2 / "images_v2.csv")
    images = pd.read_csv(EXPORT / "images.csv")
    ann = pd.read_csv(EXPORT / "annotations_images.csv")
    ann = ann[ann["round"] == 1]

    # the export keeps the original screenshots unchanged: same image_id, file and tags
    old = images.merge(base[["image_id", "appid", "order_idx", "file"] + ASPECTS], on="image_id", suffixes=("", "_v2"))
    assert len(old) == len(images[images["order_idx"] < 5])
    assert (old["file_v2"] == "dataset/" + old["file"]).all()
    chk = ann.merge(base[["image_id"] + ASPECTS], on="image_id", suffixes=("", "_v2"))
    assert all((chk[a].fillna("-") == chk[f"{a}_v2"].fillna("-")).all() for a in ASPECTS)

    ex = images[images["order_idx"] >= 5].merge(ann[["image_id", "visual_age"] + ASPECTS], on="image_id", validate="1:1")
    ex = ex.merge(games[["appid", "exp1_split", "label", "label_v2"]].rename(
        columns={"label": "game_label", "label_v2": "game_label_v2"}), on="appid")
    n_extra = {"all": len(ex), "games": ex["appid"].nunique(),
               "test": int((ex["exp1_split"] == "test").sum()), "test_games": ex.loc[ex["exp1_split"] == "test", "appid"].nunique()}
    ex = ex[ex["exp1_split"] == "train"].copy()
    ex["file"] = "dataset_v3/" + ex["file"]
    ex["visual_age_v2"] = ex.apply(visual_age_v2, axis=1)
    ex["is_gameplay"] = (ex["not_gameplay"] == "none").astype(int)
    ex["in_target_v2"] = (ex["visual_age_v2"].notna() & (ex["is_gameplay"] == 1)
                          & ((ex["visual_age_v2"] != "anak") | (ex["game_label_v2"] == "anak"))).astype(int)

    # the rule reproduces visual_age_v2 and in_target_v2 on the original screenshots
    b = base.copy()
    b["va"] = b.apply(visual_age_v2, axis=1)
    assert (b["va"].fillna("-") == b["visual_age_v2"].fillna("-")).all()
    tgt = (b["va"].notna() & (b["is_gameplay"] == 1) & ((b["va"] != "anak") | (b["game_label_v2"] == "anak"))).astype(int)
    assert (tgt == b["in_target_v2"]).all()

    cols = ["image_id", "appid", "order_idx", "file"] + ASPECTS + ["visual_age", "visual_age_v2", "is_gameplay",
                                                                   "exp1_split", "game_label", "game_label_v2", "in_target_v2"]
    out = pd.concat([base[cols].assign(extra=0), ex[cols].assign(extra=1)], ignore_index=True)
    out.to_csv(V3 / "images_v3.csv", index=False)
    return out, n_extra


if __name__ == "__main__":
    out, n = build()
    e = out[out["extra"] == 1]
    print(n, len(out), len(e), e["appid"].nunique(), e["visual_age_v2"].fillna("(empty)").value_counts().to_dict(),
          e.loc[e["in_target_v2"] == 1, "visual_age_v2"].value_counts().to_dict())
