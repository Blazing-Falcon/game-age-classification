"""One grouped, stratified train, validation and test split of the target pool."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from dl.common import CLASSES, ROOT, TARGET_COL, sha256_file
from holdout.common import RESULTS_H, ROLES, SEED, SPLIT_FILE, SPLITS

POOL = {"images": 6955, "anak": 3332, "remaja": 3074, "dewasa": 549, "games": 2107, "cv_groups": 1104}
EXPECTED = {"train": (4768, 2284, 2107, 377, 759), "val": (795, 381, 352, 62, 124),
            "test": (1392, 667, 615, 110, 221)}


def pool() -> pd.DataFrame:
    images = pd.read_csv(ROOT / "dataset_v3" / "images_v3.csv")
    selected = images.loc[images.in_target_v2 == 1].reset_index(drop=True)
    groups = pd.read_csv(ROOT / "dataset_v2" / "games_v2.csv", usecols=["appid", "cv_group"]).drop_duplicates()
    assert groups.appid.is_unique
    table = selected.merge(groups, on="appid", how="left", validate="m:1")
    table["target"] = table[TARGET_COL]
    counts = table.target.value_counts()
    assert len(table) == POOL["images"], len(table)
    assert all(counts[c] == POOL[c] for c in CLASSES), counts.to_dict()
    assert table.appid.nunique() == POOL["games"] and table.cv_group.nunique() == POOL["cv_groups"]
    assert table.cv_group.notna().all()
    return table


def split(table) -> np.ndarray:
    y, groups = table.target.to_numpy(), table.cv_group.to_numpy()
    test = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(table, y, groups))[1]
    rest = np.setdiff1d(np.arange(len(table)), test)
    val = rest[next(StratifiedGroupKFold(7, shuffle=True, random_state=SEED).split(rest, y[rest], groups[rest]))[1]]
    role = np.full(len(table), "train", dtype=object)
    role[test], role[val] = "test", "val"
    return role


def counts(table) -> pd.DataFrame:
    rows = []
    for role in (*ROLES, "pool"):
        part = table if role == "pool" else table.loc[table.role == role]
        n = part.target.value_counts().reindex(CLASSES, fill_value=0)
        rows.append({"role": role, "images": len(part), **n.to_dict(),
                     **{f"share_{c}": n[c] / len(part) for c in CLASSES},
                     "games": part.appid.nunique(), "cv_groups": part.cv_group.nunique(),
                     "old_test_images": int((part.exp1_split == "test").sum())})
    return pd.DataFrame(rows)


def check(table, summary):
    owners = table.groupby("cv_group").role.nunique()
    assert (owners == 1).all(), "a cv_group is in two roles"
    pool_row = summary.set_index("role").loc["pool"]
    for _, row in summary.loc[summary.role != "pool"].iterrows():
        for c in CLASSES:
            gap = abs(row[f"share_{c}"] - pool_row[f"share_{c}"])
            assert gap <= 0.02, f"{row.role} {c} share differs from the pool by {gap:.4f}"
    by_role = summary.set_index("role")
    assert by_role.loc["test", "dewasa"] >= 90 and by_role.loc["val", "dewasa"] >= 45


def readme(summary, digest) -> str:
    lines = ["# Experiment H Split", "",
             "`holdout_split.csv`: the target pool (`dataset_v3/images_v3.csv`, `in_target_v2 == 1`, file order), "
             "target `visual_age_v2`, `cv_group` from `dataset_v2/games_v2.csv`. Test: fold 0 of "
             f"`StratifiedGroupKFold(5, shuffle=True, random_state={SEED})`; validation: fold 0 of "
             f"`StratifiedGroupKFold(7, shuffle=True, random_state={SEED})` on the rest; the remainder is train. "
             "Built by `python -m holdout.split`.", "",
             f"SHA-256 of `holdout_split.csv`: `{digest}`", "",
             "| Role | Images | anak | remaja | dewasa | Games | cv_groups | In old test set |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.role} | {r.images:,} | {r.anak:,} | {r.remaja:,} | {r.dewasa:,} | {r.games:,} | "
                     f"{r.cv_groups:,} | {r.old_test_images:,} |")
    lines += ["", "Games of the old test set have only their first 5 screenshots in the pool.", ""]
    return "\n".join(lines)


def main():
    table = pool()
    table["role"] = split(table)
    summary = counts(table)
    check(table, summary)
    by_role = summary.set_index("role")
    for role, expected in EXPECTED.items():
        actual = tuple(int(by_role.loc[role, k]) for k in ("images", "anak", "remaja", "dewasa", "cv_groups"))
        print(role, actual, "matches" if actual == expected else f"DIFFERS from expected {expected}")
    out = table[["image_id", "appid", "cv_group", "target", "role"]]
    SPLIT_FILE.write_bytes(out.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    digest = sha256_file(SPLIT_FILE)
    (SPLITS / "README_holdout.md").write_bytes(readme(summary, digest).encode("utf-8"))
    RESULTS_H.mkdir(parents=True, exist_ok=True)
    (RESULTS_H / "split_counts.csv").write_bytes(summary.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    print(summary.to_string(index=False))
    print("sha256", digest)


if __name__ == "__main__":
    main()
