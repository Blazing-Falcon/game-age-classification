# dataset_v3

dataset_v2 plus the extra screenshots of dewasa training games from export `dataset_20261029_150141`. Labels
(`label_v2`), the `visual_age_v2` rule and the target rule (`in_target_v2`) are those of dataset_v2. Rebuild
with `python src/extend_data.py`.

## Files

| File | Rows | Content |
|---|---|---|
| `export_20261029/` | | CSVs, README and manifest of export dataset_20261029_150141 (repository master, commits ca5d28c1 and b3195cf2) |
| `images_v3.csv` | 17,152 | The 15,243 rows of `dataset_v2/images_v2.csv` plus 1,909 extra screenshots (`extra = 1`) |
| `images/` | | Extra screenshots, copied from `dataset/images/` of master. Copyrighted, not in git |

## What the export adds

- Dewasa games got up to 10 screenshots instead of 5: 2,321 extra screenshots (order_idx 5 to 9) from 564 of
  636 dewasa games. Anak and remaja games are unchanged.
- The 14,793 original screenshots of the 2,966 export games are unchanged: same image_id, file, phash and tags.
  Every extra file matches the phash and size in `images.csv`.
- Two dewasa training games (47810, 952070) left the export as duplicate editions. dataset_v3 keeps their
  dataset_v2 rows, so the game table stays that of dataset_v2.

## Rules

- Only training games (`exp1_split = train`) get their extras: 1,909 screenshots from 462 games. The 412 extras
  of 102 test games are left out, so the test set is the Experiment 1 v2 test set (order_idx 0 to 4).
- `visual_age_v2` and `in_target_v2` of the extras follow the dataset_v2 rules. `extend_data.py` checks that the
  same code reproduces both columns on all 15,243 dataset_v2 rows.
- Extras with a target: 728 (remaja 545, dewasa 183). Image target: anak 3,332, remaja 3,074, dewasa 549
  (dataset_v2: 3,332, 2,529, 366).

## images_v3.csv

Columns as in `dataset_v2/images_v2.csv` (image_id, appid, order_idx, file, aspect tags, visual_age,
visual_age_v2, is_gameplay, exp1_split, game_label, game_label_v2, in_target_v2), plus `extra` (1 for the
added screenshots). `file` is the path from the repository root.
