# Experiment H Split

`holdout_split.csv`: the target pool (`dataset_v3/images_v3.csv`, `in_target_v2 == 1`, file order), target `visual_age_v2`, `cv_group` from `dataset_v2/games_v2.csv`. Test: fold 0 of `StratifiedGroupKFold(5, shuffle=True, random_state=20261123)`; validation: fold 0 of `StratifiedGroupKFold(7, shuffle=True, random_state=20261123)` on the rest; the remainder is train. Built by `python -m holdout.split`.

SHA-256 of `holdout_split.csv`: `41c95f89bb575937d538858d78c7e118aa1ab3ed95b8aea245ac0cfae0b11a29`

| Role | Images | anak | remaja | dewasa | Games | cv_groups | In old test set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4,768 | 2,284 | 2,107 | 377 | 1,463 | 759 | 936 |
| val | 795 | 381 | 352 | 62 | 253 | 124 | 76 |
| test | 1,392 | 667 | 615 | 110 | 391 | 221 | 262 |
| pool | 6,955 | 3,332 | 3,074 | 549 | 2,107 | 1,104 | 1,274 |

Games of the old test set have only their first 5 screenshots in the pool.
