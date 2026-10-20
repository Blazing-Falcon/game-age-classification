# Splits

- `test_appids.csv`: the 611 Experiment 1 test games, reused unchanged (fold 0 of StratifiedGroupKFold(n_splits=5, shuffle=True,
  random_state=20261018), y = export game label, groups = cv_group, over all 3056 games). Equal to `exp1_split == test` in dataset_v2.
- SHA-256 of `test_appids.csv`: `d552fc355d9842c31349ab5cdb8fd150852e8136156865810033d556ed478201`
- With the v2 target the image-level test set has a class-share gap of 1.93 percentage points against the full
  targeted set and 53 dewasa test images.
- `cv_folds.csv`: development fold of every targeted training image (StratifiedGroupKFold(5, shuffle, random_state=20261017), y = target, groups = cv_group).
- `cv_group_folds.csv`: fold of every training cv_group, including groups without targeted images, used for out-of-fold game-level predictions.
