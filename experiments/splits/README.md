# Splits

- `test_appids.csv`: 611 test games (fold 0 of StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261018),
  y = game label, groups = cv_group, over all 3056 games).
- SHA-256 of `test_appids.csv`: `d552fc355d9842c31349ab5cdb8fd150852e8136156865810033d556ed478201`
- Seed: the main seed 20261017 gave a gap of 2.35 percentage points in class share between the image-level
  test set and the full targeted set, above the 2 point limit, so seeds were tried in order; seed 20261018 is the first that passes
  (gap 0.99 points, 41 dewasa test images). Only the split statistics were looked at, no model results.
- `cv_folds.csv`: development fold of every targeted training image (StratifiedGroupKFold(5, shuffle, random_state=20261017), y = target, groups = cv_group).
- `cv_group_folds.csv`: fold of every training cv_group, including groups without targeted images, used for out-of-fold game-level predictions.
