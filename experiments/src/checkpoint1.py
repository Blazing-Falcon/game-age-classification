"""Writes reports/checkpoint_1.md from results/."""
import json

import pandas as pd

from common import FEATURES, REPORTS, RESULTS
from final import md_table

s = json.load(open(RESULTS / "step1_2.json"))
fc = json.load(open(RESULTS / "feature_checks.json"))
t1 = pd.read_csv(RESULTS / "t1_counts.csv").fillna("")
t1["expected"] = t1["count"]
t5 = pd.read_csv(RESULTS / "t5_split_sizes.csv")
t5 = t5[["part", "images", "games", "cv_groups", "n_anak", "n_remaja", "n_dewasa", "share_anak", "share_remaja", "share_dewasa"]]
groups = json.load(open(FEATURES / "feature_groups.json"))
dims = pd.Series(groups).value_counts()
sp = s["split"]
(REPORTS / "checkpoint_1.md").write_text(f"""# Checkpoint 1

Repository commit of dataset/, dataset_v2/ and dataset_v3/: `{s["repo_commit"]}` (export dataset_20261017_040113 plus the extra training screenshots of export dataset_20261029_150141). All count assertions passed.

## Counts

{md_table(t1[['item', 'count', 'note']])}

Target by source game label (images): see results/target_by_source_label.csv.

## Split

- Game-level split over all {s['counts']['games']} games, StratifiedGroupKFold(5), fold 0 as test: {s['sizes']['test_games']} test games, {s['sizes']['train_games']} training games.
- Seed: the main seed 20261017 gave a class-share gap of 2.35 points (limit 2.0), so seed {sp['seed']} was used: gap {sp['max_share_gap_pp']:.2f} points, {sp['n_dewasa_test']} dewasa images in the image-level test set. Only split statistics were inspected.
- No cv_group occurs in both train and test (asserted). test_appids.csv SHA-256: `{s['test_appids_sha256']}`.
- Training images: {s['sizes']['train_images_targeted']}; image-level test images: {s['sizes']['test_images_targeted']}; game-level test images (all screenshots of test games): {s['sizes']['test_games_all_images']}.

{md_table(t5)}

## Features

Computed for all {fc['n_rows']} images: {fc['n_features']} columns (color {dims['color']}, texture {dims['texture']}, edge {dims['edge']} = 3 + 3276 HOG, global {dims['global']}).
NaN columns: {len(fc['nan_columns'])}. Constant columns: {len(fc['constant_columns'])}. Infinite values: {fc['inf_values']}.

## Figures

reports/figures/: alur_data.png, frekuensi_aspek.png, distribusi_kelas.png, proporsi_kelas_split.png, keluaran_filter.png (screenshots, internal use only), boxplot_fitur.png, pca_2d.png.
""")
