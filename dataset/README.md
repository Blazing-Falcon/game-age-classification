# Dataset

Steam games with a PEGI or ESRB rating, their store screenshots, and a hand-made annotation of what every screenshot shows. The CSV files live in `experiments/dataset/`, `experiments/dataset_v2/` and `experiments/dataset_v3/`; this page explains what they hold and how to get the images.

## Download

The screenshots are not in this repo, since they belong to the game developers and publishers. Two ways to get them:

- **Full export (1.24 GB zip):** <https://hephagamepredict.farhankf.my.id/dataset/download/dataset_20261125_102221.zip>. This is the exact file set the notebook uses.
- **Straight from Steam:** every row in `images.csv` keeps the screenshot URL and its pHash. The downloader fetches each file and checks it still matches:

  ```
  pip install pillow imagehash
  python scripts/download_screenshots.py
  python scripts/download_screenshots.py --csv experiments/dataset_v3/export_20261029/images.csv --out experiments/dataset_v3
  ```

  A random check of 50 screenshots in December 2026 matched 50 out of 50. Steam can move or drop files over time, so the script reports anything missing or changed.

## At a Glance

| | Count |
| --- | --- |
| App IDs scraped | 9,959 |
| Games in the dataset | 3,056 |
| Screenshots (up to 5 per game) | 15,243 |
| Extra screenshots for adult games | 1,909 |
| All screenshot rows | 17,152 |
| Screenshots used for modelling | 6,955 from 2,107 games |

### How 9,959 App IDs Became 3,056 Games

| Step | Left | Dropped | Why |
| --- | --- | --- | --- |
| Scraped | 9,959 | | |
| Fetched | 9,905 | 54 | unavailable 20, alias 34 |
| Games only | 9,901 | 4 | not a game |
| Has a rating | 3,071 | 6,830 | no rating 6,667, invalid rating 163 |
| Eligible | 3,069 | 2 | explicit adult content |
| In dataset | 3,056 | 13 | too few screenshots 2, duplicate edition 11 |

### Classes

Game labels come from the official rating. PEGI wins when both exist: PEGI 3 and 7 are `anak` (kids), 12 and 16 are `remaja` (teens), 18 is `dewasa` (adults). ESRB is the fallback, where M counts as `dewasa` and E10+ gets no label.

| Class | Games |
| --- | --- |
| anak | 789 |
| remaja | 1,541 |
| dewasa | 638 |

A game rated 18 doesn't mean every screenshot shows adult content, so the models learn from a per-screenshot label instead. Each screenshot was tagged blind, without the game's name or rating, for violence, blood, gore, weapons, sexual content, tobacco, alcohol, drugs, horror, gambling, discrimination, how realistic the people look, and whether it's gameplay at all. A fixed rule turns the tags into a visual age (`visual_age_v2`). A screenshot is used for modelling when it's gameplay, has a visual age, and, if it looks like `anak`, comes from a game rated `anak`.

| Class | Screenshots |
| --- | --- |
| anak | 3,332 |
| remaja | 3,074 |
| dewasa | 549 |

### Split

Train, validation and test are split by developer, so one studio never lands on both sides. The split is `experiments/splits/holdout_split.csv`.

| Part | Screenshots | Games | anak | remaja | dewasa |
| --- | --- | --- | --- | --- | --- |
| Train | 4,768 | 1,463 | 2,284 | 2,107 | 377 |
| Validation | 795 | 253 | 381 | 352 | 62 |
| Test | 1,392 | 391 | 667 | 615 | 110 |

## Files

| File | What's in it |
| --- | --- |
| `experiments/dataset/games.csv` | One row per game: store details, ratings, label, developer group |
| `experiments/dataset/images.csv` | One row per screenshot: URL, size, pHash |
| `experiments/dataset/annotations_*.csv` | Raw annotation per game and per screenshot |
| `experiments/dataset/games_all.csv`, `funnel.csv` | Every scraped app ID and why it was dropped |
| `experiments/dataset_v2/games_v2.csv` | Games with the final label (`label_v2`) |
| `experiments/dataset_v2/images_v2.csv` | Screenshot tags, `visual_age_v2`, and whether it's used for modelling |
| `experiments/dataset_v3/images_v3.csv` | All 17,152 screenshot rows, including the extra adult ones |
| `experiments/dataset_v3/export_20261029/` | Metadata of the second export with the extra screenshots |

Each folder has its own README with every column spelled out.

## Quality Checks

- Blank screenshots (almost no variation in gray) and broken files are dropped.
- Near-identical screenshots inside one game (pHash distance of 2 or less) count once.
- Different editions of the same game are merged and only one is kept.
- Games with fewer than 3 valid screenshots are dropped.

## License

Labels, annotations and the derived metadata are CC BY 4.0. Steam store data and screenshots belong to their owners.
