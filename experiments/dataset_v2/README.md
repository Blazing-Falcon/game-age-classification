# dataset_v2

A derived layer over the export `dataset/` (dataset_20261017_040113). Nothing in `dataset/` is changed and no
image is copied: `images_v2.csv` points at `dataset/images/`. Rebuild with the scripts in `audit/` (see
[REPORT.md](REPORT.md), section Reproduce). Findings and the reasons for every rule below are in REPORT.md.

## Files

| File | Rows | Content |
|---|---|---|
| `games_v2.csv` | 3,056 | `games.csv` plus split, label confidence, `label_v2`, annotation summary per game |
| `images_v2.csv` | 15,243 | Round-1 tags per screenshot plus `visual_age_v2`, target membership and audit flags |
| `review_queue.csv` | 601 | Games proposed for a blind round-2 re-annotation, in the order to show them |

## Rules

- `label_v2` (option E, decided 20 October 2026): the original `label`, except for games labelled from an
  ESRB fallback rating: ESRB-only `m` becomes dewasa (172 games; M is PEGI 18 in 61.9% of games with both
  ratings) and ESRB-only `e10` has no label (88 games; it splits 64/36 between PEGI anak and remaja).
  PEGI-sourced labels are unchanged. Result: 2,968 games, anak 789, remaja 1,541, dewasa 638. In v2,
  dewasa means PEGI 18, or ESRB M when the game has no usable PEGI rating.
- `visual_age_v2`: the export rule with two changes, both decided 20 October 2026. R1: `gambling = simulated`
  counts as remaja instead of dewasa. W1: a screenshot with both `blood = realistic` and `horror = strong`
  counts as dewasa (games with such screenshots are PEGI 18 as often as games with gore). A game's
  `visual_age_v2` is the oldest among its screenshots.
- `in_target_v2`: an image is in the image-level target when `visual_age_v2` is not empty, the screenshot is
  gameplay (`not_gameplay = none`), and an anak image comes from a game whose `label_v2` is anak. This is the
  Experiment 1 target definition with the changes above. `in_target_exp1` reproduces the Experiment 1 target
  (6,741 images) for comparison.

## games_v2.csv (columns added to games.csv)

| Column | Meaning |
|---|---|
| `exp1_split` | `train` or `test`: the Experiment 1 game-level split (611 test games, `splits/test_appids.csv`) |
| `esrb_pegi_concordance` | For ESRB-sourced labels: share of games with both ratings whose PEGI group equals this ESRB rating's group |
| `label_confidence` | `high` for PEGI and ESRB E/T labels, `medium` for ESRB-only M (remapped to dewasa), `low` for ESRB-only E10+ (no label) |
| `label_v2` | Option E label (rule above); empty for ESRB-only E10+ |
| `rating_note` | PEGI field off the PEGI scale (4, 6, 11, 15; ESRB was used), or PEGI and ESRB two groups apart |
| `direct_call`, `visual_age`, `uncertain`, `recognized` | Copied from `annotations_games.csv` (round 1) |
| `visual_age_v2` | Oldest `visual_age_v2` among the game's screenshots; empty when no screenshot carries evidence |
| `n_images_dewasa_v2`, `n_images_remaja_v2` | Screenshots of the game with that `visual_age_v2` |
| `label_visible` | 1 when `visual_age_v2` is at least as old as `label`: the screenshots show evidence for the official rating |

## images_v2.csv

| Column | Meaning |
|---|---|
| `image_id`, `appid`, `order_idx` | As in `images.csv` |
| `file` | Path from the repository root |
| aspect columns | Round-1 tag levels, as in `annotations_images.csv` |
| `visual_age` | Export rule (unchanged) |
| `visual_age_v2` | Rule v2 (above) |
| `is_gameplay` | 1 when `not_gameplay = none` |
| `dewasa_triggers` | Which v2 dewasa triggers the screenshot carries (gore, violence_gross, sexual_explicit, discrimination, blood_realistic+horror_strong) |
| `exp1_split`, `game_label`, `game_label_v2` | From the game |
| `in_target_exp1`, `in_target_v2` | Target membership (rules above) |
| `rule_flags` | `violence_gross_without_blood`; `non_gameplay_with_content` (menu, logo, key art or text tagged remaja or dewasa) |
| `clip_flags` | Training games only: tags a frozen CLIP probe strongly disagrees with, as `tag:tagged_but_unlikely` or `tag:untagged_but_likely`. Empty for exp1 test games by design |

Flags are pointers for re-annotation, not corrections. No tag was changed.

## review_queue.csv

| Column | Meaning |
|---|---|
| `queue_position` | Order to show games in (shuffled so that the reason is not visible to the annotator) |
| `appid` | Game |
| `reason` | `dewasa_trigger` (any dewasa-tagged screenshot), `flagged_tag` (a content tag with a CLIP or rule flag), `random_control` (10% random sample of the remaining games, to measure agreement on ordinary games) |
| `exp1_split` | Test games enter only through `dewasa_trigger`, rule flags or the random control, never through a model flag |
| `n_flagged_images` | Screenshots of the game with a content-tag flag |

## Copyright

Screenshots stay where the export put them. Do not redistribute or publish them.
