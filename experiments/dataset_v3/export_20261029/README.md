# dataset_20261029_150141

Steam games with PEGI/ESRB age ratings mapped to three age groups (anak, remaja, dewasa)
and their store screenshots, collected with steam-age-dataset.

## Provenance

- Exported: 2026-10-29T15:01:41.363999+00:00 (UTC)
- App version (git commit): 28d7684
- Store region and language: cc=us, l=english
- Sources: SteamSpy `request=all` pages (candidate order) and the Steam Store `appdetails` API (details, ratings, screenshots).

## Counts

| Item | Count |
|---|---|
| Games (games.csv) | 2,966 |
| Images (images.csv, up to 10 per game) | 17,114 |
| Label anak | 789 |
| Label remaja | 1,541 |
| Label dewasa | 636 |
| Images labelled anak | 3,931 |
| Images labelled remaja | 7,687 |
| Images labelled dewasa | 5,496 |
| Label source ESRB | 516 |
| Label source PEGI | 2,450 |
| PEGI/ESRB conflicts | 334 |
| Cross-validation groups | 1,445 |
| App IDs scraped (games_all.csv) | 9,959 |

## Funnel

| Step | Remaining | Removed | Reasons |
|---|---|---|---|
| scraped app IDs | 9,959 |  |  |
| fetched | 9,905 | 54 | unavailable 20, alias 34 |
| games | 9,901 | 4 | not_game 4 |
| labeled | 3,071 | 6830 | no_rating 6,667, invalid_rating 163 |
| age group | 2,983 | 88 | unmapped_rating 88 |
| eligible | 2,981 | 2 | explicit_content 2 |
| in dataset | 2,966 | 15 | too_few_screenshots 2, duplicate_edition 13 |

## Rules

- Labels: PEGI first (3 → anak, 7 → anak, 12 → remaja, 16 → remaja, 18 → dewasa); ESRB fallback (ec → anak, e → anak, e10 → no group, e10+ → no group, t → remaja, m → dewasa, ao → dewasa). ESRB `rp` (rating pending) and
  boards without a valid rating are not labels. A rating mapped to no group gives no
  label; when it is the game's only usable rating, the game is excluded as
  unmapped_rating. When both ratings have a group and they differ, the label follows
  PEGI and `label_conflict` is 1. Labels are recomputed from the stored ratings at every
  finalize, so they always follow the mapping in `manifest.json` (settings.labels).
- A game is excluded by the first failing rule, in order: unavailable, fetch_failed,
  not_fetched, alias, not_game, no_rating, invalid_rating, unmapped_rating,
  explicit_content (Steam
  content IDs [3, 4]), too_few_screenshots (fewer than
  3 valid screenshots), duplicate_edition.
- Image QA: grayscale standard deviation below 8.0 is blank;
  undecodable files are broken; within a game, a screenshot within pHash distance
  2 of an earlier one is a duplicate.
- Duplicate editions: games sharing a screenshot within pHash distance
  4 form one group; the one with the most valid
  screenshots (then the lowest app ID) stays, the others are excluded.
- `cv_group`: normalized first developer, merged across duplicate editions. Use it as
  the group in grouped cross-validation (for example StratifiedGroupKFold).
- images.csv lists, per game, the first 10 downloaded screenshots that passed
  QA, in store order. Membership in games.csv does not depend on this number.

## Annotation

- Annotated games: 2,966 in round 1 and 0 re-labeled in round 2 (17,114 screenshot rows).
- The annotate page showed each game's screenshots (the first valid ones in store
  order) without its name, genres, rank, or rating. The annotator tagged every
  screenshot with the codebook below and made one call per game (`direct_call`).
- Games came in a fixed random order (seed 20260930), so the games
  annotated so far are a random sample of the dataset wherever annotation stopped.
  The first 20 games are the pilot.
- Re-label (round 2): the games listed in `review_queue.csv`, in that
  order, at least 7 days after their last change, with
  the earlier answers hidden.
- Codebook version 2 is current (the definitions below).
  `codebook_version` on every annotation row tells which guide text it was made with;
  game rows by version: v1 2,966.
- Results first opened in the app: 2026-10-05T01:54:38.371103+00:00. `after_results_seen` marks
  annotations saved or edited after that moment.
- `visual_age` of a screenshot follows the rule in config.yaml, checked in this order:
  - dewasa when any of: violence = gross, gore = present, sexual = explicit, discrimination = present; or all of: blood = realistic and horror = strong
  - remaja when any of: violence = moderate, blood = realistic, horror = strong, sexual = suggestive, tobacco = present, alcohol = present, drugs = present, gambling = theme or simulated
  - empty (no evidence) when any of: not_gameplay = menu or logo or key_art or text
  - anak otherwise

  A game's `visual_age` is the oldest among its screenshots. The rule is applied at
  export, so changing it needs no re-annotation.
- Round 1: `direct_call` equals `label` for 1,721 of 2,966 games (Cohen's kappa 0.32).

### Codebook

Definitions are the Indonesian text shown to the annotator. The first level of each
aspect is its default (nothing visible).

| Column | Key | Level | Definition |
|---|---|---|---|
| `violence` | V | `none` | Tidak ada kekerasan yang terlihat. |
|  |  | `mild` | Kekerasan ringan: tersirat, tanpa detail, atau lucu, tanpa luka yang terlihat. Contoh: musuh yang lenyap dalam kepulan asap setelah diinjak, pukulan slapstick, kapal luar angkasa saling tembak, pertempuran di peta strategi. |
|  |  | `moderate` | Serangan dengan dampak yang terlihat: kekerasan yang lebih grafis terhadap makhluk fantasi, kekerasan tidak realistis terhadap karakter mirip manusia, atau kekerasan yang tampak seperti di dunia nyata. Contoh: pedang yang melukai monster, tembak-menembak antarmanusia, perkelahian yang realistis. |
|  |  | `gross` | Kekerasan brutal: membunuh karakter yang tidak berdaya, penyiksaan, eksekusi, atau memotong tubuh. Tidak termasuk: baku tembak atau pertarungan biasa, sergapan dari belakang tanpa luka yang terlihat, atau mayat tanpa tanda penyiksaan. Harus terlihat penyiksaan, eksekusi, pembunuhan karakter yang tidak berdaya, atau pemotongan tubuh. |
| `blood` | B | `none` | Tidak terlihat darah sama sekali. |
|  |  | `unrealistic` | Darah bergaya kartun, berwarna tidak wajar (misalnya hijau), atau percikan kecil tanpa detail. |
|  |  | `realistic` | Darah yang tampak seperti darah sungguhan, seperti genangan, percikan, atau luka yang jelas. |
| `gore` | G | `none` | Tidak ada mutilasi. |
|  |  | `present` | Potongan tubuh, organ, atau luka terbuka yang detail, misalnya anggota tubuh terputus atau mayat yang hancur. Tidak termasuk: genangan atau percikan darah, zombi atau monster yang berdarah, musuh yang tertembak, atau ikon darah pada antarmuka. Harus terlihat potongan tubuh, organ, atau luka terbuka yang detail. |
| `weapons` | W | `none` | Tidak ada senjata. |
|  |  | `fantasy` | Senjata fiksi atau bergaya kartun, seperti tongkat sihir, pistol laser, atau pedang kartun. |
|  |  | `realistic` | Senjata yang tampak seperti aslinya: senjata api, pisau, pedang, atau granat. |
| `sexual` | S | `none` | Tidak ada konten seksual. |
|  |  | `suggestive` | Pose, pakaian, atau gerak yang menonjolkan daya tarik seksual, termasuk ketelanjangan sebagian atau penuh yang erotis dan aktivitas seksual tanpa alat kelamin yang terlihat. Ketelanjangan yang tidak seksual, misalnya patung atau konteks medis, tidak dihitung. |
|  |  | `explicit` | Aktivitas seksual yang eksplisit. |
| `tobacco` | T | `none` | Tidak ada produk tembakau. |
|  |  | `present` | Rokok, cerutu, atau pipa terlihat sedang dipakai atau ditonjolkan. |
| `alcohol` | A | `none` | Tidak ada minuman beralkohol. |
|  |  | `present` | Minuman beralkohol terlihat sedang diminum atau ditonjolkan, misalnya bar atau botol minuman keras. |
| `drugs` | D | `none` | Tidak ada narkoba. |
|  |  | `present` | Narkoba atau obat terlarang terlihat, misalnya ganja, pil, atau jarum suntik untuk narkoba. |
| `horror` | H | `none` | Tidak ada unsur horor. |
|  |  | `mild` | Suasana seram atau menegangkan tanpa detail yang mengerikan, misalnya tempat gelap, hantu kartun, atau monster yang tidak terlalu menakutkan. |
|  |  | `strong` | Gambar yang jelas dibuat untuk menakutkan, misalnya monster yang mengerikan, mayat, atau adegan horor yang intens. |
| `gambling` | C | `none` | Tidak ada perjudian. |
|  |  | `theme` | Tema judi tanpa permainan judi yang sedang dimainkan, misalnya latar kasino, chip poker, atau mesin slot sebagai hiasan. |
|  |  | `simulated` | Simulasi permainan judi dengan taruhan yang sedang dimainkan: kartu, mesin slot, rolet, atau permainan kasino lain. |
| `discrimination` | X | `none` | Tidak ada diskriminasi. |
|  |  | `present` | Stereotip yang merendahkan kelompok tertentu (ras, agama, bangsa) atau simbol kebencian yang diagungkan. Penggambaran sejarah yang netral tidak termasuk. |
| `human_realism` | R | `none` | Tidak ada manusia atau karakter mirip manusia. |
|  |  | `stylized` | Manusia bergaya kartun, anime, pixel art, atau low-poly. |
|  |  | `realistic` | Manusia yang tampak fotorealistis atau mendekati nyata. |
| `not_gameplay` | N | `none` | Gambar menunjukkan gameplay. |
|  |  | `menu` | Menu, antarmuka, peta, atau layar pengaturan. |
|  |  | `logo` | Logo atau judul game. |
|  |  | `key_art` | Ilustrasi promosi, poster, atau render karakter. |
|  |  | `text` | Layar berisi teks, misalnya daftar fitur, kutipan ulasan, atau penghargaan. |

## Files and Columns

UTF-8 CSV, comma separator, header row, lists joined with `|`, booleans as 0/1,
timestamps in ISO 8601 UTC. `images/{appid}/{appid}_{order_idx}.jpg` holds the files
listed in images.csv.

### games.csv

| Column | Meaning |
|---|---|
| `appid` | Steam app ID (stable identifier) |
| `name` | Store name at the last fetch |
| `developer` | First listed developer |
| `publisher` | First listed publisher |
| `release_date` | Release date as YYYY-MM-DD; empty when Steam gives no full date |
| `genres` | Steam genres, joined with | |
| `steamspy_rank` | Position by estimated owners on SteamSpy (1 = most owners) |
| `pegi_rating` | PEGI rating as sent by Steam (3, 7, 12, 16, 18) |
| `esrb_rating` | ESRB rating as sent by Steam (ec, e, e10, t, m, ao) |
| `label` | Age group: anak, remaja, or dewasa |
| `label_source` | PEGI, or ESRB when PEGI has no usable rating |
| `label_conflict` | 1 when PEGI and ESRB map to different groups (PEGI is used) |
| `content_ids` | Steam content descriptor IDs, joined with | |
| `dev_group` | Normalized first developer |
| `cv_group` | Cross-validation group: developer groups merged across duplicate editions |
| `n_images` | Rows for this game in images.csv |
| `last_fetched_at` | Last appdetails fetch, ISO 8601 UTC |

### images.csv

| Column | Meaning |
|---|---|
| `image_id` | Screenshot row ID in the app database (stable across exports) |
| `appid` | Game app ID (joins games.csv) |
| `order_idx` | 0-based position in the store gallery |
| `file` | Path of the 600x338 JPEG inside this export |
| `url_thumb` | Steam URL of the thumbnail |
| `url_full` | Steam URL of the full-resolution screenshot |
| `width` | Pixels |
| `height` | Pixels |
| `phash` | 64-bit perceptual hash (imagehash.phash) as 16 hex characters |

### games_all.csv

| Column | Meaning |
|---|---|
| `appid` | Every app ID ever scraped |
| `type` | Steam type (game, dlc, demo, ...) |
| `fetch_status` | pending, ok, unavailable, or failed |
| `label_status` | labeled, unmapped_rating (a rating the mapping gives no age group), invalid_rating, or no_rating |
| `is_explicit` | 1 when content IDs include an explicit category (never downloaded) |
| `eligible_for_download` | 1 when the game passes the rules before image checks |
| `in_dataset` | 1 when the game is in games.csv |
| `exclusion_reason` | First failing rule; empty for games in the dataset |
| `n_screenshots_available` | Screenshots in the store gallery |
| `n_screenshots_valid` | Downloaded screenshots that passed image QA |

### funnel.csv

| Column | Meaning |
|---|---|
| `step` | Cleaning step |
| `remaining` | Games left after the step |
| `removed` | Games removed at the step |
| `reason` | Exclusion reasons as reason:count, joined with | |

### annotations_games.csv

| Column | Meaning |
|---|---|
| `appid` | Game app ID (joins games.csv) |
| `round` | 1 for the main pass, 2 for the re-label of the same game |
| `codebook_version` | Codebook (guide text) version at the first save, or at the last save that changed the annotation |
| `direct_call` | The annotator's age group for the game, judged from its screenshots only |
| `visual_age` | Oldest visual age among the game's screenshots (rule below); empty when no screenshot carries evidence |
| `uncertain` | 1 when the annotator marked the call as uncertain |
| `recognized` | 1 when the annotator recognized the game from its screenshots |
| `notes` | Free-text notes |
| `active_seconds` | Time on the first save while the page was visible |
| `annotated_at` | First save, ISO 8601 UTC |
| `edited_at` | Last save that changed the annotation; empty when never edited |
| `edits` | Saves that changed the annotation after the first |
| `after_results_seen` | 1 when saved or last edited after the results were first opened |

### annotations_images.csv

| Column | Meaning |
|---|---|
| `image_id` | Screenshot row ID (joins images.csv) |
| `appid` | Game app ID |
| `round` | 1 for the main pass, 2 for the re-label |
| `codebook_version` | Codebook version at the first save, or at the last save that changed this screenshot's tags |
| `order_idx` | 0-based position in the store gallery |
| `<aspect>` | One column per codebook aspect, holding the level ID; empty when the aspect was not in the codebook when the screenshot was annotated |
| `visual_age` | anak, remaja, or dewasa from the rule below; empty for no evidence |
| `annotated_at` | First save, ISO 8601 UTC |
| `edited_at` | Last save that changed this screenshot's tags; empty when never edited |
| `after_results_seen` | 1 when saved or last edited after the results were first opened |

## Copyright

Screenshots are the copyrighted material of each game's developer or publisher. They are
included for non-commercial academic research only. Do not redistribute or publish them.
