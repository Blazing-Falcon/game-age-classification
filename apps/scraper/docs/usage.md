# Using the Scraper

## Using It

- **Scrape** (`/scrape/new`): pick a preset (Test = first 20 games, Top 1,000 to Top 10,000, or a
  custom top N or page range) or paste app IDs. The estimate updates as you change the form.
  `Skip` (default) does not re-fetch games already fetched but still downloads missing
  screenshots; `Refresh details` re-fetches; `Refresh details and screenshots` also re-downloads.
- **Enrich** (`/scrape/enrich`, linked from Scrape): download more screenshots for the dataset
  games of chosen age groups (defaults `screenshots.enrich_labels_default` and
  `enrich_cap_default`). The page shows valid images per age group now and after, the downloads,
  and the disk space, then starts a plain app ID job with `skip` and that cap: no detail requests,
  only the missing screenshots below the cap. Export with a matching screenshots-per-game value;
  games with fewer screenshots give what they have, and the export page previews images per age
  group as you change it.
- **Jobs** (`/jobs/{id}`): live progress, pause/resume/cancel. Cancel keeps and finalizes what
  was collected; a later `skip` job continues. A restarted worker resumes interrupted jobs.
- **Games**, **Quality**, **Export**: browse with filters (all in the URL), check problems, and
  write exports.
- **Gallery** (`/gallery?seed=N`): every valid downloaded screenshot of the dataset games, in a
  random order fixed by the seed.
  It always opens with `ui.gallery_seed` from `config.yaml` (925688); Shuffle picks a new one. Clicking an image opens a viewer over the grid with the game it
  comes from and the game's label, descriptors, and flags; ←/→ step through the order, Esc or
  Back closes it, and the URL (`&image=ID`) reopens the same image. Labels on tiles are hidden
  until you turn them on; flagged images stay blurred until revealed.
- **Annotate** (`/annotate`): one dataset game at a time, without its name, genres, rank, or
  rating. It shows every valid downloaded screenshot of the game; screenshots added after a game
  was saved (by an enrichment) must be viewed before it can be saved again. Tag what each
  screenshot shows (violence, blood, gore, weapons, sexual content,
  substances, horror, gambling, discrimination, how realistic the humans look, and whether it is
  gameplay at all), then choose the age group the screenshots alone suggest. Every control has a
  key; `?` opens the guide (in Indonesian). Games come in a fixed random order
  (`annotation.queue_seed`), so wherever you stop, the games done so far are a random sample. The
  first `annotation.pilot_games` (20) games are a pilot, after which the app shows your pace.
  Skip moves a game to the end. About 10% of annotated games come back for a blind re-label at
  least 7 days later; `annotation.relabel_queue` (a CSV with an `appid` column) replaces that
  sample with a fixed list in file order. Every saved annotation stores
  `annotation.codebook_version`, so tags made under different guide texts can be told apart.
- **Annotations** (`/annotations`): progress, pace, the re-label round, and every annotated game
  with its tags, filters, and Edit. Official labels and agreement stay hidden until you press
  Show results; the first time is recorded, and exports mark annotations saved after it
  (`after_results_seen`), so a notebook can check whether seeing results changed later calls.
  The codebook (levels, keys, Indonesian definitions) and the visual-age rule live in
  `config.yaml` under `annotation`.

The CLI does the same without the browser:

```bash
uv run python -m app.cli scrape --preset test --wait    # also --top-n, --pages 2-4, --appids,
                                                        # --appids-file, --cap, --existing, --scope
uv run python -m app.cli stats                          # funnel, labels, screenshot totals
uv run python -m app.cli finalize                       # recompute editions, groups, exclusions
uv run python -m app.cli export --per-game 5 --zip      # also --no-images
```

In Docker: `docker compose exec web python -m app.cli stats`.


## Exports

`data/exports/dataset_{YYYYMMDD_HHMMSS}/` (UTC timestamp) holds `games.csv`, `images.csv`,
`games_all.csv`, `funnel.csv`, `annotations_games.csv` and `annotations_images.csv` (one row per
annotated game or screenshot and round, with `visual_age` computed from the tags by the rule in
`config.yaml`), `images/{appid}/{appid}_{order_idx}.jpg`, `README.md` (datasheet: provenance,
counts, funnel, rules, annotation protocol and codebook, column dictionary), and `manifest.json`. Images are hard links
when the export folder is on the same file system as `data/images`, otherwise copies. An export
runs finalize first so it matches the current rules.
