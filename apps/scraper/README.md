# steam-age-dataset

A single-user web tool that scrapes Steam games (store screenshots plus PEGI and ESRB age
ratings), maps the ratings to three age groups (`anak`, `remaja`, `dewasa`), lets you browse and
quality-check what was collected, and exports a versioned dataset (CSV files plus an image
folder) for the modeling notebook.

Everything stays inside this folder: the tools, the virtual environment, and all data.

## Setup

```bash
# uv lives in ./.tools/bin (git-ignored); put it on PATH for this shell
export PATH="$PWD/.tools/bin:$PATH"
uv sync                               # ./.venv; the uv cache lives in ./.cache/uv
cp config.example.yaml config.yaml    # then edit if needed
uv run alembic upgrade head           # creates data/db/app.sqlite
```

If `./.tools/bin/uv` is missing, install it there:

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.tools/bin" UV_NO_MODIFY_PATH=1 sh
```

## Configuration

`config.yaml` (git-ignored; `config.example.yaml` documents every key) holds every rule value:
paths, the Steam region and User-Agent, rate limits, the screenshot cap, image QA thresholds, the
label maps, content flags, and UI settings. Relative paths resolve next to `config.yaml`. The app
validates the file on startup and names each bad value.

- **The database must be on local disk.** On startup the app reads `/proc/mounts` and refuses to
  run when `paths.db_path` is on NFS, SMB/CIFS, or another network file system. The image folder
  (`paths.images_dir`) may live on a share.
- Rate limits are the etiquette rules: `appdetails` requests are strictly sequential and at least
  `appdetails_interval_s` apart; SteamSpy `all` pages are at least 60 s apart (enforced across
  jobs and restarts). Only screenshot downloads run in parallel (`image_workers`).
- Environment variables (read by Docker Compose from `.env`, see `.env.example`):
  `BIND_ADDRESS`, `APP_PORT`, `APP_PASSWORD`, `GIT_COMMIT`.

## Running

### Development

```bash
uv run uvicorn app.main:app --reload      # web UI on http://127.0.0.1:8000
uv run python -m app.worker               # background worker (one per database)
```

### Docker Compose

Both services bind-mount `./data` and `./config.yaml` from this folder (no named volumes), and
run as UID/GID 1000 so files in `./data` stay owned by you.

```bash
mkdir -p data && cp -n config.example.yaml config.yaml && cp -n .env.example .env
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up -d --build
curl -s 127.0.0.1:${APP_PORT:-8000}/health # {"status":"ok"}
docker compose logs -f worker
```

`web` applies migrations (`alembic upgrade head`) and serves the UI; `worker` starts once `web` is
healthy. Only one worker may use a database at a time (`data/db/worker.lock`): stop the
development worker before starting the Docker one, or the second waits.

### Reaching It From Other Devices

The web port binds to `${BIND_ADDRESS:-127.0.0.1}:${APP_PORT:-8000}` (set both in `.env`). On
this server Caddy already listens on port 8000 of the LAN and Tailscale IPs, so use another port:

1. **LAN and Tailscale (current setup)**: `BIND_ADDRESS=0.0.0.0` and `APP_PORT=8010` publish the
   app on every interface of the VM: `http://192.168.1.218:8010` on the LAN,
   `http://100.65.60.65:8010` on the tailnet, and `http://127.0.0.1:8010` locally. Binding
   `0.0.0.0` instead of the two IPs keeps the container starting after a reboot even if
   Tailscale brings up its address after Docker.
2. **Tailscale only, with HTTPS**: keep `BIND_ADDRESS=127.0.0.1` and publish it with Tailscale
   Serve: `sudo tailscale serve --bg --https=8443 http://127.0.0.1:8010`, then open
   `https://<machine-name>.<tailnet>.ts.net:8443`. `tailscale serve status` shows it;
   `sudo tailscale serve reset` removes all Serve configuration on the machine.

After changing `.env`, run `docker compose up -d` to recreate the web container.

Set `APP_PASSWORD` in `.env` to require HTTP Basic authentication on every page (any user name,
that password). `/health` stays open for the Docker healthcheck.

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

## Updating

```bash
git pull
uv sync && uv run alembic upgrade head                        # development
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up -d --build   # Docker (migrates on start)
```

A job that is running during a restart continues from its checkpoint.

## Backup and Restore

`scripts/backup_db.sh DEST_DIR` makes a consistent online copy with SQLite's backup API (safe
while the app and worker run), names it `app_YYYYMMDD_HHMM.sqlite`, and runs
`PRAGMA integrity_check` on the copy. It needs only `python3`; `DB_PATH` overrides the default
`data/db/app.sqlite`.

```bash
scripts/backup_db.sh data/backups          # prints: ...: integrity_check ok, N games
```

A copy inside this folder does not protect against losing the disk; point `DEST_DIR` at another
disk or the TrueNAS share for real backups. Screenshots and raw responses can be re-downloaded;
the database is the part worth backing up.

Scheduling is left to you. With cron (`crontab -e`), nightly at 02:30:

```cron
30 2 * * * /opt/steam-age-dataset/scripts/backup_db.sh /mnt/backups/steam-age >> /opt/steam-age-dataset/data/backups/backup.log 2>&1
```

Or a systemd timer (`~/.config/systemd/user/steam-age-backup.service` and `.timer`):

```ini
# steam-age-backup.service
[Service]
Type=oneshot
ExecStart=/opt/steam-age-dataset/scripts/backup_db.sh /mnt/backups/steam-age

# steam-age-backup.timer
[Timer]
OnCalendar=*-*-* 02:30
Persistent=true

[Install]
WantedBy=timers.target
```

Enable it with `systemctl --user enable --now steam-age-backup.timer`.

**Restore**: stop the app (`docker compose down`, or stop uvicorn and the worker), copy the backup
over `data/db/app.sqlite`, delete `data/db/app.sqlite-wal` and `data/db/app.sqlite-shm` if they
exist, and start again.

## Where Data Lives

| Path | Contents |
|---|---|
| `data/db/app.sqlite` | SQLite database (WAL mode); must stay on local disk |
| `data/db/worker.lock` | Held by the running worker |
| `data/images/{appid}/` | Downloaded 600×338 store thumbnails |
| `data/raw/steamspy/` | SteamSpy pages, one file per page and day |
| `data/raw/appdetails/` | Latest `appdetails` response per app, gzipped |
| `data/exports/` | Dataset exports (and zips) |
| `data/backups/` | Default place for database backups |

Screenshots are the developers' copyrighted material: never commit or upload them. `data/` is
git-ignored.

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

Tests never touch the network. Fixture-driven tests read `reference/`, which is kept out of git;
on a checkout without it they are skipped with a message.
