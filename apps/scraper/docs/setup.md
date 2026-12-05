# Setup and Running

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

### Access From Other Devices

The web port binds to `${BIND_ADDRESS:-127.0.0.1}:${APP_PORT:-8000}` (set both in `.env`). Set
`BIND_ADDRESS=0.0.0.0` to reach it from other machines on the network, then run
`docker compose up -d` to recreate the web container.

Set `APP_PASSWORD` in `.env` to require HTTP Basic authentication on every page (any user name,
that password). `/health` stays open for the Docker healthcheck.


## Updating

```bash
git pull
uv sync && uv run alembic upgrade head                        # development
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up -d --build   # Docker (migrates on start)
```

A job that is running during a restart continues from its checkpoint.


## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

Tests never touch the network. A few fixture-driven tests need recorded Steam responses that are
not in this repo; they skip with a message.
