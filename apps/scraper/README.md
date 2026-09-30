# steam-age-dataset

A single-user web tool that scrapes Steam games (store screenshots plus PEGI and ESRB age
ratings), maps the ratings to three age groups (`anak`, `remaja`, `dewasa`), lets you browse and
quality-check what was collected, and exports a versioned dataset (CSV files plus an image folder).

## Setup

Everything lives inside this folder: the tools, the virtual environment, and all data.

```bash
# uv is installed into ./.tools/bin (git-ignored); put it on PATH for this shell
export PATH="$PWD/.tools/bin:$PATH"
uv sync                           # creates ./.venv; the uv cache lives in ./.cache/uv
cp config.example.yaml config.yaml
uv run alembic upgrade head       # creates ./data/db/app.sqlite
```

If `./.tools/bin/uv` is missing, install it there with
`curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.tools/bin" UV_NO_MODIFY_PATH=1 sh`.

## Running

Development (two terminals):

```bash
uv run uvicorn app.main:app --reload      # web UI on http://127.0.0.1:8000
uv run python -m app.worker               # background worker
```

Docker Compose (both services bind-mount `./data` and `./config.yaml` from this folder):

```bash
mkdir -p data && cp -n config.example.yaml config.yaml
docker compose up -d --build
curl -s 127.0.0.1:8000/health              # {"status":"ok"}
docker compose logs worker                 # shows idle polling
```

The web port binds to `${BIND_ADDRESS:-127.0.0.1}:${APP_PORT:-8000}` (set them in `.env`, see
`.env.example`).

## Checks

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest -q
```

Tests never touch the network. Fixture-driven tests read `reference/`, which is kept out of git;
on a checkout without it they are skipped with a message.

## Where Data Lives

| Path | Contents |
|---|---|
| `data/db/app.sqlite` | SQLite database (WAL mode); must stay on local disk |
| `data/images/{appid}/` | Downloaded 600×338 store thumbnails |
| `data/raw/` | Raw SteamSpy pages and gzipped `appdetails` responses |
| `data/exports/` | Dataset exports |

Screenshots are the developers' copyrighted material: never commit or upload them.
