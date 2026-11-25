# Steam Age Dataset

A read-only website for a frozen collection of Steam games and screenshots. It shows
PEGI and ESRB labels, age groups, annotations, dataset quality, and export downloads
in Indonesian and English. The Predict and Research pages are placeholders.

## Run

Copy `config.example.yaml` to `config.yaml` and set the paths and frozen export name.
The app checks `db.expected_revision` and loads the export manifest at startup.

```sh
docker compose up --build
```

Open `http://127.0.0.1:8000`. Set `APP_PORT` to change the port. `APP_PASSWORD` is
empty by default. Set it to enable HTTP Basic authentication.

With project dependencies installed, use `python -m uvicorn app.main:app --port 8020
--workers 1` for local development and `python -m app.cli stats` for database totals.

## Data Layout

Paths in `config.yaml` are relative to the config file. Use `APP_CONFIG` to select
a different file.

- `data/db/app.sqlite` holds the frozen SQLite database at revision `0003`.
- `data/images/` holds local screenshots at the paths stored in the database.
- `data/exports/<export_name>/` holds the manifest and downloadable files.
- `data/exports/<export_name>.zip` and `<export_name>.zip.sha256` hold the archive and checksum.
- `data/raw/appdetails/` can hold optional saved Steam metadata for game detail pages.

Give the web service read access to these files. Alembic migrations are used to build
test databases.
