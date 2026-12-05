# Scraper

The tool that builds the dataset. It pulls games from Steam (store details, PEGI and ESRB ratings, screenshots), maps the ratings to three age groups, and exports a versioned dataset of CSV files plus images.

It's also the annotation platform. Screenshots are shown without the game's name, genre or rating, so the tags describe only what's on screen and aren't nudged by the official rating. The tags end up in the export next to the scraped data.

It's a FastAPI web app with a background worker, SQLite storage, and a small CLI, and it runs locally or with Docker Compose.

## Structure

```
app/            web app, scraper, worker, annotation, export
migrations/     database migrations (Alembic)
scripts/        database backup
tests/          tests
config.example.yaml, docker-compose.yml, Dockerfile
```

## Docs

- [Setup and running](docs/setup.md)
- [Using the scraper](docs/usage.md): scraping, gallery, annotation, CLI, exports
- [Data and backups](docs/operations.md)
