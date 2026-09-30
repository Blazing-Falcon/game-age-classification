from datetime import UTC, datetime, timedelta, timezone

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import text

from app.db import Database
from app.models import Base, Job


def test_migrations_match_the_models(db: Database):
    with db.engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert diff == []


def test_database_uses_wal_and_foreign_keys(db: Database):
    with db.read() as session:
        assert session.execute(text("PRAGMA journal_mode")).scalar() == "wal"
        assert session.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert session.execute(text("PRAGMA busy_timeout")).scalar() == 5000


def test_timestamps_are_stored_as_iso_utc(db: Database):
    created = datetime(2026, 9, 30, 11, 0, tzinfo=timezone(timedelta(hours=7)))
    with db.write() as session:
        session.add(Job(kind="scrape", params={}, status="queued", created_at=created))

    with db.read() as session:
        stored = session.execute(text("SELECT created_at FROM jobs")).scalar()
        job = session.query(Job).one()

    assert stored == "2026-09-30T04:00:00.000+00:00"
    assert job.created_at == created
    assert job.created_at.tzinfo is not None and job.created_at.utcoffset() == UTC.utcoffset(None)
