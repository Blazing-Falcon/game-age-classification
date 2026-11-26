from datetime import UTC, datetime, timedelta, timezone

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from app.db import Database
from app.models import Base, Game
from tests.conftest import fixture_session


def test_migrations_match_the_models(db: Database):
    with db.engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert diff == []


def test_database_rejects_writes(db: Database, settings):
    assert settings.paths.db_path.stat().st_mode & 0o777 == 0o444
    with db.read() as session, pytest.raises(OperationalError, match="readonly database"):
        session.execute(text("CREATE TABLE unwanted (id INTEGER)"))


def test_timestamps_are_stored_as_iso_utc(db: Database, settings):
    created = datetime(2026, 9, 30, 11, 0, tzinfo=timezone(timedelta(hours=7)))
    with fixture_session(settings) as session:
        session.add(Game(appid=1, first_seen_at=created))

    with db.read() as session:
        stored = session.execute(text("SELECT first_seen_at FROM games")).scalar()
        game = session.get(Game, 1)

    assert stored == "2026-09-30T04:00:00.000+00:00"
    assert game.first_seen_at == created
    assert game.first_seen_at.utcoffset() == UTC.utcoffset(None)


def test_concurrent_reads_from_many_threads_keep_their_connections(db: Database):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(32)

    def read(_: int) -> int:
        barrier.wait()
        with db.read() as session:
            return session.execute(text("SELECT count(*) FROM games")).scalar_one()

    with ThreadPoolExecutor(max_workers=32) as pool:
        counts = list(pool.map(read, range(32)))
    assert len(set(counts)) == 1
