"""SQLite engine with WAL pragmas, UTC timestamp storage, and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, String, create_engine, event
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import TypeDecorator

from app.config import ConfigError


def utcnow() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Timezone-aware datetime stored as ISO 8601 text in UTC."""

    impl = String(32)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> str | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError(f"naive datetime {value!r}; use app.db.utcnow()")
        return value.astimezone(UTC).isoformat(timespec="milliseconds")

    def process_result_value(self, value: str | None, dialect: Dialect) -> datetime | None:
        return None if value is None else datetime.fromisoformat(value)


# SQLite locking and WAL are unreliable on these (sqlite.org/useovernet.html).
NETWORK_FILESYSTEMS = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "smbfs",
        "9p",
        "fuse.sshfs",
        "fuse.rclone",
        "ceph",
        "glusterfs",
        "fuse.glusterfs",
        "lustre",
        "afs",
        "davfs",
    }
)


def filesystem_type(path: Path, mounts: str) -> str | None:
    """File system type of the mount that holds `path`, from /proc/mounts text."""
    best_point, best_type = "", None
    for line in mounts.splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        point = fields[1].replace("\\040", " ")
        if (path == Path(point) or Path(point) in path.parents) and len(point) > len(best_point):
            best_point, best_type = point, fields[2]
    return best_type


def ensure_local_disk(db_path: Path, mounts_file: Path = Path("/proc/mounts")) -> None:
    try:
        mounts = mounts_file.read_text(encoding="utf-8")
    except OSError:
        return  # not Linux; nothing to check
    fstype = filesystem_type(db_path.resolve(), mounts)
    if fstype in NETWORK_FILESYSTEMS:
        raise ConfigError(
            f"db_path {db_path} is on a network file system ({fstype}). SQLite needs local "
            "disk; keep data/db on the VM's own disk (the image folder may stay on a share)."
        )


def create_db_engine(db_path: Path) -> Engine:
    ensure_local_disk(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", _on_connect)
    event.listen(engine, "begin", _on_begin)
    return engine


def _on_connect(dbapi_connection: Any, _record: Any) -> None:
    # Stop pysqlite from issuing its own BEGIN so _on_begin controls the transaction mode.
    dbapi_connection.isolation_level = None
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


def _on_begin(connection: Connection) -> None:
    # A deferred transaction that reads and then writes fails immediately with SQLITE_BUSY
    # when another process committed in between. Writers take the lock up front instead.
    immediate = connection.get_execution_options().get("sqlite_immediate", False)
    connection.exec_driver_sql("BEGIN IMMEDIATE" if immediate else "BEGIN")


class Database:
    """Read sessions use deferred transactions; write sessions use BEGIN IMMEDIATE."""

    def __init__(self, db_path: Path) -> None:
        self.path = db_path
        self.engine = create_db_engine(db_path)
        self._read = sessionmaker(self.engine, expire_on_commit=False)
        self._write = sessionmaker(
            self.engine.execution_options(sqlite_immediate=True), expire_on_commit=False
        )

    @contextmanager
    def read(self) -> Iterator[Session]:
        with self._read() as session:
            yield session

    @contextmanager
    def write(self) -> Iterator[Session]:
        """Commit on success, roll back on error."""
        with self._write.begin() as session:
            yield session

    def dispose(self) -> None:
        self.engine.dispose()
