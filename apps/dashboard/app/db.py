"""Read-only SQLite connections and UTC timestamp storage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import connect

from sqlalchemy import String, create_engine
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import QueuePool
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


class Database:
    def __init__(self, db_path: Path) -> None:
        ensure_local_disk(db_path)
        uri = f"{db_path.resolve().as_uri()}?mode=ro&immutable=1"
        # The "sqlite://" URL would select SingletonThreadPool, which closes the connections of
        # other threads once more than five threads have used it; request threads share a queue.
        self.engine = create_engine(
            "sqlite://",
            creator=lambda: connect(uri, uri=True, check_same_thread=False),
            poolclass=QueuePool,
            pool_size=10,
            max_overflow=30,
        )
        self._read = sessionmaker(self.engine, autoflush=False, expire_on_commit=False)

    def check_revision(self, expected: str) -> None:
        try:
            with self.engine.connect() as connection:
                revisions = (
                    connection.exec_driver_sql("SELECT version_num FROM alembic_version")
                    .scalars()
                    .all()
                )
        except SQLAlchemyError as exc:
            raise ConfigError(
                f"Cannot read database revision (expected {expected}): {exc}"
            ) from None
        if revisions != [expected]:
            actual = ", ".join(revisions) or "missing"
            raise ConfigError(f"Database revision {actual}; expected {expected}.")

    @contextmanager
    def read(self) -> Iterator[Session]:
        with self._read() as session:
            yield session

    def dispose(self) -> None:
        self.engine.dispose()
