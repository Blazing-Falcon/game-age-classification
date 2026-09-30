"""Background worker: runs queued scrape jobs one at a time and recovers after crashes."""

from __future__ import annotations

import logging
import signal
import sys
import time
from collections.abc import Callable
from types import FrameType

from alembic.config import Config as AlembicConfig
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from app.config import PROJECT_ROOT, ConfigError, Settings, load_settings
from app.db import Database

log = logging.getLogger("app.worker")


def schema_is_current(db: Database) -> bool:
    alembic_cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    head = ScriptDirectory.from_config(alembic_cfg).get_current_head()
    with db.engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision() == head


class Worker:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.db = db
        self.sleep = sleep
        self.clock = clock

    def run_forever(self) -> None:
        poll = self.settings.worker.poll_interval_s
        idle_log_every = self.settings.worker.idle_log_interval_s
        while not schema_is_current(self.db):
            log.warning("database schema is not current; run `alembic upgrade head` (retrying)")
            self.sleep(poll)
        last_idle_log: float | None = None
        while True:
            if self.run_next_job():
                last_idle_log = None
                continue
            now = self.clock()
            if last_idle_log is None or now - last_idle_log >= idle_log_every:
                log.info("idle, polling for jobs every %gs", poll)
                last_idle_log = now
            self.sleep(poll)

    def run_next_job(self) -> bool:
        """Run the oldest queued job; return False when there is none."""
        return False


def _exit_on_sigterm(_signum: int, _frame: FrameType | None) -> None:
    # Unwinds like a crash; the next start puts unfinished work back in the queue.
    raise SystemExit(0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("alembic").setLevel(logging.WARNING)
    try:
        settings = load_settings()
    except ConfigError as exc:
        sys.exit(str(exc))
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    Worker(settings, Database(settings.paths.db_path)).run_forever()


if __name__ == "__main__":
    main()
