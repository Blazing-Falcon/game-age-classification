"""Background worker: runs queued scrape jobs one at a time and recovers after crashes."""

from __future__ import annotations

import fcntl
import logging
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import IO

import httpx
from alembic.config import Config as AlembicConfig
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory

from app.config import PROJECT_ROOT, ConfigError, Settings, load_settings
from app.db import Database
from app.scraper.http import SteamHttp, make_client
from app.scraper.jobs import JobRunner, claim_next_job, recover_after_restart

log = logging.getLogger("app.worker")


def schema_is_current(db: Database) -> bool:
    alembic_cfg = AlembicConfig(str(PROJECT_ROOT / "alembic.ini"))
    head = ScriptDirectory.from_config(alembic_cfg).get_current_head()
    with db.engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision() == head


def try_lock(path: Path) -> IO[str] | None:
    """Hold an exclusive lock so only one worker uses this database. Two workers would run
    two jobs at once and break the sequential appdetails rule."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


class Worker:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.db = db
        self.client = client or make_client(settings)
        self.sleep = sleep
        self.clock = clock
        # One HTTP layer for the worker's lifetime keeps rate limits across jobs; the first
        # request after a start waits a full interval.
        self.http = SteamHttp(settings, self.client, sleep, clock)
        self.http.store.mark_start()

    def run_forever(self) -> None:
        poll = self.settings.worker.poll_interval_s
        idle_log_every = self.settings.worker.idle_log_interval_s
        while not schema_is_current(self.db):
            log.warning("database schema is not current; run `alembic upgrade head` (retrying)")
            self.sleep(poll)
        lock_path = self.settings.paths.db_path.parent / "worker.lock"
        while (lock := try_lock(lock_path)) is None:
            log.warning("another worker holds %s; waiting", lock_path)
            self.sleep(max(poll, idle_log_every))
        self._lock = lock
        for job_id in recover_after_restart(self.db):
            log.warning("job %s was interrupted; it is queued again", job_id)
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
        """Run the next job; return False when there is none."""
        job_id = claim_next_job(self.db)
        if job_id is None:
            return False
        log.info("job %s started", job_id)
        runner = JobRunner(self.settings, self.db, self.http, self.client, self.sleep, self.clock)
        status = runner.run(job_id)
        log.info("job %s %s", job_id, status)
        return True


def _exit_on_sigterm(_signum: int, _frame: FrameType | None) -> None:
    # Unwinds like a crash; the next start puts unfinished work back in the queue.
    raise SystemExit(0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("alembic").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = load_settings()
        db = Database(settings.paths.db_path)
    except ConfigError as exc:
        sys.exit(str(exc))
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    Worker(settings, db).run_forever()


if __name__ == "__main__":
    main()
