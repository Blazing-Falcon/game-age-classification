"""Scrape jobs: parameters, stages with checkpoints, progress, controls, and crash recovery.

Stages: candidates → details (screenshots download in parallel meanwhile) → screenshots
(drain the download queue) → finalize. `job_items` is the checkpoint: a restarted worker
continues with the items that are still pending.
"""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.config import DownloadScope, Settings
from app.core.groups import normalize_developer
from app.core.labels import (
    content_flags,
    eligible_for_download,
    map_label,
    pre_image_exclusion,
    should_download,
)
from app.core.parsing import STEAMSPY_PAGE_SIZE, AppDetails, ScreenshotRef, SteamSpyEntry
from app.db import Database, utcnow
from app.models import Game, Job, JobEvent, JobItem, Screenshot, SettingKV
from app.scraper.downloader import Downloader, DownloadResult, DownloadTask
from app.scraper.finalize import finalize_database, game_state, is_alias, recheck_game
from app.scraper.http import FetchError, SteamHttp
from app.scraper.steamspy import load_page, page_cache_path
from app.scraper.store import fetch_appdetails

log = logging.getLogger(__name__)


Preset = Literal["test", "top_1000", "top_5000", "top_10000", "custom", "appids"]
ExistingPolicy = Literal["skip", "refresh_details", "refresh_all"]

# Preset → (SteamSpy pages, candidate limit), SPEC section 10.
PRESETS: dict[str, tuple[range, int | None]] = {
    "test": (range(1), 20),
    "top_1000": (range(1), None),
    "top_5000": (range(5), None),
    "top_10000": (range(10), None),
}
TOP_N_MAX = 50_000
LAST_PAGE = TOP_N_MAX // STEAMSPY_PAGE_SIZE - 1

FINISHED_STATUSES = ("cancelled", "failed", "done")
CONTROL_CHECK_S = 1.0  # how often long waits look for pause and cancel requests
LATEST_KEPT = 8  # games shown in the job view's "Latest" strip
PROGRESS_EVERY_ITEMS = 100  # an info event every this many detail requests
TRIM_EVERY_EVENTS = 50
SQL_CHUNK = 500  # stay well below SQLite's bound-parameter limit

SECONDS_PER_DETAIL_KEY = "seconds_per_detail"
STEAMSPY_LAST_REQUEST_KEY = "steamspy_last_request_at"


# ---------- Parameters ----------


class JobParamsError(ValueError):
    """Readable validation errors for scrape parameters."""


class JobParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["steamspy", "appids"]
    preset: Preset
    top_n: int | None = Field(default=None, ge=1, le=TOP_N_MAX)
    pages: tuple[int, int] | None = None
    appids: list[int] = Field(default_factory=list)
    existing_policy: ExistingPolicy = "skip"
    screenshot_cap: int = Field(ge=1)
    download_scope: DownloadScope

    @field_validator("appids")
    @classmethod
    def _positive_unique(cls, appids: list[int]) -> list[int]:
        if any(appid <= 0 for appid in appids):
            raise ValueError("app IDs must be positive integers")
        return list(dict.fromkeys(appids))

    @model_validator(mode="after")
    def _consistent(self) -> JobParams:
        if (self.source == "appids") != (self.preset == "appids"):
            raise ValueError("source 'appids' goes with preset 'appids'")
        if self.source == "appids" and not self.appids:
            raise ValueError("paste at least one app ID")
        if self.preset == "custom":
            if (self.top_n is None) == (self.pages is None):
                raise ValueError("a custom scrape needs either top N or a page range")
            if self.pages and not (0 <= self.pages[0] <= self.pages[1] <= LAST_PAGE):
                raise ValueError(f"pages must be a range within 0-{LAST_PAGE}, like 2-4")
        return self

    def steamspy_plan(self) -> tuple[list[int], int | None]:
        """SteamSpy pages to read and the maximum number of candidates."""
        if self.preset in PRESETS:
            pages, limit = PRESETS[self.preset]
            return list(pages), limit
        if self.top_n is not None:
            return list(range(math.ceil(self.top_n / STEAMSPY_PAGE_SIZE))), self.top_n
        assert self.pages is not None
        return list(range(self.pages[0], self.pages[1] + 1)), None


def validate_params(data: dict[str, Any], settings: Settings) -> JobParams:
    defaults = {
        "screenshot_cap": settings.screenshots.cap_default,
        "download_scope": settings.screenshots.download_scope_default,
    }
    given = {key: value for key, value in data.items() if value is not None}
    try:
        params = JobParams.model_validate(defaults | given)
    except ValidationError as exc:
        messages = [
            f"{'.'.join(str(part) for part in err['loc']) or 'parameters'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise JobParamsError("; ".join(messages).replace("Value error, ", "")) from None
    if params.screenshot_cap > settings.screenshots.cap_max:
        raise JobParamsError(f"screenshot_cap must be at most {settings.screenshots.cap_max}")
    return params


def parse_appid_list(text: str) -> list[int]:
    """App IDs pasted one per line or comma-separated."""
    tokens = text.replace(",", " ").split()
    try:
        return [int(token) for token in tokens]
    except ValueError:
        raise JobParamsError(
            "app IDs must be whole numbers, one per line or comma-separated"
        ) from None


def parse_page_range(text: str) -> tuple[int, int]:
    """'2-4' → (2, 4); '3' → (3, 3)."""
    start, _, end = text.strip().partition("-")
    try:
        return int(start), int(end or start)
    except ValueError:
        raise JobParamsError("pages must look like 2-4") from None


# ---------- Jobs and events ----------


def create_job(db: Database, params: JobParams) -> int:
    with db.write() as session:
        job = Job(
            kind="scrape",
            params=params.model_dump(mode="json"),
            status="queued",
            created_at=utcnow(),
        )
        session.add(job)
        session.flush()
        add_event(session, job.id, "info", "queued")
        return job.id


def add_event(session: Session, job_id: int, level: str, message: str) -> None:
    session.add(JobEvent(job_id=job_id, ts=utcnow(), level=level, message=message))


def trim_events(session: Session, job_id: int, keep: int) -> None:
    cutoff = session.scalar(
        select(JobEvent.id)
        .where(JobEvent.job_id == job_id)
        .order_by(JobEvent.id.desc())
        .offset(keep - 1)
        .limit(1)
    )
    if cutoff is not None:
        session.execute(delete(JobEvent).where(JobEvent.job_id == job_id, JobEvent.id < cutoff))


class InvalidAction(ValueError):
    pass


def request_action(db: Database, job_id: int, action: str) -> str:
    """Apply pause, resume, or cancel from the UI or CLI; return the job's new status."""
    with db.write() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise InvalidAction(f"job {job_id} does not exist")
        status = job.status
        if action == "pause" and status == "running":
            job.requested_action = "pause"
            add_event(session, job_id, "info", "pause requested")
        elif action == "resume" and status == "paused":
            job.status = "queued"
            job.requested_action = None
            add_event(session, job_id, "info", "resume requested")
        elif action == "resume" and status == "running" and job.requested_action == "pause":
            job.requested_action = None
            add_event(session, job_id, "info", "pause withdrawn")
        elif action == "cancel" and status == "queued" and job.started_at is None:
            job.status = "cancelled"
            job.finished_at = utcnow()
            add_event(session, job_id, "info", "cancelled before it started")
        elif action == "cancel" and status in ("queued", "paused", "running"):
            # The worker stops the job, finalizes what was collected, then marks it cancelled.
            job.status = "cancelling"
            job.requested_action = "cancel"
            add_event(session, job_id, "info", "cancel requested")
        else:
            raise InvalidAction(f"cannot {action} a job that is {status}")
        return job.status


def recover_after_restart(db: Database) -> list[int]:
    """Put work interrupted by a crash or restart back in the queue."""
    with db.write() as session:
        recovered = []
        for job in session.scalars(select(Job).where(Job.status == "running")):
            if job.requested_action == "pause":
                job.status = "paused"
                job.requested_action = None
                add_event(session, job.id, "warning", "paused (the worker restarted)")
            else:
                job.status = "queued"
                add_event(session, job.id, "warning", "resumed after restart")
            recovered.append(job.id)
        session.execute(
            update(JobItem)
            .where(JobItem.details_status == "in_progress")
            .values(details_status="pending")
        )
        session.execute(
            update(Screenshot)
            .where(Screenshot.download_status == "downloading")
            .values(download_status="pending")
        )
        return recovered


def claim_next_job(db: Database) -> int | None:
    """Jobs waiting to be wound down go first, then the oldest queued job."""
    with db.write() as session:
        if session.scalar(select(func.count()).where(Job.status == "running")):
            return None
        job = (
            session.scalars(
                select(Job).where(Job.status == "cancelling").order_by(Job.id).limit(1)
            ).first()
            or session.scalars(
                select(Job).where(Job.status == "queued").order_by(Job.id).limit(1)
            ).first()
        )
        if job is None:
            return None
        if job.status == "queued":
            job.status = "running"
        job.started_at = job.started_at or utcnow()
        job.heartbeat_at = utcnow()
        return job.id


# ---------- Progress ----------


@dataclass
class Progress:
    stage: str = "candidates"
    candidates: Counter[str] = field(default_factory=Counter)  # total, done
    details: Counter[str] = field(default_factory=Counter)  # total, done, skipped, failed
    shots: Counter[str] = field(default_factory=Counter)  # total, done, failed, blank, dups
    funnel: Counter[str] = field(default_factory=Counter)
    labels: Counter[str] = field(default_factory=Counter)
    latest: deque[int] = field(default_factory=lambda: deque(maxlen=LATEST_KEPT))
    detail_times: deque[float] = field(default_factory=deque)  # request starts
    image_times: deque[float] = field(default_factory=deque)
    requests_this_run: int = 0
    first_request_at: float | None = None
    last_request_at: float | None = None

    def details_remaining(self) -> int:
        d = self.details
        return max(0, d["total"] - d["done"] - d["skipped"] - d["failed"])

    def shots_remaining(self) -> int:
        return max(0, self.shots["total"] - self.shots["done"] - self.shots["failed"])


def _rate_per_s(times: deque[float]) -> float | None:
    if len(times) < 2 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


def _keep_last(times: deque[float], window: int) -> None:
    while len(times) > window + 1:
        times.popleft()


# ---------- Runner ----------


class JobInterrupted(Exception):
    def __init__(self, action: str) -> None:
        super().__init__(action)
        self.action = action


class JobControl:
    """Reads pause and cancel requests. Its sleep checks them between short slices and calls
    `tick` so progress and the heartbeat keep flowing during long waits."""

    def __init__(
        self,
        db: Database,
        job_id: int,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
        tick: Callable[[], None],
    ) -> None:
        self.db = db
        self.job_id = job_id
        self._sleep = sleep
        self._clock = clock
        self._tick = tick

    def check(self) -> None:
        with self.db.read() as session:
            action = session.scalar(select(Job.requested_action).where(Job.id == self.job_id))
        if action in ("pause", "cancel"):
            raise JobInterrupted(action)

    def sleep(self, seconds: float) -> None:
        end = self._clock() + seconds
        while (remaining := end - self._clock()) > 0:
            self._sleep(min(remaining, CONTROL_CHECK_S))
            self.check()
            self._tick()


class JobRunner:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        http: SteamHttp,
        client: httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self.settings = settings
        self.db = db
        self.http = http
        self.client = client
        self.sleep = sleep
        self.clock = clock
        self.wall_clock = wall_clock

    def run(self, job_id: int) -> str:
        """Run a claimed job until it is done, paused, cancelled, or failed; return the status."""
        self.job_id = job_id
        with self.db.read() as session:
            job = session.get(Job, job_id)
            assert job is not None
            self.params = JobParams.model_validate(job.params)
        self.control = JobControl(self.db, job_id, self.sleep, self.clock, self.flush_progress)
        self.progress = Progress()
        self.downloader: Downloader | None = None
        self._counted: set[int] = set()
        self._last_flush = -math.inf
        self._events_since_trim = 0
        self.http.sleep = self.control.sleep
        self.http.on_warning = lambda message: self.event("warning", message)
        try:
            self.control.check()
            self._stage_candidates()
            self._stage_details_and_screenshots()
            return self._finish("done")
        except JobInterrupted as stop:
            self._wind_down()
            return self._pause() if stop.action == "pause" else self._finish("cancelled")
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self._wind_down()
            return self._fail(f"{type(exc).__name__}: {exc}")
        finally:
            if self.downloader is not None:
                self.downloader.abandon()
            self.http.sleep = self.sleep
            self.http.on_warning = log.warning

    # ----- events and progress -----

    def event(self, level: str, message: str) -> None:
        """Log and store an event. Never call it while a write session is open."""
        log.log(logging.getLevelNamesMapping()[level.upper()], "job %s: %s", self.job_id, message)
        with self.db.write() as session:
            add_event(session, self.job_id, level, message)
            self._events_since_trim += 1
            if self._events_since_trim >= TRIM_EVERY_EVENTS:
                trim_events(session, self.job_id, self.settings.worker.events_kept_per_job)
                self._events_since_trim = 0

    def _set_stage(self, stage: str) -> None:
        self.progress.stage = stage
        with self.db.write() as session:
            session.execute(update(Job).where(Job.id == self.job_id).values(stage=stage))
        self.flush_progress(force=True)

    def flush_progress(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_flush < self.settings.worker.progress_interval_s:
            return
        self._last_flush = now
        with self.db.write() as session:
            session.execute(
                update(Job)
                .where(Job.id == self.job_id)
                .values(progress=self.progress_json(), heartbeat_at=utcnow())
            )

    def progress_json(self) -> dict[str, Any]:
        p = self.progress
        detail_rate = _rate_per_s(p.detail_times)
        return {
            "stage": p.stage,
            "candidates": {"total": p.candidates["total"], "done": p.candidates["done"]},
            "details": {key: p.details[key] for key in ("total", "done", "skipped", "failed")}
            | {"rate_per_min": round(detail_rate * 60, 1) if detail_rate else None},
            "screenshots": {
                key: p.shots[key]
                for key in ("total", "done", "failed", "blank", "duplicate_in_game")
            },
            "funnel": {
                key: p.funnel[key]
                for key in (
                    "fetched",
                    "unavailable",
                    "games",
                    "labeled",
                    "explicit",
                    "eligible_for_download",
                )
            },
            "labels": {
                key: p.labels[key]
                for key in ("anak", "remaja", "dewasa", "source_pegi", "source_esrb", "conflicts")
            },
            "http": {
                "refused": self.http.stats.refused,
                "retries": self.http.stats.retries,
                "current_interval_s": round(self.http.store.interval, 2),
            },
            "eta_s": self._eta_s(),
            "latest_appids": list(reversed(p.latest)),
        }

    def _eta_s(self) -> int:
        p = self.progress
        if remaining := p.details_remaining():
            rate = _rate_per_s(p.detail_times)
            seconds_per_detail = 1 / rate if rate else self._seconds_per_detail_estimate()
            return round(remaining * seconds_per_detail)
        if remaining := p.shots_remaining():
            rate = _rate_per_s(p.image_times) or self.settings.estimates.images_per_second
            return round(remaining / rate)
        return 0

    def _seconds_per_detail_estimate(self) -> float:
        with self.db.read() as session:
            stored = session.get(SettingKV, SECONDS_PER_DETAIL_KEY)
        return float(stored.value) if stored else self.settings.estimates.seconds_per_detail

    # ----- stage 1: candidates -----

    def _stage_candidates(self) -> None:
        with self.db.read() as session:
            if session.scalar(select(func.count()).where(JobItem.job_id == self.job_id)):
                return  # resumed: the checkpoint already exists
        self._set_stage("candidates")
        if self.params.source == "appids":
            entries = [
                SteamSpyEntry(appid=appid, name=None, owners=None, rank=0)
                for appid in self.params.appids
            ]
        else:
            entries = self._steamspy_candidates()
        self._insert_candidates(entries)

    def _steamspy_candidates(self) -> list[SteamSpyEntry]:
        pages, limit = self.params.steamspy_plan()
        self.progress.candidates["total"] = limit or len(pages) * STEAMSPY_PAGE_SIZE
        collected: list[SteamSpyEntry] = []
        for page in pages:
            self.control.check()
            entries, source = self._steamspy_page(page)
            self.event("info", f"SteamSpy page {page}: {len(entries)} games ({source})")
            collected.extend(entries)
            self.progress.candidates["done"] = min(len(collected), limit or len(collected))
            self.flush_progress()
            if not entries or (limit is not None and len(collected) >= limit):
                break
        unique: dict[int, SteamSpyEntry] = {}
        for entry in collected:
            unique.setdefault(entry.appid, entry)
        entries = list(unique.values())
        return entries[:limit] if limit is not None else entries

    def _steamspy_page(self, page: int) -> tuple[list[SteamSpyEntry], str]:
        day = self.wall_clock().date()
        raw_dir = self.settings.paths.raw_dir
        if page_cache_path(raw_dir, page, day).exists():
            return load_page(self.http, raw_dir, page, day)[0], "cached today"
        # SteamSpy `all` requests stay 60 s apart across jobs and worker restarts.
        with self.db.read() as session:
            stored = session.get(SettingKV, STEAMSPY_LAST_REQUEST_KEY)
        if stored is not None:
            elapsed = (self.wall_clock() - datetime.fromisoformat(stored.value)).total_seconds()
            self.http.steamspy.restore_last_start(elapsed)
        try:
            return load_page(self.http, raw_dir, page, day)[0], "downloaded"
        finally:
            with self.db.write() as session:
                session.merge(
                    SettingKV(
                        key=STEAMSPY_LAST_REQUEST_KEY,
                        value=self.wall_clock().isoformat(),
                        updated_at=utcnow(),
                    )
                )

    def _insert_candidates(self, entries: Sequence[SteamSpyEntry]) -> None:
        now = utcnow()
        from_steamspy = self.params.source == "steamspy"
        skip_existing = self.params.existing_policy == "skip"
        skipped = 0
        with self.db.write() as session:
            known = _load_games(session, [entry.appid for entry in entries])
            for position, entry in enumerate(entries):
                game = known.get(entry.appid)
                if game is None:
                    game = _new_game(entry.appid, now)
                    session.add(game)
                    known[entry.appid] = game
                if from_steamspy:
                    game.steamspy_rank = entry.rank
                    game.steamspy_owners = entry.owners
                    game.name = game.name or entry.name
                status = "skipped" if skip_existing and game.fetch_status == "ok" else "pending"
                skipped += status == "skipped"
                session.add(
                    JobItem(
                        job_id=self.job_id,
                        appid=entry.appid,
                        position=position,
                        details_status=status,
                    )
                )
        self.progress.candidates["total"] = self.progress.candidates["done"] = len(entries)
        note = f", {skipped} already fetched (skipped)" if skipped else ""
        self.event("info", f"{len(entries)} candidates{note}")

    # ----- stages 2 and 3: details with parallel screenshots, then drain -----

    def _stage_details_and_screenshots(self) -> None:
        self._set_stage("details")
        self.downloader = Downloader(self.settings, self.client, self.sleep)
        self._queue_existing_screenshots()
        self._load_counters()

        with self.db.read() as session:
            pending = list(
                session.scalars(
                    select(JobItem.appid)
                    .where(JobItem.job_id == self.job_id, JobItem.details_status == "pending")
                    .order_by(JobItem.position)
                )
            )
        for appid in pending:
            self.control.check()
            self._process_item(appid)
            self._apply_results(self.downloader.collect())
            self.flush_progress()

        self._set_stage("screenshots")
        while self.downloader.busy:
            self.control.check()
            self._apply_results(self.downloader.collect(timeout=CONTROL_CHECK_S))
            self.flush_progress()
        self.downloader.stop()
        self.downloader = None

    def _process_item(self, appid: int) -> None:
        with self.db.write() as session:
            session.execute(
                update(JobItem)
                .where(JobItem.job_id == self.job_id, JobItem.appid == appid)
                .values(details_status="in_progress", attempts=JobItem.attempts + 1)
            )
        try:
            details = fetch_appdetails(self.http, self.settings, appid)
        except FetchError as exc:
            self._note_request()
            self._record_failure(appid, str(exc))
            return
        self._note_request()
        tasks, alias_note = self._store_details(appid, details)
        assert self.downloader is not None
        for task in tasks:
            self.downloader.submit(task)
        if alias_note:
            self.event("info", alias_note)
        if self.progress.requests_this_run % PROGRESS_EVERY_ITEMS == 0:
            d = self.progress.details
            self.event("info", f"details {d['done'] + d['failed']} of {d['total'] - d['skipped']}")

    def _note_request(self) -> None:
        """Rates use request start times: their spacing is what the rate limit controls."""
        p = self.progress
        started = self.http.store.last_start
        started = self.clock() if started is None else started
        p.requests_this_run += 1
        p.first_request_at = started if p.first_request_at is None else p.first_request_at
        p.last_request_at = started
        p.detail_times.append(started)
        _keep_last(p.detail_times, self.settings.worker.eta_window)

    def _record_failure(self, appid: int, error: str) -> None:
        with self.db.write() as session:
            session.execute(
                update(JobItem)
                .where(JobItem.job_id == self.job_id, JobItem.appid == appid)
                .values(details_status="failed", last_error=error)
            )
            game = session.get(Game, appid)
            if game is not None:
                game.fetch_error = error
                game.last_job_id = self.job_id
                if game.fetch_status != "ok":  # a failed refresh keeps the earlier data
                    game.fetch_status = "failed"
                    game.exclusion_reason = "fetch_failed"
        self.progress.details["failed"] += 1
        self.event("warning", f"app {appid}: fetch failed after retries ({error})")

    def _store_details(self, appid: int, details: AppDetails) -> tuple[list[DownloadTask], str]:
        now = utcnow()
        p = self.progress
        with self.db.write() as session:
            requested = _get_or_create_game(session, appid, now)
            requested.last_fetched_at = now
            requested.last_job_id = self.job_id
            requested.fetch_error = None
            session.execute(
                update(JobItem)
                .where(JobItem.job_id == self.job_id, JobItem.appid == appid)
                .values(details_status="done", last_error=None)
            )
            p.details["done"] += 1
            p.funnel["fetched"] += 1
            if not details.success:
                requested.fetch_status = "unavailable"
                requested.eligible_for_download = False
                requested.in_dataset = False
                requested.exclusion_reason = "unavailable"
                p.funnel["unavailable"] += 1
                p.latest.append(appid)
                return [], ""

            target, alias_note = requested, ""
            if details.canonical_appid != appid:
                requested.fetch_status = "ok"
                requested.canonical_appid = details.canonical_appid
                requested.name = details.name
                requested.type = details.type
                requested.eligible_for_download = False
                requested.in_dataset = False
                requested.exclusion_reason = "alias"
                target = _get_or_create_game(session, details.canonical_appid, now)
                target.last_fetched_at = now
                target.last_job_id = self.job_id
                target.fetch_error = None
                alias_note = f"app {appid} is served as app {details.canonical_appid}"

            want_download = self._apply_details(target, details)
            tasks = self._track_shots(
                session,
                target.appid,
                lambda: self._sync_screenshots(
                    session, target.appid, details.screenshots, want_download
                ),
            )
            p.latest.append(target.appid)
            return tasks, alias_note

    def _apply_details(self, game: Game, details: AppDetails) -> bool:
        """Store parsed details and labels on the game; return whether to download."""
        settings = self.settings
        pegi = details.boards.get("pegi")
        esrb = details.boards.get("esrb")
        igrs = details.boards.get("igrs")
        labels = map_label(pegi, esrb, settings.labels)
        is_explicit, is_blurred = content_flags(details.content_ids, settings.content_flags)

        game.fetch_status = "ok"
        game.canonical_appid = None
        game.name = details.name
        game.type = details.type
        game.developers = details.developers
        game.publishers = details.publishers
        game.genres = details.genres
        game.release_date_text = details.release_date_text
        game.release_date = details.release_date
        game.required_age = details.required_age
        game.ratings_raw = details.ratings_raw
        game.pegi_rating = pegi.rating if pegi else None
        game.pegi_descriptors = pegi.descriptors if pegi else []
        game.esrb_rating = esrb.rating if esrb else None
        game.esrb_descriptors = esrb.descriptors if esrb else []
        game.esrb_interactive = esrb.interactive_elements if esrb else []
        game.igrs_steam_rating = igrs.rating if igrs else None
        game.igrs_steam_descriptors = igrs.descriptors if igrs else []
        game.content_ids = details.content_ids
        game.content_notes = details.content_notes
        game.is_explicit = is_explicit
        game.is_blurred = is_blurred
        game.label = labels.label
        game.label_source = labels.label_source
        game.label_conflict = labels.label_conflict
        game.label_status = labels.label_status
        game.esrb_pending = labels.esrb_pending
        game.n_screenshots_available = len(details.screenshots)
        game.dev_group = normalize_developer(
            details.developers, game.appid, settings.groups.developer_stopwords
        )

        state = game_state(game)
        game.eligible_for_download = eligible_for_download(state)
        game.exclusion_reason = pre_image_exclusion(state)
        if game.exclusion_reason:
            game.in_dataset = False  # eligible games keep their flag until finalize

        if details.type == "game":
            funnel = self.progress.funnel
            funnel["games"] += 1
            funnel["explicit"] += is_explicit
            funnel["eligible_for_download"] += game.eligible_for_download
            if game.label:
                funnel["labeled"] += 1
                self._count_label(game)
        return should_download(state, self.params.download_scope)

    def _count_label(self, game: Game) -> None:
        counts = self.progress.labels
        counts[game.label or ""] += 1
        counts["source_pegi" if game.label_source == "PEGI" else "source_esrb"] += 1
        counts["conflicts"] += game.label_conflict

    def _sync_screenshots(
        self,
        session: Session,
        appid: int,
        refs: Sequence[ScreenshotRef],
        want_download: bool,
    ) -> list[DownloadTask]:
        cap = self.params.screenshot_cap
        redownload = self.params.existing_policy == "refresh_all"
        existing = {
            shot.order_idx: shot
            for shot in session.scalars(select(Screenshot).where(Screenshot.appid == appid))
        }
        for ref in refs:
            shot = existing.pop(ref.order_idx, None)
            if shot is None:
                shot = Screenshot(
                    appid=appid,
                    order_idx=ref.order_idx,
                    url_thumb=ref.url_thumb,
                    download_status="not_requested",
                )
                session.add(shot)
            elif _url_path(shot.url_thumb) != _url_path(ref.url_thumb) or (
                redownload and ref.order_idx < cap
            ):
                _forget_download(shot)
            shot.steam_id = ref.steam_id
            shot.url_thumb = ref.url_thumb
            shot.url_full = ref.url_full
            if not want_download and shot.download_status in ("pending", "downloading"):
                shot.download_status = "not_requested"
        for stale in existing.values():  # the gallery got shorter; files stay on disk
            session.delete(stale)
        session.flush()
        return _queue_downloads(session, [appid], cap if want_download else 0)

    def _queue_existing_screenshots(self) -> None:
        """Hand the downloader what is already due: screenshots left pending by an interrupted
        run, and missing ones within the cap for games this job skipped."""
        with self.db.write() as session:
            items = session.execute(
                select(JobItem.appid, JobItem.details_status).where(
                    JobItem.job_id == self.job_id,
                    JobItem.details_status.in_(("done", "skipped")),
                )
            ).all()
            games = _load_games(session, [appid for appid, _ in items])
            resume_only, fill_to_cap = [], []
            for appid, status in items:
                game = _resolve_alias(session, games[appid])
                if not should_download(game_state(game), self.params.download_scope):
                    session.execute(
                        update(Screenshot)
                        .where(
                            Screenshot.appid == game.appid,
                            Screenshot.download_status.in_(("pending", "downloading")),
                        )
                        .values(download_status="not_requested")
                    )
                elif status == "skipped":
                    fill_to_cap.append(game.appid)
                else:
                    resume_only.append(game.appid)
            tasks = _queue_downloads(session, fill_to_cap, self.params.screenshot_cap)
            tasks += _queue_downloads(session, resume_only, 0)
        assert self.downloader is not None
        for task in tasks:
            self.downloader.submit(task)

    def _apply_results(self, results: list[DownloadResult]) -> None:
        if not results:
            return
        by_game: dict[int, list[DownloadResult]] = defaultdict(list)
        for result in results:
            by_game[result.task.appid].append(result)
            self.progress.image_times.append(self.clock())
        _keep_last(self.progress.image_times, self.settings.worker.eta_window)
        with self.db.write() as session:
            for appid, game_results in by_game.items():
                store = partial(self._store_results, session, appid, game_results)
                self._track_shots(session, appid, store)

    def _store_results(self, session: Session, appid: int, results: list[DownloadResult]) -> None:
        for result in results:
            shot = session.get(Screenshot, result.task.screenshot_id)
            if shot is None or shot.url_thumb != result.task.url:
                continue  # the gallery changed while this download was running
            if result.local_path is None or result.qa is None:
                shot.download_status = "failed"
                shot.download_error = result.error
                continue
            shot.download_status = "downloaded"
            shot.download_error = None
            shot.local_path = result.local_path
            shot.bytes = result.size
            shot.downloaded_at = utcnow()
            shot.width = result.qa.width
            shot.height = result.qa.height
            shot.gray_std = result.qa.gray_std
            shot.phash = result.qa.phash
            shot.qa_status = result.qa.qa_status
        session.flush()
        recheck_game(session, appid, self.settings)

    def _track_shots[R](self, session: Session, appid: int, change: Callable[[], R]) -> R:
        """Run `change` on one game's screenshots and move the job's screenshot counters by
        the difference, so counts stay exact however the statuses moved."""
        before = _shot_counts(session, appid) if appid in self._counted else Counter()
        outcome = change()
        session.flush()
        self.progress.shots.update(_shot_counts(session, appid))
        self.progress.shots.subtract(before)
        self._counted.add(appid)
        return outcome

    def _load_counters(self) -> None:
        """Rebuild the job's counters from the database, so a resumed job reports exact totals."""
        p = self.progress
        for counter in (p.candidates, p.details, p.funnel, p.labels, p.shots):
            counter.clear()
        self._counted.clear()
        with self.db.read() as session:
            items = session.execute(
                select(JobItem.appid, JobItem.details_status).where(JobItem.job_id == self.job_id)
            ).all()
            p.candidates["total"] = p.candidates["done"] = p.details["total"] = len(items)
            games = _load_games(session, [appid for appid, _ in items])
            for appid, status in items:
                p.details[status] += 1
                if status not in ("done", "skipped") or appid not in games:
                    continue
                game = _resolve_alias(session, games[appid])
                if game.appid not in self._counted:
                    p.shots.update(_shot_counts(session, game.appid))
                    self._counted.add(game.appid)
                if status == "skipped":
                    continue
                p.funnel["fetched"] += 1
                if game.fetch_status == "unavailable":
                    p.funnel["unavailable"] += 1
                elif game.type == "game":
                    p.funnel["games"] += 1
                    p.funnel["explicit"] += game.is_explicit
                    p.funnel["eligible_for_download"] += game.eligible_for_download
                    if game.label:
                        p.funnel["labeled"] += 1
                        self._count_label(game)

    # ----- wind down, pause, finish -----

    def _wind_down(self) -> None:
        """Let in-flight downloads finish, keep their results, and put unstarted work back."""
        if self.downloader is not None:
            results, not_started = self.downloader.stop()
            self.downloader = None
            self._apply_results(results)
            if not_started:
                with self.db.write() as session:
                    for chunk in chunked([task.screenshot_id for task in not_started]):
                        session.execute(
                            update(Screenshot)
                            .where(
                                Screenshot.id.in_(chunk),
                                Screenshot.download_status == "downloading",
                            )
                            .values(download_status="pending")
                        )
        with self.db.write() as session:
            session.execute(
                update(JobItem)
                .where(JobItem.job_id == self.job_id, JobItem.details_status == "in_progress")
                .values(details_status="pending")
            )

    def _pause(self) -> str:
        with self.db.write() as session:
            job = session.get(Job, self.job_id)
            assert job is not None
            job.status = "paused"
            job.requested_action = None
            add_event(session, self.job_id, "info", "paused")
        self.flush_progress(force=True)
        return "paused"

    def _finish(self, status: str) -> str:
        self._set_stage("finalize")
        summary = finalize_database(self.db, self.settings)
        self._load_counters()
        seconds_per_detail = self._store_measured_rate()
        snapshot = self.progress_json()
        result = {
            key: snapshot[key] for key in ("details", "screenshots", "funnel", "labels", "http")
        } | {"seconds_per_detail": seconds_per_detail, "database": summary}
        with self.db.write() as session:
            job = session.get(Job, self.job_id)
            assert job is not None
            job.status = status
            job.requested_action = None
            job.finished_at = utcnow()
            job.result = result
            add_event(
                session,
                self.job_id,
                "info",
                f"{status}: {summary['in_dataset']} games in the dataset, "
                f"{summary['games_total']} app IDs in the database",
            )
            trim_events(session, self.job_id, self.settings.worker.events_kept_per_job)
        self.flush_progress(force=True)
        return status

    def _fail(self, error: str) -> str:
        with self.db.write() as session:
            job = session.get(Job, self.job_id)
            assert job is not None
            job.status = "failed"
            job.error = error
            job.requested_action = None
            job.finished_at = utcnow()
            add_event(session, self.job_id, "error", f"failed: {error}")
        self.flush_progress(force=True)
        return "failed"

    def _store_measured_rate(self) -> float | None:
        """Mean time between consecutive detail requests in this run (retries and 429 waits
        included), which is what a new job's estimate needs."""
        p = self.progress
        if p.requests_this_run < 2 or p.first_request_at is None or p.last_request_at is None:
            return None
        measured = round((p.last_request_at - p.first_request_at) / (p.requests_this_run - 1), 3)
        with self.db.write() as session:
            session.merge(
                SettingKV(key=SECONDS_PER_DETAIL_KEY, value=measured, updated_at=utcnow())
            )
        return measured


# ---------- Helpers ----------


def _get_or_create_game(session: Session, appid: int, now: datetime) -> Game:
    game = session.get(Game, appid)
    if game is None:
        game = _new_game(appid, now)
        session.add(game)
    return game


def _new_game(appid: int, now: datetime) -> Game:
    return Game(
        appid=appid, fetch_status="pending", first_seen_at=now, exclusion_reason="not_fetched"
    )


def _resolve_alias(session: Session, game: Game) -> Game:
    if is_alias(game):
        target = session.get(Game, game.canonical_appid)
        if target is not None:
            return target
    return game


def _forget_download(shot: Screenshot) -> None:
    shot.download_status = "not_requested"
    shot.download_error = shot.local_path = shot.bytes = shot.downloaded_at = None
    shot.width = shot.height = shot.gray_std = shot.phash = shot.qa_status = None


def _queue_downloads(session: Session, appids: Iterable[int], cap: int) -> list[DownloadTask]:
    """Request screenshots below `cap` that are missing or failed, then hand every pending
    screenshot of these games to the downloader (status `downloading`)."""
    tasks = []
    for chunk in chunked(list(appids)):
        shots = session.scalars(
            select(Screenshot)
            .where(Screenshot.appid.in_(chunk))
            .order_by(Screenshot.appid, Screenshot.order_idx)
        )
        for shot in shots:
            if shot.order_idx < cap and shot.download_status in ("not_requested", "failed"):
                shot.download_status = "pending"
                shot.download_error = None
            if shot.download_status == "pending":
                shot.download_status = "downloading"
                tasks.append(DownloadTask(shot.id, shot.appid, shot.order_idx, shot.url_thumb))
    return tasks


def _shot_counts(session: Session, appid: int) -> Counter[str]:
    """One game's requested screenshots, counted the way the progress JSON reports them."""
    counts: Counter[str] = Counter()
    rows = session.execute(
        select(Screenshot.download_status, Screenshot.qa_status, func.count())
        .where(Screenshot.appid == appid, Screenshot.download_status != "not_requested")
        .group_by(Screenshot.download_status, Screenshot.qa_status)
    )
    for status, qa_status, count in rows:
        counts["total"] += count
        if status == "downloaded":
            counts["done"] += count
        elif status == "failed":
            counts["failed"] += count
        if qa_status in ("blank", "duplicate_in_game"):
            counts[qa_status] += count
    return counts


def _url_path(url: str | None) -> str:
    """Steam changes the `?t=` query whenever a store page updates; the path names the image."""
    return urlsplit(url or "").path


def _load_games(session: Session, appids: Sequence[int]) -> dict[int, Game]:
    games: dict[int, Game] = {}
    for chunk in chunked(list(appids)):
        query = select(Game).where(Game.appid.in_(chunk))
        games.update((game.appid, game) for game in session.scalars(query))
    return games


def chunked[T](items: list[T], size: int = SQL_CHUNK) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
