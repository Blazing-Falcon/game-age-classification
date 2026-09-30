"""Scrape duration estimate shown on the form before a job starts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.parsing import STEAMSPY_PAGE_SIZE, parse_steamspy_page
from app.models import Game, SettingKV
from app.scraper.jobs import SECONDS_PER_DETAIL_KEY, JobParams, chunked
from app.scraper.steamspy import page_cache_path


@dataclass(frozen=True)
class Estimate:
    candidates: int  # app IDs the job will consider (an upper bound when not exact)
    to_fetch: int  # of those, the ones needing an appdetails request
    exact: bool
    seconds_per_detail: float
    rate_measured: bool
    uncached_pages: int
    steamspy_wait_s: float
    total_s: float


def estimate(session: Session, settings: Settings, params: JobParams, today: date) -> Estimate:
    stored = session.get(SettingKV, SECONDS_PER_DETAIL_KEY)
    seconds_per_detail = float(stored.value) if stored else settings.estimates.seconds_per_detail

    uncached = 0
    exact = True
    if params.source == "appids":
        appids: list[int] | None = params.appids
    else:
        pages, limit = params.steamspy_plan()
        appids = []
        for page in pages:
            path = page_cache_path(settings.paths.raw_dir, page, today)
            if not path.exists():
                uncached += 1
                continue
            appids.extend(_cached_page(path, path.stat().st_mtime_ns, page))
        if uncached:
            exact = False
            appids = None
            candidates = limit or len(pages) * STEAMSPY_PAGE_SIZE
        elif limit is not None:
            appids = list(dict.fromkeys(appids))[:limit]

    if appids is None:
        to_fetch = candidates
    else:
        appids = list(dict.fromkeys(appids))
        candidates = len(appids)
        to_fetch = candidates
        if params.existing_policy == "skip":
            to_fetch -= _count_fetched(session, appids)

    steamspy_wait = max(0, uncached - 1) * settings.rate_limits.steamspy_all_interval_s
    return Estimate(
        candidates=candidates,
        to_fetch=to_fetch,
        exact=exact,
        seconds_per_detail=seconds_per_detail,
        rate_measured=stored is not None,
        uncached_pages=uncached,
        steamspy_wait_s=steamspy_wait,
        total_s=to_fetch * seconds_per_detail + steamspy_wait,
    )


@lru_cache(maxsize=16)
def _cached_page(path: Path, _mtime_ns: int, page: int) -> tuple[int, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(entry.appid for entry in parse_steamspy_page(payload, page))


def _count_fetched(session: Session, appids: list[int]) -> int:
    count = 0
    for chunk in chunked(appids):
        count += len(
            session.scalars(
                select(Game.appid).where(Game.appid.in_(chunk), Game.fetch_status == "ok")
            ).all()
        )
    return count
