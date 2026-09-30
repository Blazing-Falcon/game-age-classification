"""SteamSpy `all` pages, cached on disk per UTC day."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from app.core.parsing import MalformedResponse, SteamSpyEntry, parse_steamspy_page
from app.scraper.files import write_atomic
from app.scraper.http import SteamHttp

STEAMSPY_URL = "https://steamspy.com/api.php"


def page_cache_path(raw_dir: Path, page: int, day: date) -> Path:
    return raw_dir / "steamspy" / f"page_{page}_{day:%Y%m%d}.json"


def load_page(
    http: SteamHttp, raw_dir: Path, page: int, day: date
) -> tuple[list[SteamSpyEntry], bool]:
    """Entries of one page and whether they came from today's cache."""
    cache = page_cache_path(raw_dir, page, day)
    if cache.exists():
        return parse_steamspy_page(json.loads(cache.read_text(encoding="utf-8")), page), True
    payload = http.fetch(STEAMSPY_URL, {"request": "all", "page": page}, http.steamspy, _object)
    entries = parse_steamspy_page(payload, page)
    write_atomic(cache, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return entries, False


def _object(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise MalformedResponse("SteamSpy page is not a JSON object")
    return payload
