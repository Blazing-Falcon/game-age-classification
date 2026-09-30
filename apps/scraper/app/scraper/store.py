"""Steam Store `appdetails`, one app per request, raw responses kept gzipped."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from app.config import Settings
from app.core.parsing import AppDetails, parse_appdetails
from app.scraper.files import write_atomic
from app.scraper.http import SteamHttp

APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"


def raw_path(raw_dir: Path, appid: int) -> Path:
    return raw_dir / "appdetails" / f"{appid}.json.gz"


def fetch_appdetails(http: SteamHttp, settings: Settings, appid: int) -> AppDetails:
    params = {
        "appids": appid,
        "cc": settings.steam.store_country,
        "l": settings.steam.store_language,
    }
    details, payload = http.fetch(
        APPDETAILS_URL, params, http.store, lambda body: (parse_appdetails(appid, body), body)
    )
    write_atomic(
        raw_path(settings.paths.raw_dir, appid),
        gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8")),
    )
    return details


def load_raw(raw_dir: Path, appid: int) -> Any | None:
    path = raw_path(raw_dir, appid)
    if not path.exists():
        return None
    return json.loads(gzip.decompress(path.read_bytes()))
