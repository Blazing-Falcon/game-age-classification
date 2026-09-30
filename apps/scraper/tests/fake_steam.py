"""A fake Steam for job tests: respx routes for SteamSpy, appdetails, and screenshot files.

No test touches the network. Screenshot bytes are generated noise JPEGs, one per URL unless a
test shares the same bytes between URLs to plant duplicates.
"""

from __future__ import annotations

import io
import json
import threading
import zlib
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import respx
from PIL import Image

STEAMSPY_URL = "https://steamspy.com/api.php"
APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"


def noise_jpeg(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (338, 600, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=70)
    return buffer.getvalue()


def app_payload(
    appid: int,
    *,
    name: str | None = None,
    type: str = "game",
    pegi: str | None = None,
    esrb: str | None = None,
    content_ids: Iterable[int] = (),
    n_shots: int = 6,
    developer: str = "Studio X",
    shot_urls: list[str] | None = None,
    steam_appid: int | None = None,
) -> dict[str, Any]:
    ratings: dict[str, Any] = {}
    if pegi:
        ratings["pegi"] = {"rating": pegi, "descriptors": "Violence"}
    if esrb:
        ratings["esrb"] = {"rating": esrb, "descriptors": "Blood"}
    urls = shot_urls or [
        f"https://cdn.test/apps/{appid}/ss_{index}.600x338.jpg?t=1" for index in range(n_shots)
    ]
    return {
        str(appid): {
            "success": True,
            "data": {
                "type": type,
                "name": name or f"Game {appid}",
                "steam_appid": steam_appid or appid,
                "required_age": 0,
                "developers": [developer],
                "publishers": ["Publisher"],
                "genres": [{"id": "1", "description": "Action"}],
                "release_date": {"coming_soon": False, "date": "Jan 1, 2020"},
                "ratings": ratings,
                "content_descriptors": {"ids": list(content_ids), "notes": None},
                "screenshots": [
                    {
                        "id": index,
                        "path_thumbnail": url,
                        "path_full": url.replace("600x338", "1920x1080"),
                    }
                    for index, url in enumerate(urls)
                ],
            },
        }
    }


class FakeSteam:
    def __init__(self) -> None:
        self.apps: dict[int, Any] = {}
        self.pages: dict[int, dict[str, Any]] = {}
        self.images: dict[str, bytes] = {}
        self.queued: dict[int, deque[httpx.Response | BaseException]] = defaultdict(deque)
        self.calls: Counter[int] = Counter()
        self.call_log: list[int] = []
        self.steamspy_calls: list[int] = []
        self.image_calls: Counter[str] = Counter()
        self.after_appdetails: Callable[[int, int], None] | None = None
        self.clock: Callable[[], float] | None = None
        self.call_times: dict[int, list[float]] = defaultdict(list)
        self.steamspy_times: list[float] = []
        self._lock = threading.Lock()

    # ----- setup -----

    def add_payload(self, appid: int, payload: Any) -> None:
        self.apps[appid] = payload
        entry = payload.get(str(appid), {}) if isinstance(payload, dict) else {}
        for shot in (entry.get("data") or {}).get("screenshots", []):
            url = shot["path_thumbnail"]
            self.images.setdefault(url, noise_jpeg(zlib.crc32(url.encode())))

    def add_fixture(self, path: Path) -> int:
        appid = int(path.name.split("_", 1)[0])
        self.add_payload(appid, json.loads(path.read_text(encoding="utf-8")))
        return appid

    def add_game(self, appid: int, **kwargs: Any) -> dict[str, Any]:
        payload = app_payload(appid, **kwargs)
        self.add_payload(appid, payload)
        return payload

    def set_page(self, page: int, appids: list[int]) -> None:
        self.pages[page] = {
            str(appid): {"appid": appid, "name": f"Spy {appid}", "owners": "1,000 .. 2,000"}
            for appid in appids
        }

    def queue(self, appid: int, *responses: httpx.Response | BaseException) -> None:
        """Responses returned (or raised) for this app before its normal payload."""
        self.queued[appid].extend(responses)

    # ----- respx -----

    def router(self) -> respx.MockRouter:
        router = respx.mock(assert_all_called=False)
        router.get(STEAMSPY_URL).mock(side_effect=self._steamspy)
        router.get(APPDETAILS_URL).mock(side_effect=self._appdetails)
        router.get(url__regex=r"\.jpg").mock(side_effect=self._image)
        return router

    def _steamspy(self, request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        self.steamspy_calls.append(page)
        if self.clock:
            self.steamspy_times.append(self.clock())
        return httpx.Response(200, json=self.pages.get(page, {}))

    def _appdetails(self, request: httpx.Request) -> httpx.Response:
        appid = int(request.url.params["appids"])
        with self._lock:
            self.calls[appid] += 1
            self.call_log.append(appid)
            count = len(self.call_log)
            if self.clock:
                self.call_times[appid].append(self.clock())
        if self.after_appdetails:
            self.after_appdetails(appid, count)
        if self.queued[appid]:
            response = self.queued[appid].popleft()
            if isinstance(response, BaseException):
                raise response
            return response
        if appid not in self.apps:
            return httpx.Response(200, json={str(appid): {"success": False}})
        return httpx.Response(200, json=self.apps[appid])

    def _image(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        with self._lock:
            self.image_calls[url] += 1
        if url not in self.images:
            return httpx.Response(404)
        return httpx.Response(200, content=self.images[url])


class FakeClock:
    """Monotonic clock whose sleep returns immediately and advances time."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.now += seconds
