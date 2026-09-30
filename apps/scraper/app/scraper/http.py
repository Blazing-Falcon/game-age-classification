"""httpx client with per-host rate limiting, 429 handling, and retries with backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import RateLimitsConfig, Settings
from app.core.parsing import MalformedResponse

log = logging.getLogger(__name__)

T = TypeVar("T")


class TransientError(Exception):
    """Worth retrying: 5xx, network error, malformed body."""


class PermanentError(Exception):
    """Not worth retrying: other 4xx responses."""


FetchError = (TransientError, PermanentError)


def make_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": settings.steam.user_agent},
        timeout=settings.rate_limits.http_timeout_s,
        follow_redirects=True,
    )


class RateLimiter:
    """Keeps request starts to one host at least `interval` apart. The interval grows after a
    refusal (up to the ceiling) and steps back toward the base after a quiet period."""

    def __init__(
        self,
        base_interval: float,
        limits: RateLimitsConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base = base_interval
        self.interval = base_interval
        self.growth = limits.interval_growth_on_429
        self.ceiling = max(limits.interval_ceiling_s, base_interval)
        self.relax_after = limits.relax_after_s
        self.clock = clock
        self._last_start: float | None = None
        self._last_change: float | None = None

    def delay(self) -> float:
        self._maybe_relax()
        if self._last_start is None:
            return 0.0
        return max(0.0, self._last_start + self.interval - self.clock())

    @property
    def last_start(self) -> float | None:
        return self._last_start

    def mark_start(self) -> None:
        self._last_start = self.clock()

    def restore_last_start(self, seconds_ago: float) -> None:
        """Account for a request made earlier by another process or job."""
        start = self.clock() - max(0.0, seconds_ago)
        if self._last_start is None or start > self._last_start:
            self._last_start = start

    def on_refusal(self) -> None:
        self.interval = min(self.interval * self.growth, self.ceiling)
        self._last_change = self.clock()

    def _maybe_relax(self) -> None:
        if self.interval <= self.base or self._last_change is None:
            return
        if self.clock() - self._last_change >= self.relax_after:
            self.interval = max(self.base, self.interval / self.growth)
            self._last_change = self.clock()


@dataclass
class HttpStats:
    refused: int = 0
    retries: int = 0


class SteamHttp:
    """Sequential JSON requests for one worker thread. `sleep` may raise to abort a wait
    (the job runner uses this for pause and cancel)."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        on_warning: Callable[[str], None] | None = None,
    ) -> None:
        self.limits = settings.rate_limits
        self.client = client
        self.sleep = sleep
        self.on_warning = on_warning or log.warning
        self.stats = HttpStats()
        self.store = RateLimiter(self.limits.appdetails_interval_s, self.limits, clock)
        self.steamspy = RateLimiter(self.limits.steamspy_all_interval_s, self.limits, clock)

    def fetch(
        self,
        url: str,
        params: dict[str, Any],
        limiter: RateLimiter,
        parse: Callable[[Any], T],
    ) -> T:
        """GET, decode JSON, and parse. HTTP 429 waits and slows the limiter without using a
        retry; 5xx, network errors, and malformed bodies retry with exponential backoff."""
        retrying = Retrying(
            stop=stop_after_attempt(self.limits.appdetails_max_retries + 1),
            wait=wait_exponential(multiplier=self.limits.retry_backoff_base_s),
            retry=retry_if_exception_type(TransientError),
            sleep=self.sleep,
            before_sleep=self._count_retry,
            reraise=True,
        )
        return retrying(self._attempt, url, params, limiter, parse)

    def _attempt(
        self, url: str, params: dict[str, Any], limiter: RateLimiter, parse: Callable[[Any], T]
    ) -> T:
        while True:
            wait = limiter.delay()
            if wait > 0:
                self.sleep(wait)
            limiter.mark_start()
            try:
                response = self.client.get(url, params=params)
            except httpx.HTTPError as exc:
                raise TransientError(f"{type(exc).__name__}: {exc}") from exc
            if response.status_code != 429:
                break
            self.stats.refused += 1
            limiter.on_refusal()
            self.on_warning(
                f"HTTP 429 from {response.url.host}; waiting {self.limits.backoff_on_429_s:g}s, "
                f"interval now {limiter.interval:.2f}s"
            )
            self.sleep(self.limits.backoff_on_429_s)

        if response.status_code >= 500:
            raise TransientError(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise PermanentError(f"HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise TransientError(f"invalid JSON: {exc}") from exc
        try:
            return parse(payload)
        except MalformedResponse as exc:
            raise TransientError(str(exc)) from exc

    def _count_retry(self, state: RetryCallState) -> None:
        self.stats.retries += 1
        error = state.outcome.exception() if state.outcome else None
        log.info("retry %d after %s", state.attempt_number, error)


def download_bytes(
    client: httpx.Client,
    url: str,
    limits: RateLimitsConfig,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Fetch an image from Steam's content servers with the same retry policy."""

    def attempt() -> bytes:
        try:
            response = client.get(url)
        except httpx.HTTPError as exc:
            raise TransientError(f"{type(exc).__name__}: {exc}") from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise TransientError(f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise PermanentError(f"HTTP {response.status_code}")
        return response.content

    retrying = Retrying(
        stop=stop_after_attempt(limits.appdetails_max_retries + 1),
        wait=wait_exponential(multiplier=limits.retry_backoff_base_s),
        retry=retry_if_exception_type(TransientError),
        sleep=sleep,
        reraise=True,
    )
    return retrying(attempt)
