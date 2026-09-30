"""Screenshot download pool: parallel downloads with image QA; the caller writes the database."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.config import Settings
from app.core.images import ImageQA, analyze_image
from app.scraper.files import write_atomic
from app.scraper.http import FetchError, download_bytes


@dataclass(frozen=True)
class DownloadTask:
    screenshot_id: int
    appid: int
    order_idx: int
    url: str


@dataclass(frozen=True)
class DownloadResult:
    task: DownloadTask
    local_path: str | None  # relative to images_dir; None when the download failed
    size: int | None = None
    qa: ImageQA | None = None
    error: str | None = None


def image_relpath(appid: int, order_idx: int) -> str:
    return f"{appid}/{appid}_{order_idx}.jpg"


class Downloader:
    """Only screenshot downloads run in parallel; worker count comes from config."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.client = client
        self.sleep = sleep
        self.images_dir: Path = settings.paths.images_dir
        self._executor = ThreadPoolExecutor(
            max_workers=settings.rate_limits.image_workers, thread_name_prefix="download"
        )
        self._futures: dict[Future[DownloadResult], DownloadTask] = {}

    def submit(self, task: DownloadTask) -> None:
        self._futures[self._executor.submit(self._download, task)] = task

    @property
    def busy(self) -> bool:
        return bool(self._futures)

    def collect(self, timeout: float = 0) -> list[DownloadResult]:
        """Results finished so far, waiting up to `timeout` seconds for the first one."""
        if not self._futures:
            return []
        done, _ = wait(self._futures, timeout=timeout, return_when=FIRST_COMPLETED)
        results = []
        for future in done:
            self._futures.pop(future)
            results.append(future.result())
        return results

    def stop(self) -> tuple[list[DownloadResult], list[DownloadTask]]:
        """Cancel queued downloads, wait for in-flight ones, and return (finished results,
        tasks that never started)."""
        not_started = [task for future, task in self._futures.items() if future.cancel()]
        self._executor.shutdown(wait=True)
        results = []
        for future in list(self._futures):
            if not future.cancelled():
                results.append(future.result())
        self._futures.clear()
        return results, not_started

    def abandon(self) -> None:
        """Crash path: drop queued work and return immediately; recovery requeues it."""
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._futures.clear()

    def _download(self, task: DownloadTask) -> DownloadResult:
        try:
            data = download_bytes(self.client, task.url, self.settings.rate_limits, self.sleep)
        except FetchError as exc:
            return DownloadResult(task=task, local_path=None, error=str(exc))
        relpath = image_relpath(task.appid, task.order_idx)
        try:
            write_atomic(self.images_dir / relpath, data)
        except OSError as exc:
            return DownloadResult(task=task, local_path=None, error=f"cannot save: {exc}")
        qa = analyze_image(data, self.settings.image_qa.blank_gray_std_below)
        return DownloadResult(task=task, local_path=relpath, size=len(data), qa=qa)
