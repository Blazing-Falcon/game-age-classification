"""Request helpers shared by the route modules."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from threading import Lock
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse

from app.config import Settings
from app.db import Database


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def db_of(request: Request) -> Database:
    return request.app.state.db


_MISSING = object()
_caches_lock = Lock()


def cached[T](
    request: Request, namespace: str, key: Hashable, compute: Callable[[], T], size: int
) -> T:
    """Memoize `compute` per app. The database is immutable, so a value never goes stale;
    concurrent first requests for a key wait for one computation instead of repeating it."""
    with _caches_lock:
        caches = getattr(request.app.state, "caches", None)
        if caches is None:
            caches = request.app.state.caches = {}
        cache: OrderedDict[Hashable, list[Any]] = caches.setdefault(namespace, OrderedDict())
        entry = cache.get(key)
        if entry is None:
            entry = cache[key] = [Lock(), _MISSING]
            if len(cache) > size:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
    with entry[0]:
        if entry[1] is _MISSING:
            entry[1] = compute()
        return entry[1]


def render(request: Request, template: str, status_code: int = 200, **context: Any) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request,
        template,
        {"manifest": request.app.state.manifest, **context},
        status_code=status_code,
        headers={"Vary": "Cookie"},
    )
