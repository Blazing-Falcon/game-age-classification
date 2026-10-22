"""SteamSpy and Steam Store appdetails JSON turned into typed records. Pure: no I/O."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

STEAMSPY_PAGE_SIZE = 1000  # entries per SteamSpy `all` page (API property)

# PEGI sometimes sends "Provisional, Violence, ..." on one line. Other boards keep commas inside
# descriptors (IGRS: "Rokok dan/atau rokok elektronik, minuman beralkohol, ...").
COMMA_SPLIT_BOARDS = frozenset({"pegi", "esrb"})

RELEASE_DATE_FORMATS = ("%b %d, %Y", "%d %b, %Y", "%B %d, %Y", "%d %B, %Y")

_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_LEADING_INT = re.compile(r"^\s*(\d+)")


class MalformedResponse(ValueError):
    """The response does not have the expected shape; callers treat it as transient."""


@dataclass(frozen=True)
class SteamSpyEntry:
    appid: int
    name: str | None
    owners: str | None
    rank: int  # 1-based position across all pages


@dataclass(frozen=True)
class RatingBoard:
    board: str
    rating: str | None
    descriptors: list[str]
    generated: bool  # rating_generated == "1": Steam produced it, not the rating board
    interactive_elements: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScreenshotRef:
    order_idx: int
    steam_id: int | None
    url_thumb: str
    url_full: str | None


@dataclass(frozen=True)
class AppDetails:
    requested_appid: int
    success: bool
    steam_appid: int | None = None
    type: str | None = None
    name: str | None = None
    developers: list[str] = field(default_factory=list)
    publishers: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    release_date_text: str | None = None
    release_date: date | None = None
    required_age: int | None = None
    ratings_raw: dict[str, Any] = field(default_factory=dict)
    boards: dict[str, RatingBoard] = field(default_factory=dict)
    content_ids: list[int] = field(default_factory=list)
    content_notes: str | None = None
    screenshots: list[ScreenshotRef] = field(default_factory=list)

    @property
    def canonical_appid(self) -> int:
        return self.steam_appid if self.steam_appid is not None else self.requested_appid


def parse_steamspy_page(payload: Any, page: int) -> list[SteamSpyEntry]:
    """Entries in response order (descending estimated owners)."""
    if not isinstance(payload, dict):
        raise MalformedResponse("SteamSpy page is not a JSON object")
    entries = []
    for position, (key, item) in enumerate(payload.items()):
        item = item if isinstance(item, dict) else {}
        try:
            appid = int(item.get("appid", key))
        except (TypeError, ValueError):
            raise MalformedResponse(f"SteamSpy entry {key!r} has no numeric app ID") from None
        entries.append(
            SteamSpyEntry(
                appid=appid,
                name=item.get("name"),
                owners=item.get("owners"),
                rank=page * STEAMSPY_PAGE_SIZE + position + 1,
            )
        )
    return entries


def parse_appdetails(requested_appid: int, payload: Any) -> AppDetails:
    if not isinstance(payload, dict):
        raise MalformedResponse(f"appdetails for {requested_appid} is not a JSON object")
    entry = payload.get(str(requested_appid))
    if not isinstance(entry, dict) or "success" not in entry:
        raise MalformedResponse(f"appdetails response has no entry for {requested_appid}")
    if not entry["success"]:
        return AppDetails(requested_appid=requested_appid, success=False)
    data = entry.get("data")
    if not isinstance(data, dict):
        raise MalformedResponse(f"appdetails for {requested_appid} succeeded without data")

    ratings = data.get("ratings") if isinstance(data.get("ratings"), dict) else {}
    release = data.get("release_date") if isinstance(data.get("release_date"), dict) else {}
    content = (
        data.get("content_descriptors") if isinstance(data.get("content_descriptors"), dict) else {}
    )
    release_text = _clean_text(release.get("date"))
    return AppDetails(
        requested_appid=requested_appid,
        success=True,
        steam_appid=_to_int(data.get("steam_appid")),
        type=_clean_text(data.get("type")),
        name=_clean_text(data.get("name")),
        developers=_string_list(data.get("developers")),
        publishers=_string_list(data.get("publishers")),
        genres=[
            genre["description"].strip()
            for genre in data.get("genres") or []
            if isinstance(genre, dict) and isinstance(genre.get("description"), str)
        ],
        release_date_text=release_text,
        release_date=parse_release_date(release_text),
        required_age=parse_required_age(data.get("required_age")),
        ratings_raw=ratings,
        boards=parse_boards(ratings),
        content_ids=[i for i in map(_to_int, content.get("ids") or []) if i is not None],
        content_notes=_clean_text(content.get("notes")),
        screenshots=_parse_screenshots(data.get("screenshots")),
    )


def parse_boards(ratings: dict[str, Any]) -> dict[str, RatingBoard]:
    # A board that is present but empty carries no information (PoC rule).
    return {
        name: parse_board(name, raw)
        for name, raw in ratings.items()
        if isinstance(raw, dict) and raw
    }


def parse_board(name: str, raw: dict[str, Any]) -> RatingBoard:
    rating = raw.get("rating")
    rating_text = str(rating).strip() if rating is not None else ""
    return RatingBoard(
        board=name,
        rating=rating_text or None,
        descriptors=split_descriptors(raw.get("descriptors"), name),
        generated=str(raw.get("rating_generated", "")).strip() == "1",
        interactive_elements=(
            split_descriptors(raw.get("interactive_elements"), name) if name == "esrb" else []
        ),
    )


def split_descriptors(text: Any, board: str) -> list[str]:
    if not isinstance(text, str):
        return []
    items = []
    for line in _LINE_BREAK.split(text):
        parts = line.split(",") if board in COMMA_SPLIT_BOARDS else [line]
        for part in parts:
            cleaned = html.unescape(part).strip()
            if cleaned:
                items.append(cleaned)
    return items


def parse_required_age(value: Any) -> int | None:
    """Steam sends 0, "16", or "17"; normalize to an integer."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return int(value)
    match = _LEADING_INT.match(str(value))
    return int(match.group(1)) if match else None


def parse_release_date(text: str | None) -> date | None:
    if not text:
        return None
    for fmt in RELEASE_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_screenshots(raw: Any) -> list[ScreenshotRef]:
    usable = [
        shot
        for shot in raw or []
        if isinstance(shot, dict) and isinstance(shot.get("path_thumbnail"), str)
    ]
    return [
        ScreenshotRef(
            order_idx=position,
            steam_id=_to_int(shot.get("id")),
            url_thumb=shot["path_thumbnail"],
            url_full=shot.get("path_full") if isinstance(shot.get("path_full"), str) else None,
        )
        for position, shot in enumerate(usable)
    ]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _to_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
