"""Parse rating boards from stored Steam metadata."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

# PEGI sometimes sends "Provisional, Violence, ..." on one line. Other boards keep commas inside
# descriptors (IGRS: "Rokok dan/atau rokok elektronik, minuman beralkohol, ...").
COMMA_SPLIT_BOARDS = frozenset({"pegi", "esrb"})

_LINE_BREAK = re.compile(r"\r\n|\r|\n")


@dataclass(frozen=True)
class RatingBoard:
    board: str
    rating: str | None
    descriptors: list[str]
    generated: bool  # rating_generated == "1": Steam produced it, not the rating board
    interactive_elements: list[str] = field(default_factory=list)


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
