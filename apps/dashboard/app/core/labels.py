"""Age-group labels and stored exclusion reasons."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import LabelsConfig
from app.core.parsing import RatingBoard

AGE_GROUPS = ("anak", "remaja", "dewasa")
ESRB_PENDING = "rp"

FETCH_REASONS = ("unavailable", "fetch_failed", "not_fetched", "alias")
RULE_REASONS = ("not_game", "no_rating", "invalid_rating", "unmapped_rating", "explicit_content")
IMAGE_REASONS = ("too_few_screenshots", "duplicate_edition")
EXCLUSION_REASONS = FETCH_REASONS + RULE_REASONS + IMAGE_REASONS


@dataclass(frozen=True)
class LabelResult:
    label: str | None
    label_source: str | None  # PEGI | ESRB
    label_conflict: bool
    label_status: str  # labeled | unmapped_rating | invalid_rating | no_rating
    esrb_pending: bool
    pegi_label: str | None
    esrb_label: str | None


def map_label(
    pegi_board: RatingBoard | None, esrb_board: RatingBoard | None, labels: LabelsConfig
) -> LabelResult:
    pegi_rating = _normalized_rating(pegi_board)
    esrb_rating = _normalized_rating(esrb_board)
    if esrb_rating == ESRB_PENDING:
        esrb_rating = None
    pegi_label = labels.pegi.get(pegi_rating) if pegi_rating else None
    esrb_label = labels.esrb.get(esrb_rating) if esrb_rating else None

    label = pegi_label or esrb_label
    if label:
        status = "labeled"
    elif pegi_rating in labels.pegi or esrb_rating in labels.esrb:
        status = "unmapped_rating"  # a known rating that the config maps to no age group
    elif pegi_board is not None or esrb_board is not None:
        status = "invalid_rating"
    else:
        status = "no_rating"
    return LabelResult(
        label=label,
        label_source="PEGI" if pegi_label else "ESRB" if esrb_label else None,
        label_conflict=bool(pegi_label and esrb_label and pegi_label != esrb_label),
        label_status=status,
        esrb_pending=_normalized_rating(esrb_board) == ESRB_PENDING,
        pegi_label=pegi_label,
        esrb_label=esrb_label,
    )


def _normalized_rating(board: RatingBoard | None) -> str | None:
    if board is None or board.rating is None:
        return None
    return board.rating.strip().lower() or None
