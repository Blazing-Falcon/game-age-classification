"""Age-group labels, eligibility, and exclusion reasons (SPEC section 8). Pure: no I/O."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from app.config import ContentFlagsConfig, DownloadScope, LabelsConfig
from app.core.parsing import RatingBoard

AGE_GROUPS = ("anak", "remaja", "dewasa")
ESRB_PENDING = "rp"

# Checked in this order; the first failing rule is the game's exclusion reason.
FETCH_REASONS = ("unavailable", "fetch_failed", "not_fetched", "alias")
RULE_REASONS = ("not_game", "no_rating", "invalid_rating", "unmapped_rating", "explicit_content")
# Rated games without a label; download scope `all` still downloads them.
UNLABELED_REASONS = ("no_rating", "invalid_rating", "unmapped_rating")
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


def content_flags(content_ids: Iterable[int], flags: ContentFlagsConfig) -> tuple[bool, bool]:
    """Return (is_explicit, is_blurred) for a game's Steam content descriptor IDs."""
    ids = set(content_ids)
    return bool(ids & set(flags.explicit_ids)), bool(ids & set(flags.blur_ids))


@dataclass(frozen=True)
class GameState:
    """The stored facts that decide eligibility."""

    fetch_status: str  # pending | ok | unavailable | failed
    is_alias: bool
    type: str | None
    label_status: str | None
    is_explicit: bool


def pre_image_exclusion(state: GameState) -> str | None:
    """First failing rule among those that do not depend on downloaded images."""
    if state.fetch_status == "unavailable":
        return "unavailable"
    if state.fetch_status == "failed":
        return "fetch_failed"
    if state.fetch_status != "ok":
        return "not_fetched"
    if state.is_alias:
        return "alias"
    if state.type != "game":
        return "not_game"
    if state.label_status in ("invalid_rating", "unmapped_rating"):
        return state.label_status
    if state.label_status != "labeled":
        return "no_rating"
    if state.is_explicit:
        return "explicit_content"
    return None


def exclusion_reason(
    state: GameState, n_valid: int, duplicate_of: int | None, min_valid: int
) -> str | None:
    """None means the game is in the dataset."""
    reason = pre_image_exclusion(state)
    if reason:
        return reason
    if n_valid < min_valid:
        return "too_few_screenshots"
    if duplicate_of is not None:
        return "duplicate_edition"
    return None


def eligible_for_download(state: GameState) -> bool:
    return pre_image_exclusion(state) is None


def should_download(state: GameState, scope: DownloadScope) -> bool:
    """Scope `all` also downloads unrated games, but never explicit ones (owner decision)."""
    if eligible_for_download(state):
        return True
    return (
        scope == "all" and pre_image_exclusion(state) in UNLABELED_REASONS and not state.is_explicit
    )
