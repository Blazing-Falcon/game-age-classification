"""PoC reproduction (SPEC section 13) and the exclusion-rule order."""

import json
from collections import Counter

import pytest

from app.core.labels import (
    GameState,
    content_flags,
    eligible_for_download,
    exclusion_reason,
    map_label,
    should_download,
)
from app.core.parsing import RatingBoard
from tests.conftest import POC_DATA_DIR, requires_reference


def poc_board(name: str, raw: dict | None) -> RatingBoard | None:
    """The PoC stored boards as {"rating", "descriptors", "generated"}, or null."""
    if raw is None:
        return None
    rating = raw.get("rating")
    return RatingBoard(
        board=name,
        rating=str(rating) if rating is not None else None,
        descriptors=list(raw.get("descriptors") or []),
        generated=raw.get("generated") == "1",
    )


@requires_reference
def test_poc_reproduction_matches_every_count(settings):
    counts = Counter()
    labels = Counter()
    sources = Counter()
    with (POC_DATA_DIR / "raw_appdetails.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            counts["records"] += 1
            if not record.get("ok"):
                counts["unavailable"] += 1
                continue
            pegi = poc_board("pegi", record.get("pegi"))
            esrb = poc_board("esrb", record.get("esrb"))
            result = map_label(pegi, esrb, settings.labels)
            counts[result.label_status] += 1
            if pegi is not None and result.pegi_label is None:
                counts["pegi_invalid_boards"] += 1
            counts["esrb_pending"] += result.esrb_pending
            if result.label:
                labels[result.label] += 1
                sources[result.label_source] += 1
                counts["both"] += bool(result.pegi_label and result.esrb_label)
                counts["conflicts"] += result.label_conflict
                is_explicit, _ = content_flags(record["steam_cd_ids"], settings.content_flags)
                counts["explicit_labeled"] += is_explicit

    assert counts["records"] == 1000
    assert counts["unavailable"] == 1
    assert counts["labeled"] == 615
    assert labels == {"anak": 77, "remaja": 289, "dewasa": 249}
    assert counts["no_rating"] == 373
    assert counts["invalid_rating"] == 11
    assert sources == {"PEGI": 531, "ESRB": 84}
    assert counts["both"] == 487
    assert counts["conflicts"] == 79
    assert counts["pegi_invalid_boards"] == 16
    assert counts["esrb_pending"] == 2
    assert counts["explicit_labeled"] == 0


def state(**overrides) -> GameState:
    values = {
        "fetch_status": "ok",
        "is_alias": False,
        "type": "game",
        "label_status": "labeled",
        "is_explicit": False,
    }
    return GameState(**(values | overrides))


@pytest.mark.parametrize(
    ("game", "n_valid", "duplicate_of", "reason"),
    [
        (state(fetch_status="unavailable", type=None), 0, None, "unavailable"),
        (state(fetch_status="failed", type=None), 0, None, "fetch_failed"),
        (state(fetch_status="pending", type=None), 0, None, "not_fetched"),
        (state(is_alias=True), 5, None, "alias"),
        (state(type="dlc", is_explicit=True), 5, None, "not_game"),
        (state(label_status="no_rating", is_explicit=True), 5, None, "no_rating"),
        (state(label_status="invalid_rating"), 5, None, "invalid_rating"),
        (state(is_explicit=True), 5, None, "explicit_content"),
        (state(), 2, 10, "too_few_screenshots"),
        (state(), 3, 10, "duplicate_edition"),
        (state(), 3, None, None),
    ],
)
def test_first_failing_rule_wins(game, n_valid, duplicate_of, reason):
    assert exclusion_reason(game, n_valid, duplicate_of, min_valid=3) == reason


def test_download_scope_all_adds_unrated_games_but_never_explicit_ones():
    unrated = state(label_status="no_rating")
    unrated_explicit = state(label_status="no_rating", is_explicit=True)
    labeled_explicit = state(is_explicit=True)

    assert eligible_for_download(state())
    assert not should_download(unrated, "rated_only")
    assert should_download(unrated, "all")
    assert should_download(state(label_status="invalid_rating"), "all")
    assert not should_download(unrated_explicit, "all")
    assert not should_download(labeled_explicit, "all")
    assert not should_download(state(type="dlc"), "all")
    assert not should_download(state(fetch_status="unavailable"), "all")
