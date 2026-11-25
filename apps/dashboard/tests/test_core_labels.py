"""Label mapping for stored ratings."""

import json
from collections import Counter

import pytest

from app.core.labels import map_label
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


# The SPEC mapping the PoC used; config.yaml has since moved ESRB E10+ and M.
SPEC_ESRB = {"ec": "anak", "e": "anak", "e10": "remaja", "e10+": "remaja", "t": "remaja",
             "m": "dewasa", "ao": "dewasa"}  # fmt: skip


@requires_reference
def test_poc_reproduction_matches_every_count(make_settings):
    settings = make_settings({"labels": {"esrb": SPEC_ESRB}})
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


def board(name: str, rating: str) -> RatingBoard:
    return RatingBoard(board=name, rating=rating, descriptors=[], generated=False)


@pytest.mark.parametrize(
    ("pegi", "esrb", "status", "label", "source", "conflict"),
    [
        (None, "M", "labeled", "dewasa", "ESRB", False),
        (None, "E10+", "unmapped_rating", None, None, False),
        (None, "e10", "unmapped_rating", None, None, False),
        ("4", "E10+", "unmapped_rating", None, None, False),  # PEGI off the scale
        ("7", "E10+", "labeled", "anak", "PEGI", False),
        ("12", "E10+", "labeled", "remaja", "PEGI", False),
        ("16", "M", "labeled", "remaja", "PEGI", True),
        ("4", None, "invalid_rating", None, None, False),
    ],
)
def test_esrb_mapping_option_e(settings, pegi, esrb, status, label, source, conflict):
    result = map_label(
        board("pegi", pegi) if pegi else None,
        board("esrb", esrb) if esrb else None,
        settings.labels,
    )
    assert (result.label_status, result.label, result.label_source, result.label_conflict) == (
        status,
        label,
        source,
        conflict,
    )
