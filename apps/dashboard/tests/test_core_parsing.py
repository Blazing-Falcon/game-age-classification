"""Stored Steam rating boards and their labels."""

import json

import pytest

from app.core.labels import map_label
from app.core.parsing import parse_boards, split_descriptors
from tests.conftest import APPDETAILS_DIR, requires_reference

pytestmark = requires_reference


def load(name: str):
    appid = int(name.split("_", 1)[0])
    payload = json.loads((APPDETAILS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return parse_boards(payload[str(appid)]["data"].get("ratings", {}))


# fixture, label_status, label, source, conflict
TABLE = [
    ("730_no_rating", "no_rating", None, None, False),
    ("1599340_steam_cd_1_rated", "labeled", "dewasa", "PEGI", False),
    ("1245620_conflict_pegi_esrb", "labeled", "remaja", "PEGI", True),
    ("291550_esrb_e10", "labeled", "anak", "PEGI", False),
    ("252490_pegi_invalid", "invalid_rating", None, None, False),
    ("252950_agree_anak", "labeled", "anak", "PEGI", False),
    ("240_esrb_only", "labeled", "dewasa", "ESRB", False),
    ("214950_esrb_rating_pending", "labeled", "remaja", "PEGI", False),
    ("644560_explicit_cd_3_and_4", "no_rating", None, None, False),
    ("275850_huge_gallery", "labeled", "remaja", "ESRB", False),
    ("2138330_dlc_non_game", "labeled", "dewasa", "PEGI", False),
    ("1091500_igrs_banned_generated", "labeled", "dewasa", "PEGI", False),
]


@pytest.mark.parametrize(("name", "status", "label", "source", "conflict"), TABLE)
def test_fixture_labels(settings, name, status, label, source, conflict):
    boards = load(name)
    result = map_label(boards.get("pegi"), boards.get("esrb"), settings.labels)

    assert (result.label_status, result.label, result.label_source, result.label_conflict) == (
        status,
        label,
        source,
        conflict,
    )


def test_lost_ark_pegi_descriptors_split_on_commas():
    boards = load("1599340_steam_cd_1_rated")

    assert boards["pegi"].descriptors == [
        "Provisional",
        "Violence",
        "In-Game Purchases (Includes Random Items)",
    ]
    assert boards["esrb"].interactive_elements == [
        "Users Interact",
        "In-Game Purchases (Includes Random Items)",
    ]


def test_elden_ring_conflict(settings):
    boards = load("1245620_conflict_pegi_esrb")
    result = map_label(boards["pegi"], boards["esrb"], settings.labels)

    assert (boards["pegi"].rating, boards["esrb"].rating) == ("16", "m")
    assert (result.pegi_label, result.esrb_label) == ("remaja", "dewasa")


def test_brawlhalla_pegi_7_with_esrb_e10_keeps_pegi_without_conflict(settings):
    boards = load("291550_esrb_e10")
    result = map_label(boards["pegi"], boards["esrb"], settings.labels)
    assert (result.pegi_label, result.esrb_label) == ("anak", None)
    assert (result.label, result.label_source, result.label_conflict) == ("anak", "PEGI", False)


def test_rust_boards_without_rating_key_are_invalid():
    boards = load("252490_pegi_invalid")

    assert boards["pegi"].rating is None
    assert boards["esrb"].rating is None


def test_rocket_league_agrees_on_anak(settings):
    boards = load("252950_agree_anak")
    result = map_label(boards["pegi"], boards["esrb"], settings.labels)
    assert (boards["pegi"].rating, boards["esrb"].rating) == ("3", "e")
    assert (result.pegi_label, result.esrb_label) == ("anak", "anak")


def test_counter_strike_source_has_no_pegi_board_and_drops_blank_descriptor_lines():
    boards = load("240_esrb_only")
    assert "pegi" not in boards
    assert boards["esrb"].descriptors == ["Blood", "Intense Violence"]


def test_rome_ii_flags_esrb_rating_pending(settings):
    boards = load("214950_esrb_rating_pending")
    result = map_label(boards["pegi"], boards["esrb"], settings.labels)

    assert result.esrb_pending is True
    assert result.esrb_label is None


def test_cyberpunk_igrs_banned_is_unofficial_and_keeps_commas():
    boards = load("1091500_igrs_banned_generated")
    igrs = boards["igrs"]

    assert igrs.rating == "BANNED"
    assert igrs.generated is True
    assert boards["pegi"].generated is False
    assert igrs.descriptors == [
        "Rokok dan/atau rokok elektronik, minuman beralkohol, narkotika, psikotropika, "
        "dan/atau zat adiktif lainnya",
        "Penampilan Tokoh",
        "Kekerasan",
    ]


def test_small_parsers():
    assert split_descriptors("Violence &amp; horror scenes", "nzoflc") == [
        "Violence & horror scenes"
    ]
