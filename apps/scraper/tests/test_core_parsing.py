"""SPEC section 13 fixture table: parsing, labels, content flags, and exclusion reasons."""

import json

import pytest

from app.core.labels import GameState, content_flags, exclusion_reason, map_label
from app.core.parsing import (
    MalformedResponse,
    parse_appdetails,
    parse_release_date,
    parse_required_age,
    parse_steamspy_page,
    split_descriptors,
)
from tests.conftest import APPDETAILS_DIR, FIXTURES_DIR, requires_reference

pytestmark = requires_reference


def load(name: str):
    appid = int(name.split("_", 1)[0])
    payload = json.loads((APPDETAILS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return parse_appdetails(appid, payload)


# fixture, type, label_status, label, source, conflict
TABLE = [
    ("730_no_rating", "game", "no_rating", None, None, False),
    ("1599340_steam_cd_1_rated", "game", "labeled", "dewasa", "PEGI", False),
    ("1245620_conflict_pegi_esrb", "game", "labeled", "remaja", "PEGI", True),
    ("291550_esrb_e10", "game", "labeled", "anak", "PEGI", False),
    ("252490_pegi_invalid", "game", "invalid_rating", None, None, False),
    ("252950_agree_anak", "game", "labeled", "anak", "PEGI", False),
    ("240_esrb_only", "game", "labeled", "dewasa", "ESRB", False),
    ("214950_esrb_rating_pending", "game", "labeled", "remaja", "PEGI", False),
    ("644560_explicit_cd_3_and_4", "game", "no_rating", None, None, False),
    ("275850_huge_gallery", "game", "labeled", "remaja", "ESRB", False),
    ("2138330_dlc_non_game", "dlc", "labeled", "dewasa", "PEGI", False),
    ("1091500_igrs_banned_generated", "game", "labeled", "dewasa", "PEGI", False),
]


@pytest.mark.parametrize(("name", "kind", "status", "label", "source", "conflict"), TABLE)
def test_fixture_labels(settings, name, kind, status, label, source, conflict):
    details = load(name)
    result = map_label(details.boards.get("pegi"), details.boards.get("esrb"), settings.labels)

    assert details.success
    assert details.type == kind
    assert (result.label_status, result.label, result.label_source, result.label_conflict) == (
        status,
        label,
        source,
        conflict,
    )


@pytest.mark.parametrize("name", ["436150_failed_fetch", "1_nonexistent_appid"])
def test_success_false_is_unavailable(name):
    details = load(name)
    state = GameState("unavailable", False, None, None, False)

    assert details.success is False
    assert exclusion_reason(state, 0, None, 3) == "unavailable"


def test_counter_strike_2_has_no_rating_but_content_ids_and_gallery():
    details = load("730_no_rating")
    assert details.content_ids == [2, 5]
    assert len(details.screenshots) == 19
    assert [shot.order_idx for shot in details.screenshots] == list(range(19))
    assert details.screenshots[0].url_thumb.endswith(".600x338.jpg?t=1789251637")
    assert details.screenshots[0].url_full.endswith(".1920x1080.jpg?t=1789251637")


def test_lost_ark_is_blurred_not_explicit_and_pegi_descriptors_split_on_commas(settings):
    details = load("1599340_steam_cd_1_rated")

    assert content_flags(details.content_ids, settings.content_flags) == (False, True)
    assert details.boards["pegi"].descriptors == [
        "Provisional",
        "Violence",
        "In-Game Purchases (Includes Random Items)",
    ]
    assert details.boards["esrb"].interactive_elements == [
        "Users Interact",
        "In-Game Purchases (Includes Random Items)",
    ]


def test_elden_ring_conflict_and_string_required_age(settings):
    details = load("1245620_conflict_pegi_esrb")
    result = map_label(details.boards["pegi"], details.boards["esrb"], settings.labels)

    assert (details.boards["pegi"].rating, details.boards["esrb"].rating) == ("16", "m")
    assert (result.pegi_label, result.esrb_label) == ("remaja", "dewasa")
    assert details.required_age == 16
    assert details.release_date_text == "Feb 24, 2022"
    assert details.release_date.isoformat() == "2022-02-24"
    assert details.genres == ["Action", "RPG"]


def test_brawlhalla_pegi_7_with_esrb_e10_keeps_pegi_without_conflict(settings):
    details = load("291550_esrb_e10")
    result = map_label(details.boards["pegi"], details.boards["esrb"], settings.labels)
    assert (result.pegi_label, result.esrb_label) == ("anak", None)
    assert (result.label, result.label_source, result.label_conflict) == ("anak", "PEGI", False)


def test_rust_boards_without_rating_key_are_invalid_and_blurred(settings):
    details = load("252490_pegi_invalid")

    assert details.boards["pegi"].rating is None
    assert details.boards["esrb"].rating is None
    assert content_flags(details.content_ids, settings.content_flags) == (False, True)


def test_rocket_league_agrees_on_anak(settings):
    details = load("252950_agree_anak")
    result = map_label(details.boards["pegi"], details.boards["esrb"], settings.labels)
    assert (details.boards["pegi"].rating, details.boards["esrb"].rating) == ("3", "e")
    assert (result.pegi_label, result.esrb_label) == ("anak", "anak")


def test_counter_strike_source_has_no_pegi_board_and_drops_blank_descriptor_lines():
    details = load("240_esrb_only")
    assert "pegi" not in details.boards
    assert details.boards["esrb"].descriptors == ["Blood", "Intense Violence"]


def test_rome_ii_flags_esrb_rating_pending(settings):
    details = load("214950_esrb_rating_pending")
    result = map_label(details.boards["pegi"], details.boards["esrb"], settings.labels)

    assert result.esrb_pending is True
    assert result.esrb_label is None
    assert details.required_age == 0


def test_mirror_is_explicit_and_blurred(settings):
    details = load("644560_explicit_cd_3_and_4")
    assert content_flags(details.content_ids, settings.content_flags) == (True, True)


def test_no_mans_sky_keeps_the_whole_gallery():
    details = load("275850_huge_gallery")
    assert len(details.screenshots) == 189
    assert details.screenshots[-1].order_idx == 188


def test_dlc_is_excluded_as_not_game(settings):
    details = load("2138330_dlc_non_game")
    result = map_label(details.boards["pegi"], details.boards["esrb"], settings.labels)
    state = GameState("ok", False, details.type, result.label_status, False)
    assert exclusion_reason(state, 5, None, 3) == "not_game"


def test_cyberpunk_igrs_banned_is_unofficial_and_keeps_commas():
    details = load("1091500_igrs_banned_generated")
    igrs = details.boards["igrs"]

    assert igrs.rating == "BANNED"
    assert igrs.generated is True
    assert details.boards["pegi"].generated is False
    assert igrs.descriptors == [
        "Rokok dan/atau rokok elektronik, minuman beralkohol, narkotika, psikotropika, "
        "dan/atau zat adiktif lainnya",
        "Penampilan Tokoh",
        "Kekerasan",
    ]


def test_steamspy_page_keeps_order_and_global_rank():
    payload = json.loads((FIXTURES_DIR / "steamspy_all_page0.json").read_text(encoding="utf-8"))
    entries = parse_steamspy_page(payload, page=0)

    assert len(entries) == 1000
    assert [entry.appid for entry in entries[:3]] == [730, 1172470, 578080]
    assert entries[0].rank == 1 and entries[-1].rank == 1000
    assert entries[0].owners == "100,000,000 .. 200,000,000"
    assert parse_steamspy_page({"10": {"appid": 10}}, page=2)[0].rank == 2001


@pytest.mark.parametrize("payload", [None, [], {"999": None}, {"1": {"success": True}}])
def test_malformed_appdetails_is_reported(payload):
    with pytest.raises(MalformedResponse):
        parse_appdetails(1, payload)


def test_small_parsers():
    assert parse_required_age("17") == 17
    assert parse_required_age(0) == 0
    assert parse_required_age("18+") == 18
    assert parse_required_age(None) is None
    assert parse_release_date("9 Dec, 2020").isoformat() == "2020-12-09"
    assert parse_release_date("Coming soon") is None
    assert split_descriptors("Violence &amp; horror scenes", "nzoflc") == [
        "Violence & horror scenes"
    ]
