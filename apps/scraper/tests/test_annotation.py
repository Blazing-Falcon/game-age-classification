"""Annotation: the blind queue, saving and editing, the drift guard, re-labels, and export."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.core.annotation import (
    RelabelCandidate,
    cohen_kappa,
    mcnemar_p,
    oldest,
    relabel_picks,
    visual_age,
)
from app.core.shuffle import seeded_key
from app.main import create_app
from app.models import Annotation, Game, SettingKV
from app.services.annotation import RESULTS_OPENED_KEY
from app.services.export import create_export
from tests.test_viewer import seed as seed_database

DATASET = [10, 20, 30, 40, 70]  # the seeded games that end up in the dataset
NAMES = ["Kart Party", "Space Squad", "Night Ops", "Blade Saga", "War Edition"]


@pytest.fixture
def annotation_settings(make_settings):
    return make_settings({"annotation": {"pilot_games": 2, "relabel_fraction": 0.4}})


@pytest.fixture
def client(annotation_settings, db):
    seed_database(annotation_settings, db)
    with TestClient(create_app(annotation_settings)) as test_client:
        yield test_client


def page_data(html: str) -> dict:
    raw = re.search(
        r'<script type="application/json" id="annotate-data">(.*?)</script>', html, re.S
    )
    return json.loads(raw.group(1))


def appid_of(html: str) -> int:
    return int(re.search(r'name="appid" value="(\d+)"', html).group(1))


def open_next(client: TestClient, round_: int = 1) -> tuple[str, int]:
    response = client.get(f"/annotate?round={round_}", follow_redirects=False)
    assert response.status_code == 303, response.text
    item = int(parse_qs(urlsplit(response.headers["location"]).query)["item"][0])
    return client.get(response.headers["location"]).text, item


def submit(client: TestClient, html: str, item: int, call="anak", tags=None, **extra):
    form = {
        "round": re.search(r'name="round" value="(\d)"', html).group(1),
        "appid": appid_of(html),
        "item": item,
        "call": call,
        "tags": json.dumps(tags or {}),
        "active_ms": 12000,
        **extra,
    }
    return client.post("/annotate", data=form, follow_redirects=False)


def annotate_next(client: TestClient, **kwargs) -> int:
    html, item = open_next(client)
    assert submit(client, html, item, **kwargs).status_code == 303
    return appid_of(html)


def game_row(db, appid: int, round_: int = 1) -> Annotation:
    with db.read() as session:
        return session.scalars(
            select(Annotation).where(
                Annotation.target_type == "game",
                Annotation.appid == appid,
                Annotation.round == round_,
            )
        ).one()


def test_pages_work_before_any_scrape(make_settings):
    with TestClient(create_app(make_settings())) as client:
        assert "No games in the dataset yet" in client.get("/annotate").text
        assert client.get("/annotations").status_code == 200


def test_annotate_page_is_blind_and_follows_the_seeded_order(client, annotation_settings):
    seed = annotation_settings.annotation.queue_seed
    order = sorted(DATASET, key=lambda appid: seeded_key(seed, appid))

    response = client.get("/annotate", follow_redirects=False)
    assert response.headers["location"] == "/annotate?round=1&item=1"
    html = client.get("/annotate?round=1&item=1").text

    assert appid_of(html) == order[0]
    assert len(page_data(html)["images"]) == 5
    assert "<title>Annotate · steam-age-dataset</title>" in html
    for hidden in (*NAMES, "Steam page", "/games/", "SteamSpy", "Action"):
        assert hidden not in html
    assert "Pilot, game 1 of 2" in html
    assert "Panduan anotasi" in html and "bukan menurut pengetahuan Anda" in html
    assert "Setara PEGI 3, 7 atau ESRB EC, E" in html
    assert client.get("/annotate?round=1&item=99").status_code == 404


def test_saving_stores_every_image_and_the_call_then_moves_on(client, db, annotation_settings):
    html, item = open_next(client)
    first, second = (image["id"] for image in page_data(html)["images"][:2])

    response = submit(
        client,
        html,
        item,
        call="dewasa",
        tags={first: {"blood": "realistic", "violence": "moderate"}, second: {"gore": "present"}},
        uncertain="true",
        notes="  dark menu  ",
    )

    assert response.headers["location"] == "/annotate?round=1"
    row = game_row(db, appid_of(html))
    assert (row.visual_age_direct, row.uncertain, row.recognized) == ("dewasa", True, False)
    assert (row.notes, row.duration_ms, row.edits) == ("dark menu", 12000, 0)
    with db.read() as session:
        images = {
            r.target_id: r.attributes
            for r in session.scalars(
                select(Annotation).where(Annotation.target_type == "screenshot")
            )
        }
    assert len(images) == 5
    assert set(images[int(first)]) == set(annotation_settings.annotation.aspects)
    assert images[int(first)]["blood"] == "realistic" and images[int(first)]["gore"] == "none"
    assert open_next(client)[1] == 2


def test_rejected_saves_explain_why_and_keep_the_form(client, db):
    html, item = open_next(client)
    first = page_data(html)["images"][0]["id"]

    missing = submit(client, html, item, call="")
    assert missing.status_code == 400 and "Choose an age group" in missing.text
    bad = submit(client, html, item, call="remaja", tags={first: {"blood": "purple"}})
    assert bad.status_code == 400 and "blood has no level &#39;purple&#39;" in bad.text
    assert page_data(bad.text)["call"] == "remaja"
    assert page_data(bad.text)["tags"][first]["blood"] == "none"
    unknown = submit(client, html, item, tags={first: {"smell": "strong"}})
    assert "unknown aspects: smell" in unknown.text
    foreign = submit(client, html, item, tags={"999999": {}})
    assert "are not shown for this game" in foreign.text
    with db.read() as session:
        assert session.scalars(select(Annotation)).first() is None


def test_skipped_games_come_back_after_the_rest(client):
    html, _ = open_next(client)
    skipped = appid_of(html)
    client.post("/annotate/skip", data={"round": 1, "appid": skipped})

    assert open_next(client)[1] == 2
    for _ in range(len(DATASET) - 1):
        annotate_next(client)
    html, item = open_next(client)
    assert (appid_of(html), item) == (skipped, 1)


def test_the_pilot_ends_on_the_review_page(client):
    first_html, first_item = open_next(client)
    assert submit(client, first_html, first_item).headers["location"] == "/annotate?round=1"
    html, item = open_next(client)
    assert "Pilot, game 2 of 2" in html
    assert submit(client, html, item).headers["location"] == "/annotations?pilot=done"
    assert "Pilot done." in client.get("/annotations?pilot=done").text
    assert "Pilot, game" not in open_next(client)[0]


def test_editing_counts_only_saves_that_change_something(client, db):
    html, item = open_next(client)
    appid, first = appid_of(html), page_data(html)["images"][0]["id"]
    submit(client, html, item, call="remaja", tags={first: {"weapons": "fantasy"}})

    edit = client.get(f"/annotate?round=1&item={item}").text
    data = page_data(edit)
    assert data["editing"] and data["call"] == "remaja"
    assert data["tags"][first]["weapons"] == "fantasy"
    assert "Save changes" in edit and 'formaction="/annotate/skip"' not in edit

    back = "/annotations?call=remaja"
    same = submit(
        client, edit, item, call="remaja", tags={first: {"weapons": "fantasy"}}, next=back
    )
    assert same.headers["location"] == back
    assert game_row(db, appid).edits == 0

    submit(client, edit, item, call="dewasa", tags={first: {"weapons": "fantasy"}})
    assert game_row(db, appid).edits == 1
    submit(client, edit, item, call="dewasa", tags={first: {"weapons": "realistic"}})
    row = game_row(db, appid)
    assert row.edits == 2 and row.updated_at >= row.created_at
    with db.read() as session:
        image = session.scalars(select(Annotation).where(Annotation.target_id == int(first))).one()
    assert image.edits == 1

    elsewhere = submit(client, edit, item, call="dewasa", next="https://example.com/")
    assert elsewhere.headers["location"] == "/annotate?round=1"


def test_results_stay_hidden_until_opened_and_the_first_opening_is_kept(client, db):
    annotate_next(client, call="anak")
    annotate_next(client, call="anak")

    hidden = client.get("/annotations").text
    assert "Show results" in hidden and "Call matches official" not in hidden
    assert "agree-mark" not in hidden and "Official: any" not in hidden
    assert "<th>Official</th>" not in hidden

    client.post("/annotations/results")
    with db.read() as session:
        opened = session.get(SettingKV, RESULTS_OPENED_KEY).value
    shown = client.get("/annotations").text
    assert "Call matches official" in shown and "Show results" not in shown
    assert "agree-mark" in shown and "Official: any" in shown

    client.post("/annotations/results")
    with db.read() as session:
        assert session.get(SettingKV, RESULTS_OPENED_KEY).value == opened


def _read_csv(path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_export_adds_annotation_files_with_the_rule_and_the_drift_marker(
    client, db, annotation_settings
):
    html, item = open_next(client)
    tagged, menu = (image["id"] for image in page_data(html)["images"][:2])
    submit(
        client,
        html,
        item,
        call="remaja",
        tags={tagged: {"blood": "realistic"}, menu: {"not_gameplay": "menu"}},
    )
    before = appid_of(html)
    client.post("/annotations/results")
    after = annotate_next(client, call="anak")

    info = create_export(db, annotation_settings, include_images=False)

    games = {int(row["appid"]): row for row in _read_csv(info.path / "annotations_games.csv")}
    assert games[before]["direct_call"] == "remaja" and games[before]["visual_age"] == "remaja"
    assert games[before]["after_results_seen"] == "0" and games[before]["edited_at"] == ""
    assert games[after]["visual_age"] == "anak" and games[after]["after_results_seen"] == "1"
    assert games[before]["active_seconds"] == "12.0"

    images = _read_csv(info.path / "annotations_images.csv")
    aspects = list(annotation_settings.annotation.aspects)
    assert list(images[0])[5 : 5 + len(aspects)] == aspects
    by_id = {row["image_id"]: row for row in images}
    assert by_id[tagged]["blood"] == "realistic" and by_id[tagged]["visual_age"] == "remaja"
    assert by_id[menu]["visual_age"] == ""  # a menu screen with nothing else carries no evidence
    exported = {row["image_id"] for row in _read_csv(info.path / "images.csv")}
    assert set(by_id) <= exported

    readme = (info.path / "README.md").read_text(encoding="utf-8")
    assert "## Annotation" in readme and "### Codebook" in readme
    assert "darah sungguhan" in readme and "`after_results_seen`" in readme
    assert (
        "dewasa when any of: violence = gross, gore = present, sexual = explicit, "
        "discrimination = present; or all of: blood = realistic and horror = strong" in readme
    )
    assert "gambling = theme or simulated" in readme
    manifest = json.loads((info.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["annotation"]["games_round_1"] == 2
    assert manifest["annotation"]["agreement"]["games"] == 2
    assert manifest["settings"]["annotation"]["queue_seed"] == 20260930


def _shift_back(db, days: int) -> None:
    """Pretend everything so far happened `days` ago."""
    with db.write() as session:
        for row in session.scalars(select(Annotation)):
            row.created_at -= timedelta(days=days)
            row.updated_at -= timedelta(days=days)
        opened = session.get(SettingKV, RESULTS_OPENED_KEY)
        if opened:
            opened.value = (datetime.fromisoformat(opened.value) - timedelta(days=days)).isoformat()


def test_relabel_round_is_due_after_a_week_blind_and_prefers_the_before_group(
    client, db, annotation_settings
):
    before = [annotate_next(client, call="anak") for _ in range(3)]
    client.post("/annotations/results")
    [annotate_next(client, call="anak") for _ in range(2)]

    waiting = client.get("/annotate?round=2")
    assert waiting.status_code == 200 and "The next one is due" in waiting.text

    _shift_back(db, 8)
    seed = annotation_settings.annotation.queue_seed
    expected = sorted(before, key=lambda appid: seeded_key(f"relabel:{seed}", appid))[:2]
    assert "2 games are due for re-labeling" in client.get("/annotate?round=1&item=1").text

    html, item = open_next(client, round_=2)
    assert (appid_of(html), item) == (expected[0], 1)
    data = page_data(html)
    assert data["call"] == "" and not data["editing"]
    assert all(level == "none" for tags in data["tags"].values() for level in tags.values())
    assert "Your earlier answers stay hidden" in html

    with db.read() as session:
        official = session.get(Game, expected[0]).label
    changed = "dewasa" if official != "dewasa" else "remaja"
    assert submit(client, html, item, call=changed).headers["location"] == "/annotate?round=2"
    assert game_row(db, expected[0], round_=2).visual_age_direct == changed

    review = client.get("/annotations").text
    assert "1 game re-labeled" in review
    assert '1 <span class="stat-sep">/</span> 2' in review


def test_visual_age_rule_and_statistics(annotation_settings):
    rule = annotation_settings.annotation.visual_age
    assert visual_age({"violence": "mild", "gore": "present"}, rule) == "dewasa"
    mild = {"violence": "mild", "weapons": "realistic", "horror": "mild"}
    assert visual_age(mild, rule) == "anak"
    assert visual_age({"violence": "moderate", "blood": "realistic"}, rule) == "remaja"
    assert visual_age({"gambling": "theme"}, rule) == "remaja"
    assert visual_age({"gambling": "simulated"}, rule) == "remaja"
    assert visual_age({"violence": "gross"}, rule) == "dewasa"
    assert visual_age({"sexual": "explicit"}, rule) == "dewasa"
    assert visual_age({"discrimination": "present"}, rule) == "dewasa"
    assert visual_age({"blood": "realistic"}, rule) == "remaja"
    assert visual_age({"horror": "strong"}, rule) == "remaja"
    assert visual_age({"blood": "realistic", "horror": "strong"}, rule) == "dewasa"
    assert visual_age({"blood": "unrealistic", "horror": "strong"}, rule) == "remaja"
    for remaja in ("sexual: suggestive", "tobacco: present", "drugs: present", "gambling: theme"):
        aspect, level = remaja.split(": ")
        assert visual_age({aspect: level}, rule) == "remaja"
    assert visual_age({"not_gameplay": "menu", "blood": "realistic", "horror": "strong"}, rule) == (
        "dewasa"
    )
    assert visual_age({"not_gameplay": "logo"}, rule) is None
    assert visual_age({"not_gameplay": "logo", "alcohol": "present"}, rule) == "remaja"
    assert visual_age({"human_realism": "realistic"}, rule) == "anak"
    assert oldest(["anak", None, "remaja"]) == "remaja" and oldest([None]) is None

    assert cohen_kappa([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]) == pytest.approx(0.5)
    assert cohen_kappa([("a", "a"), ("a", "a")]) is None
    assert mcnemar_p(6, 0) == pytest.approx(0.03125)
    assert mcnemar_p(3, 3) == 1.0 and mcnemar_p(0, 0) is None


def test_relabel_picks_grow_with_the_annotations_and_keep_done_games():
    candidates = [RelabelCandidate(appid, appid > 50) for appid in range(1, 101)]
    picks = relabel_picks(candidates, set(), 0.1, seed=7)
    assert len(picks) == 10 and all(appid <= 50 for appid in picks)
    more = relabel_picks([*candidates, RelabelCandidate(101, True)], set(), 0.1, seed=7)
    assert set(picks) <= set(more) and len(more) == 11
    kept = relabel_picks(candidates, {77}, 0.1, seed=7)
    assert 77 in kept and len(kept) == 10


def test_saving_a_game_outside_the_dataset_is_refused(client, db):
    html, item = open_next(client)
    with db.write() as session:
        session.execute(update(Game).where(Game.appid == appid_of(html)).values(in_dataset=False))
    response = submit(client, html, item)
    assert response.status_code == 400 and "not in the dataset" in response.text


def test_codebook_version_is_stored_and_an_edit_takes_the_current_version(
    client, db, annotation_settings
):
    html, item = open_next(client)
    appid = appid_of(html)
    first, second = (image["id"] for image in page_data(html)["images"][:2])
    submit(client, html, item, call="anak", tags={first: {"weapons": "fantasy"}})
    with db.write() as session:  # pretend the game was annotated with the round-1 codebook
        session.execute(update(Annotation).values(codebook_version=1))

    submit(client, html, item, call="anak", tags={first: {"weapons": "realistic"}})

    with db.read() as session:
        rows = {
            row.target_id: row
            for row in session.scalars(select(Annotation).where(Annotation.appid == appid))
        }
    assert (rows[appid].codebook_version, rows[appid].round, rows[appid].edits) == (2, 1, 1)
    assert (rows[int(first)].codebook_version, rows[int(second)].codebook_version) == (2, 1)

    info = create_export(db, annotation_settings, include_images=False)
    games = _read_csv(info.path / "annotations_games.csv")
    assert games[0]["codebook_version"] == "2" and games[0]["edited_at"] != ""
    images = {row["image_id"]: row for row in _read_csv(info.path / "annotations_images.csv")}
    assert (images[first]["codebook_version"], images[second]["codebook_version"]) == ("2", "1")
    manifest = json.loads((info.path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["annotation"]["codebook_version"] == 2
    assert manifest["annotation"]["games_by_codebook_version"] == {"2": 1}
    assert manifest["settings"]["labels"]["esrb"]["m"] == "dewasa"
    assert manifest["settings"]["labels"]["esrb"]["e10+"] is None
    readme = (info.path / "README.md").read_text(encoding="utf-8")
    assert "Codebook version 2 is current" in readme and "ikon darah pada antarmuka" in readme


def test_a_custom_relabel_queue_replaces_the_sample(make_settings, db, tmp_path):
    settings = make_settings({"annotation": {"pilot_games": 2, "relabel_fraction": 0.4}})
    seed_database(settings, db)
    with TestClient(create_app(settings)) as client:
        annotated = [annotate_next(client, call="anak") for _ in range(4)]
    _shift_back(db, 8)
    listed = [annotated[2], 999, annotated[0], annotated[2]]  # 999 is not in the dataset
    queue_file = tmp_path / "queue.csv"
    queue_file.write_text(
        "queue_position,appid,reason\n"
        + "".join(f"{i},{appid},test\n" for i, appid in enumerate(listed, 1)),
        encoding="utf-8",
    )
    custom = make_settings({"annotation": {"pilot_games": 2, "relabel_queue": str(queue_file)}})

    with TestClient(create_app(custom)) as client:
        html, item = open_next(client, round_=2)
        assert (appid_of(html), item) == (annotated[2], 1)
        assert page_data(html)["call"] == ""  # earlier answers stay hidden
        submit(client, html, item, call="remaja")
        html, item = open_next(client, round_=2)
        assert (appid_of(html), item) == (annotated[0], 2)
        review = client.get("/annotations").text
    assert '1 <span class="stat-sep">/</span> 2' in review
    assert "1 listed games not in the dataset or not annotated" in review

    info = create_export(db, custom, include_images=False)
    readme = (info.path / "README.md").read_text(encoding="utf-8")
    assert "the games listed in `queue.csv`" in readme
