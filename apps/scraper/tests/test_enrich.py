"""Enrichment: more screenshots for chosen age groups, seen by every page and the export."""

from __future__ import annotations

import json
import re

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.main import create_app
from app.models import Job
from app.scraper.jobs import create_job, validate_params
from app.services.export import create_export
from app.worker import Worker
from tests.fake_steam import FakeClock, FakeSteam
from tests.test_annotation import annotate_next, page_data
from tests.test_gallery import full_order

# anak and remaja keep the default 5; the dewasa games have 12 and 7 screenshots on the store.
GAMES = {10: ("3", 12), 20: ("12", 12), 30: ("18", 12), 40: ("18", 7)}


@pytest.fixture
def enrich_settings(make_settings):
    return make_settings({"annotation": {"pilot_games": 50}})


@pytest.fixture
def steam():
    steam = FakeSteam()
    steam.clock = FakeClock()
    for appid, (pegi, n_shots) in GAMES.items():
        steam.add_game(appid, pegi=pegi, n_shots=n_shots, developer=f"Studio {appid}")
    return steam


def run_jobs(settings, db, steam) -> None:
    with steam.router(), httpx.Client() as client:
        worker = Worker(settings, db, client=client, sleep=steam.clock.sleep, clock=steam.clock)
        while worker.run_next_job():
            pass


@pytest.fixture
def client(enrich_settings, db, steam):
    params = {"source": "appids", "preset": "appids", "appids": list(GAMES)}
    create_job(db, validate_params(params, enrich_settings))
    run_jobs(enrich_settings, db, steam)
    with TestClient(create_app(enrich_settings)) as test_client:
        yield test_client


def jobs(db) -> list[Job]:
    with db.read() as session:
        return list(session.scalars(select(Job).order_by(Job.id)))


def table_rows(html: str) -> dict[str, list[str]]:
    """Age group → the numbers in its row of a preview table."""
    rows = {}
    for label, cells in re.findall(r'seg-(\w+)"></span>\1</td>(.*?)</tr>', html, re.S):
        rows[label] = re.findall(r'<td class="num[^"]*">([\d,.]+)', cells)
    return rows


def downloads(html: str) -> int:
    return int(re.search(r'estimate-time num">([\d,]+)', html).group(1))


def test_enrichment_tops_up_only_the_chosen_group_and_every_page_follows(
    client, db, enrich_settings, steam
):
    for _ in GAMES:
        annotate_next(client)
    page = client.get("/scrape/enrich").text
    assert 'value="dewasa" checked' in page and 'value="anak" >' in page
    assert 'name="screenshot_cap" min="1" max="15" value="10"' in page
    assert downloads(page) == 7  # game 30 gets 5 more, game 40 its last 2
    rows = table_rows(page)
    assert rows["dewasa"] == ["2", "10", "5.0", "7", "17", "8.5"]
    assert rows["anak"][:3] == ["1", "5", "5.0"]

    both = client.post("/scrape/enrich/preview", data={"labels": ["dewasa", "remaja"]}).text
    assert downloads(both) == 12 and 'hx-swap-oob="true"' in both

    response = client.post(
        "/scrape/enrich",
        data={"labels": ["dewasa"], "screenshot_cap": "10"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    job = jobs(db)[-1]
    assert response.headers["location"] == f"/jobs/{job.id}"
    assert (job.params["source"], job.params["appids"]) == ("appids", [30, 40])
    assert (job.params["existing_policy"], job.params["screenshot_cap"]) == ("skip", 10)

    images_before = sum(steam.image_calls.values())
    run_jobs(enrich_settings, db, steam)
    assert all(steam.calls[appid] == 1 for appid in GAMES)  # no detail requests
    assert sum(steam.image_calls.values()) == images_before + 7

    assert len(full_order(client, "seed=3&label=dewasa")) == 17
    assert len(full_order(client, "seed=3&label=remaja")) == 5
    shown = {}
    for item in range(1, len(GAMES) + 1):
        html = client.get(f"/annotate?round=1&item={item}").text
        appid = int(re.search(r'name="appid" value="(\d+)"', html).group(1))
        shown[appid] = [image["saved"] for image in page_data(html)["images"]]
    assert shown[30] == [True] * 5 + [False] * 5  # the new ones must be viewed before saving
    assert shown[40] == [True] * 5 + [False] * 2
    assert shown[20] == [True] * 5

    at_ten = table_rows(client.get("/export/preview?per_game=10").text)
    assert {label: row[1] for label, row in at_ten.items()} == {
        "anak": "5",
        "remaja": "5",
        "dewasa": "17",
    }
    assert table_rows(client.get("/export/preview?per_game=5").text)["dewasa"][-1] == "7"
    assert "must be 1 to 15" in client.get("/export/preview?per_game=99").text

    info = create_export(db, enrich_settings, per_game=10, include_images=False)
    manifest = json.loads((info.path / "manifest.json").read_text())
    assert manifest["counts"]["images_by_label"] == {"anak": 5, "remaja": 5, "dewasa": 17}
    assert "| Images labelled dewasa | 17 |" in (info.path / "README.md").read_text()

    nothing = client.post("/scrape/enrich", data={"labels": ["dewasa"], "screenshot_cap": "10"})
    assert nothing.status_code == 400 and "nothing to download" in nothing.text


@pytest.mark.parametrize(
    ("form", "message"),
    [
        ({"screenshot_cap": "10"}, "choose at least one age group"),
        ({"labels": ["dewasa"], "screenshot_cap": "99"}, "must be 1 to 15"),
        ({"labels": ["dewasa"], "screenshot_cap": "ten"}, "must be a whole number"),
        ({"labels": ["anak"], "screenshot_cap": "5"}, "nothing to download"),
    ],
)
def test_invalid_enrichment_is_explained_and_not_queued(client, db, form, message):
    queued = len(jobs(db))
    response = client.post("/scrape/enrich", data=form)
    assert response.status_code == 400
    assert message in response.text
    assert len(jobs(db)) == queued


def test_scrape_page_links_to_enrichment(client):
    assert 'href="/scrape/enrich"' in client.get("/scrape/new").text
