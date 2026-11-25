"""Database-backed pages and the frozen dashboard."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import seed_database


@pytest.fixture
def small_pages(make_settings):
    return make_settings({"ui": {"page_size": 3, "default_language": "en"}})


@pytest.fixture
def empty_client(small_pages):
    with TestClient(create_app(small_pages)) as client:
        yield client


@pytest.fixture
def seeded(small_pages):
    return seed_database(small_pages)


@pytest.fixture
def client(small_pages, seeded):
    with TestClient(create_app(small_pages)) as test_client:
        yield test_client


def appids_in(html: str) -> list[int]:
    return [int(a) for a in re.findall(r'<td class="num mono">(\d+)</td>', html)]


def all_appids(client, query: str) -> list[int]:
    found, page = [], 1
    while True:
        html = client.get(f"/games/table?{query}&page={page}").text
        found += appids_in(html)
        if "Next</a>" not in html:
            return found
        page += 1


@pytest.mark.parametrize("path", ["/", "/games", "/games/table", "/quality"])
def test_pages_render_on_an_empty_database(empty_client, path):
    response = empty_client.get(path)
    assert response.status_code == 200
    assert "Traceback" not in response.text


@pytest.mark.parametrize("path", ["/", "/games", "/quality", "/games/30", "/games/50"])
def test_pages_render_on_a_seeded_database(client, seeded, path):
    assert client.get(path).status_code == 200


def test_dashboard_shows_funnel_and_age_groups(client, seeded):
    html = client.get("/").text
    assert "How 9,959 scraped app IDs became 2,966 games" in html
    assert "ESRB E10+ only 88" in html and "duplicate edition 13" in html
    assert 'class="share-seg seg-anak"' in html
    assert "PEGI 3, 7 · ESRB EC, E" in html and "26.6%" in html


def test_game_filters_return_the_right_rows(client, seeded):
    assert all_appids(client, "label=anak") == [10]
    assert sorted(all_appids(client, "label=none")) == [50, 90]
    assert sorted(all_appids(client, "in_dataset=1")) == [10, 20, 30, 40, 70]
    assert all_appids(client, "exclusion_reason=not_game") == [60]
    assert all_appids(client, "exclusion_reason=duplicate_edition") == [80]
    assert sorted(all_appids(client, "conflict=1")) == [40]
    assert sorted(all_appids(client, "content_flag=3")) == [90]
    assert sorted(all_appids(client, "content_flag=1")) == [30, 90]
    assert sorted(all_appids(client, "label_source=PEGI&label=dewasa")) == [30, 60, 70, 80]
    assert all_appids(client, "q=night+ops+dlc") == [60]
    assert sorted(all_appids(client, "genre=Action&min_valid=5&label=remaja")) == [20, 40]
    assert sorted(all_appids(client, f"job={seeded}")) == [10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert all_appids(client, "fetch_status=failed") == []


def test_sorting_pagination_and_url_state(client, seeded):
    by_name = all_appids(client, "sort=name")
    assert by_name == [40, 90, 10, 30, 60, 50, 20, 70, 80]
    response = client.get("/games/table?label=dewasa&sort=name&page=2")
    assert response.headers["HX-Push-Url"] == "/games?label=dewasa&sort=name&page=2"
    assert "Showing 4–4 of 4" in response.text
    page = client.get("/games?label=dewasa&genre=Action&q=war").text
    assert 'value="dewasa" checked' in page
    assert 'value="Action" checked' in page
    assert 'value="war"' in page


def test_game_page_explains_the_label_and_shows_the_gallery(client, seeded):
    html = client.get("/games/40").text
    assert "PEGI 16 → remaja · ESRB M → dewasa · conflict, PEGI used" in html
    assert 'src="/media/40/40_0.jpg"' in html
    assert "https://store.steampowered.com/app/40" in html
    assert "100,000–200,000 owners" in html
    assert "100.000–200.000 pemilik" in client.get("/games/40?lang=id").text
    client.get("/games/40?lang=en")

    blurred = client.get("/games/30").text
    assert "gallery-wrap flagged" in blurred
    assert "Show images" in blurred
    assert "Images are blurred because of Steam content flags 1, 2, 5" in blurred

    unrated = client.get("/games/50").text
    assert "no PEGI or ESRB rating" in unrated
    assert "not downloaded" in unrated  # placeholders for screenshots that were not downloaded

    raw = client.get("/games/40/raw").text
    assert "&#34;steam_appid&#34;: 40" in raw or '"steam_appid": 40' in raw
    assert client.get("/games/999").status_code == 404
