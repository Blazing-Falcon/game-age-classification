"""Gallery: seeded order, image pool, filters, and the in-page viewer."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from app.core.shuffle import seeded_key
from app.main import create_app
from tests.conftest import seed_database


@pytest.fixture
def small_pages(make_settings):
    return make_settings({"ui": {"page_size": 4, "default_language": "en"}})


@pytest.fixture
def client(small_pages):
    seed_database(small_pages)
    with TestClient(create_app(small_pages)) as test_client:
        yield test_client


def tile_ids(html: str) -> list[int]:
    return [int(i) for i in re.findall(r"show\((\d+)\)", html)]


def full_order(client, query: str) -> list[int]:
    ids, page = [], 1
    while True:
        html = client.get(f"/gallery/grid?{query}&page={page}").text
        ids += tile_ids(html)
        if 'hx-trigger="revealed"' not in html:
            return ids
        page += 1


def test_gallery_opens_with_the_configured_seed_and_only_shuffle_randomizes(client, small_pages):
    for _ in range(3):
        response = client.get("/gallery?label=anak&image=3", follow_redirects=False)
        assert response.status_code == 303
        params = parse_qs(urlsplit(response.headers["location"]).query)
        assert params["seed"] == [str(small_pages.ui.gallery_seed)] == ["925688"]
        assert params["label"] == ["anak"]
        assert "image" not in params

    seeds = set()
    for _ in range(5):
        shuffled = client.get(
            "/gallery?seed=5&shuffle=1&genre=Free+To+Play", follow_redirects=False
        )
        params = parse_qs(urlsplit(shuffled.headers["location"]).query)
        assert params["genre"] == ["Free To Play"]
        assert "shuffle" not in params
        seeds.add(params["seed"][0])
    assert len(seeds) > 1


def test_same_seed_same_order_and_pages_cover_the_pool_once(client):
    first = full_order(client, "seed=7")
    again = full_order(client, "seed=7")
    other = full_order(client, "seed=8")

    assert first == again
    assert first != other
    assert sorted(first) == sorted(other)
    assert len(first) == len(set(first)) == 25  # 5 dataset games × 5 valid screenshots
    page = client.get("/gallery?seed=7").text
    assert "25 screenshots from 5 games in random order" in page
    assert tile_ids(page) == first[:4]


def test_pool_widens_to_excluded_games_and_filters_apply(client):
    assert len(full_order(client, "seed=3&all=1")) == 30  # plus the duplicate edition's 5
    anak = full_order(client, "seed=3&label=anak")
    assert len(anak) == 5
    html = client.get(f"/gallery/view/{anak[0]}?seed=3&label=anak").text
    assert "Kart Party" in html
    assert full_order(client, "seed=3&content_flag=1") == full_order(
        client, "seed=3&label=dewasa&content_flag=1"
    )


def test_viewer_shows_the_game_its_label_and_neighbours(client):
    order = full_order(client, "seed=11")
    middle = order[5]

    html = client.get(f"/gallery/view/{middle}?seed=11").text

    assert f'data-prev="{order[4]}"' in html and f'data-next="{order[6]}"' in html
    assert "6 of 25" in html
    assert "comes from the age rating for the whole game" in html
    assert "From the game" in html and "Steam store page" in html
    first = client.get(f"/gallery/view/{order[0]}?seed=11").text
    assert "data-prev" not in first
    assert client.get("/gallery/view/999999?seed=11").status_code == 404


def test_flagged_images_stay_blurred_until_revealed(client):
    flagged = full_order(client, "seed=2&content_flag=1")  # Night Ops, flags 1, 2, 5
    assert len(flagged) == 5

    grid = client.get("/gallery/grid?seed=2&content_flag=1").text
    assert grid.count('class="g-tile is-flagged"') == 4  # first page of 4
    viewer = client.get(f"/gallery/view/{flagged[0]}?seed=2").text
    assert 'class="viewer-figure is-flagged"' in viewer
    assert "Show image" in viewer

    clean = full_order(client, "seed=2&label=anak")[0]
    assert "Show image" not in client.get(f"/gallery/view/{clean}?seed=2").text


def test_new_images_do_not_reorder_existing_ones():
    existing = list(range(1, 200))
    before = sorted(existing, key=lambda i: seeded_key(42, i))
    after = sorted([*existing, 500, 777, 1234], key=lambda i: seeded_key(42, i))
    assert [i for i in after if i in set(existing)] == before
    assert before != sorted(existing, key=lambda i: seeded_key(43, i))
