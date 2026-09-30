"""Viewer pages and export, on an empty database and on one seeded by a mocked scrape job."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import cli
from app.main import create_app
from app.models import Game, Job
from app.scraper.jobs import create_job, validate_params
from app.worker import Worker
from tests.fake_steam import FakeClock, FakeSteam

SHARED = [f"https://cdn.test/shared/ss_{i}.600x338.jpg" for i in range(5)]


def seed(settings, db) -> int:
    """Nine apps covering every page: labels, blur, unrated, DLC, conflict, editions."""
    steam = FakeSteam()
    clock = FakeClock()
    steam.clock = clock
    steam.add_game(10, name="Kart Party", pegi="3", esrb="e", developer="Nintendo")
    steam.add_game(20, name="Space Squad", pegi="12", esrb="t", developer="Orbit Games")
    steam.add_game(30, name="Night Ops", pegi="18", esrb="m", content_ids=[1, 2, 5])
    steam.add_game(40, name="Blade Saga", pegi="16", esrb="m", developer="Orbit Games")
    steam.add_game(50, name="Sandbox World")  # unrated
    steam.add_game(60, name="Night Ops DLC", type="dlc", pegi="18")
    steam.add_game(70, name="War Edition", pegi="18", developer="Treyarch", shot_urls=SHARED)
    steam.add_game(
        80,
        name="War Edition Deluxe",
        pegi="18",
        developer="Infinity Ward",
        shot_urls=SHARED[:3] + [f"https://cdn.test/80/ss_{i}.600x338.jpg" for i in range(3)],
    )
    steam.add_game(90, name="Explicit Thing", content_ids=[1, 3, 4])
    params = {
        "source": "appids",
        "preset": "appids",
        "appids": [10, 20, 30, 40, 50, 60, 70, 80, 90],
    }
    job_id = create_job(db, validate_params(params, settings))
    with steam.router(), httpx.Client() as client:
        worker = Worker(settings, db, client=client, sleep=clock.sleep, clock=clock)
        while worker.run_next_job():
            pass
    return job_id


@pytest.fixture
def small_pages(make_settings):
    return make_settings({"ui": {"page_size": 3}})


@pytest.fixture
def client(small_pages):
    with TestClient(create_app(small_pages)) as test_client:
        yield test_client


@pytest.fixture
def seeded(small_pages, db, client):
    return seed(small_pages, db)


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


@pytest.mark.parametrize("path", ["/", "/games", "/games/table", "/quality", "/export", "/jobs"])
def test_pages_render_on_an_empty_database(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert "Traceback" not in response.text


@pytest.mark.parametrize("path", ["/", "/games", "/quality", "/export", "/games/30", "/games/50"])
def test_pages_render_on_a_seeded_database(client, seeded, path):
    assert client.get(path).status_code == 200


def test_dashboard_shows_funnel_and_age_groups(client, seeded):
    html = client.get("/").text
    assert "5 games in the dataset out of 9 app IDs scraped" in html
    assert "no rating 2" in html and "not game 1" in html and "duplicate edition 1" in html
    assert 'class="share-seg seg-anak"' in html
    assert "anak: 1 games (20.0%)" in html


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
    assert 'Showing <span class="num">4–4</span> of <span class="num">4</span>' in response.text
    page = client.get("/games?label=dewasa&genre=Action&q=war").text
    assert 'value="dewasa" checked' in page
    assert 'value="Action" checked' in page
    assert 'value="war"' in page


def test_game_page_explains_the_label_and_shows_the_gallery(client, seeded):
    html = client.get("/games/40").text
    assert "PEGI 16 → remaja; ESRB M → dewasa; conflict, PEGI used" in html
    assert 'src="/media/40/40_0.jpg"' in html
    assert "https://store.steampowered.com/app/40" in html

    blurred = client.get("/games/30").text
    assert "gallery-wrap flagged" in blurred
    assert "Show images" in blurred
    assert "Blurred because of Steam content flags 1, 2, 5" in blurred

    unrated = client.get("/games/50").text
    assert "no PEGI or ESRB rating" in unrated
    assert "not requested" in unrated  # placeholders for screenshots that were not downloaded

    raw = client.get("/games/40/raw").text
    assert "&#34;steam_appid&#34;: 40" in raw or '"steam_appid": 40' in raw
    assert client.get("/games/999").status_code == 404


def test_refetch_and_quality_retries_create_jobs(client, seeded, db):
    response = client.post("/games/40/refetch", follow_redirects=False)
    assert response.status_code == 303
    with db.read() as session:
        job = session.scalars(select(Job).order_by(Job.id.desc())).first()
    assert job.params["appids"] == [40] and job.params["existing_policy"] == "refresh_all"

    html = client.get("/quality").text
    assert "PEGI/ESRB conflicts" in html and "Blade Saga" in html
    assert "War Edition Deluxe" in html  # edition group member
    with db.write() as session:
        session.get(Game, 20).fetch_status = "failed"
    response = client.post("/quality/retry-fetches", follow_redirects=False)
    assert response.status_code == 303
    with db.read() as session:
        job = session.scalars(select(Job).order_by(Job.id.desc())).first()
    assert job.params["appids"] == [20]


def test_export_from_the_page_writes_consistent_files(client, seeded, small_pages):
    response = client.post(
        "/export",
        data={"per_game": "4", "include_images": "true", "make_zip": "true"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    name = response.headers["location"].split("created=")[1]
    out = small_pages.paths.exports_dir / name

    games = list(csv.DictReader((out / "games.csv").open(encoding="utf-8")))
    images = list(csv.DictReader((out / "images.csv").open(encoding="utf-8")))
    games_all = list(csv.DictReader((out / "games_all.csv").open(encoding="utf-8")))
    funnel = list(csv.DictReader((out / "funnel.csv").open(encoding="utf-8")))
    manifest = json.loads((out / "manifest.json").read_text())

    assert [int(g["appid"]) for g in games] == [10, 20, 30, 40, 70]
    assert {g["label"] for g in games} == {"anak", "remaja", "dewasa"}
    assert next(g for g in games if g["appid"] == "40")["label_conflict"] == "1"
    assert next(g for g in games if g["appid"] == "30")["content_ids"] == "1|2|5"
    assert all(g["n_images"] == "4" for g in games)
    assert len(images) == 20 == sum(int(g["n_images"]) for g in games)
    assert all((out / image["file"]).is_file() for image in images)
    first = images[0]
    assert (out / first["file"]).stat().st_ino == (
        small_pages.paths.images_dir / "10" / "10_0.jpg"
    ).stat().st_ino  # hard link
    assert len(games_all) == 9
    assert [row["step"] for row in funnel][-1] == "in dataset"
    assert funnel[-1]["remaining"] == "5"
    assert manifest["counts"]["games"] == 5 and manifest["counts"]["images"] == 20
    assert manifest["counts"]["images_hard_linked"] == 20
    readme = (out / "README.md").read_text()
    assert "| Games (games.csv) | 5 |" in readme
    assert "Do not redistribute" in readme

    listing = client.get("/export").text
    assert name in listing and f'href="/export/{name}.zip"' in listing
    download = client.get(f"/export/{name}.zip")
    assert download.status_code == 200
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert f"{name}/games.csv" in archive.namelist()
        assert f"{name}/images/10/10_0.jpg" in archive.namelist()
    assert client.get("/export/../../etc/passwd.zip").status_code == 404


def test_cli_export_without_images(small_pages, db, tmp_path, monkeypatch, capsys):
    seed(small_pages, db)
    monkeypatch.setenv("APP_CONFIG", str(tmp_path / "config.yaml"))

    assert cli.main(["export", "--per-game", "3", "--no-images"]) == 0

    line = capsys.readouterr().out
    assert "5 games, 15 images" in line
    out = next(small_pages.paths.exports_dir.iterdir())
    assert not (out / "images").exists()
    assert len(list(csv.DictReader((out / "images.csv").open()))) == 15
    assert cli.main(["export", "--per-game", "99"]) == 2
