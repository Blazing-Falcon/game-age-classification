"""Scrape UI: form, live estimate, job creation, job view, controls, history, and badge."""

from __future__ import annotations

import json
import re

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.db import utcnow
from app.main import create_app
from app.models import Game, Job
from app.scraper.jobs import create_job, validate_params
from app.scraper.steamspy import page_cache_path
from app.worker import Worker
from tests.fake_steam import FakeClock, FakeSteam


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def jobs(db) -> list[Job]:
    with db.read() as session:
        return list(session.scalars(select(Job).order_by(Job.id)))


def set_job(db, job_id: int, **values) -> None:
    with db.write() as session:
        job = session.get(Job, job_id)
        for key, value in values.items():
            setattr(job, key, value)


def test_new_scrape_form_shows_presets_and_an_upper_bound_estimate(client):
    html = client.get("/scrape/new").text
    for text in ("Top 1,000", "Top 10,000", "Custom", "App ID list", "Start scrape"):
        assert text in html
    assert 'hx-post="/scrape/estimate"' in html
    assert "up to" in html  # SteamSpy page 0 is not cached yet
    assert "20 max" in html


def test_estimate_is_exact_for_app_ids_and_skips_fetched_games(client, db, settings):
    with db.write() as session:
        session.add(Game(appid=10, fetch_status="ok", first_seen_at=utcnow()))
    form = {"source": "appids", "appids": "10\n20, 30", "existing_policy": "skip"}

    html = client.post("/scrape/estimate", data=form).text
    counts = re.findall(r'<dd class="num">([\d,]+)', html)

    assert counts[:2] == ["3", "2"]  # candidates, detail requests
    assert "up to" not in html
    assert "configured" in html

    refresh = client.post("/scrape/estimate", data=form | {"existing_policy": "refresh_details"})
    assert re.findall(r'<dd class="num">([\d,]+)', refresh.text)[:2] == ["3", "3"]


def test_estimate_uses_cached_steamspy_pages(client, settings):
    path = page_cache_path(settings.paths.raw_dir, 0, utcnow().date())
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({str(i): {"appid": i} for i in range(1, 51)}))

    html = client.post("/scrape/estimate", data={"source": "steamspy", "preset": "test"}).text

    assert re.findall(r'<dd class="num">([\d,]+)', html)[:2] == ["20", "20"]
    assert "up to" not in html
    assert "\n    40s\n" in html  # 20 requests × 2.0 s configured


def test_estimate_reports_invalid_input(client):
    html = client.post(
        "/scrape/estimate", data={"source": "steamspy", "preset": "custom", "top_n": "0"}
    ).text
    assert "estimate-error" in html
    assert "top_n" in html


def test_start_scrape_creates_a_job_and_redirects(client, db):
    response = client.post(
        "/jobs",
        data={
            "source": "steamspy",
            "preset": "custom",
            "custom_kind": "pages",
            "pages": "2-3",
            "top_n": "",
            "screenshot_cap": "7",
            "download_scope": "all",
            "existing_policy": "refresh_details",
        },
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/jobs/1"
    (job,) = jobs(db)
    assert job.status == "queued"
    assert job.params["pages"] == [2, 3]
    assert (job.params["screenshot_cap"], job.params["download_scope"]) == (7, "all")


def test_invalid_scrape_is_shown_on_the_form_and_not_queued(client, db):
    response = client.post(
        "/jobs", data={"source": "steamspy", "preset": "test", "screenshot_cap": "99"}
    )
    assert response.status_code == 400
    assert "screenshot_cap must be at most 15" in response.text
    assert jobs(db) == []


def test_live_job_view_polls_and_controls_follow_the_status(client, db, settings):
    job_id = create_job(db, validate_params({"source": "steamspy", "preset": "test"}, settings))

    page = client.get(f"/jobs/{job_id}").text
    assert "Waiting for the worker" in page
    assert f'hx-get="/jobs/{job_id}/progress"' in page
    assert "Test preset · 5 screenshots per game" in page

    set_job(db, job_id, status="running", stage="details", started_at=utcnow())
    partial = client.post(f"/jobs/{job_id}/pause", headers={"HX-Request": "true"}).text
    assert "Pausing after the current game" in partial
    assert jobs(db)[0].requested_action == "pause"

    partial = client.post(f"/jobs/{job_id}/resume", headers={"HX-Request": "true"}).text
    assert jobs(db)[0].requested_action is None
    assert ">Pause</button>" in partial

    partial = client.post(f"/jobs/{job_id}/cancel", headers={"HX-Request": "true"}).text
    assert jobs(db)[0].status == "cancelling"
    assert "Cancelling" in partial

    set_job(db, job_id, status="cancelled", finished_at=utcnow())
    finished = client.get(f"/jobs/{job_id}/progress").text
    assert "hx-trigger" not in finished  # polling stops once the job is finished

    error = client.post(f"/jobs/{job_id}/pause", headers={"HX-Request": "true"}).text
    assert "cannot pause a job that is cancelled" in error


def test_jobs_history_and_badge(client, db, settings):
    assert client.get("/jobs/badge").text.strip() == ""
    assert "No jobs yet" in client.get("/jobs").text

    job_id = create_job(db, validate_params({"source": "steamspy", "preset": "top_1000"}, settings))
    set_job(
        db,
        job_id,
        status="running",
        stage="details",
        started_at=utcnow(),
        progress={"details": {"total": 200, "done": 50, "skipped": 0, "failed": 0}},
    )

    badge = client.get("/jobs/badge").text
    assert f'href="/jobs/{job_id}"' in badge and "25%" in badge
    history = client.get("/jobs").text
    assert "Top 1,000 · 5 screenshots per game" in history
    assert "pill-running" in history


def test_finished_job_view_shows_latest_games_and_result(client, db, settings):
    steam = FakeSteam()
    clock = FakeClock()
    steam.clock = clock
    steam.add_game(10, name="Blurred Game", pegi="18", content_ids=[1])
    steam.add_game(20, name="Clean Game", pegi="3")
    job_id = create_job(
        db, validate_params({"source": "appids", "preset": "appids", "appids": [10, 20]}, settings)
    )
    with steam.router(), httpx.Client() as http_client:
        worker = Worker(settings, db, client=http_client, sleep=clock.sleep, clock=clock)
        while worker.run_next_job():
            pass

    page = client.get(f"/jobs/{job_id}").text
    assert "pill-done" in page
    assert page.index("Clean Game") < page.index("Blurred Game")  # newest first
    assert 'src="/media/20/20_0.jpg"' in page
    assert 'class="thumb is-blurred"' in page
    assert f'href="/games?job={job_id}"' in page
    assert "hx-trigger" not in page.split('id="job-live"')[1].split(">")[0]
    assert client.get("/media/20/20_0.jpg").status_code == 200
    events = client.get(f"/jobs/{job_id}/events").text
    assert "done: 2 games in the dataset" in events
