"""Scrape jobs end to end: the real worker, job runner, and database against a fake Steam."""

from __future__ import annotations

import gzip
import json

import httpx
import pytest
from sqlalchemy import func, select

from app.models import Game, Job, JobEvent, JobItem, Screenshot, SettingKV
from app.scraper.finalize import finalize_database
from app.scraper.jobs import (
    SECONDS_PER_DETAIL_KEY,
    InvalidAction,
    create_job,
    recover_after_restart,
    request_action,
    validate_params,
)
from app.services import stats
from app.worker import Worker
from tests.conftest import APPDETAILS_DIR, requires_reference
from tests.fake_steam import FakeClock, FakeSteam


class SimulatedCrash(BaseException):
    """Escapes every `except Exception`, like a killed process."""


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def steam(clock):
    fake = FakeSteam()
    fake.clock = clock
    with fake.router():
        yield fake


def gaps(times: list[float]) -> list[float]:
    return [round(later - earlier, 6) for earlier, later in zip(times, times[1:], strict=False)]


@pytest.fixture
def make_worker(settings, db, clock):
    clients = []

    def _make() -> Worker:
        client = httpx.Client()
        clients.append(client)
        return Worker(settings, db, client=client, sleep=clock.sleep, clock=clock)

    yield _make
    for client in clients:
        client.close()


@pytest.fixture
def worker(make_worker):
    return make_worker()


def queue_job(db, settings, **params) -> int:
    return create_job(db, validate_params(params, settings))


def run_all(worker: Worker) -> None:
    while worker.run_next_job():
        pass


def job_row(db, job_id) -> Job:
    with db.read() as session:
        return session.get(Job, job_id)


def games_by_id(db) -> dict[int, Game]:
    with db.read() as session:
        return {game.appid: game for game in session.scalars(select(Game))}


def shots_of(db, appid) -> list[Screenshot]:
    with db.read() as session:
        return list(
            session.scalars(
                select(Screenshot).where(Screenshot.appid == appid).order_by(Screenshot.order_idx)
            )
        )


def item_statuses(db, job_id) -> dict[int, str]:
    with db.read() as session:
        return dict(
            session.execute(
                select(JobItem.appid, JobItem.details_status).where(JobItem.job_id == job_id)
            ).all()
        )


def events_of(db, job_id) -> list[str]:
    with db.read() as session:
        return list(
            session.scalars(
                select(JobEvent.message).where(JobEvent.job_id == job_id).order_by(JobEvent.id)
            )
        )


FIXTURES = [
    "730_no_rating",
    "1599340_steam_cd_1_rated",
    "1245620_conflict_pegi_esrb",
    "291550_esrb_e10",
    "252490_pegi_invalid",
    "252950_agree_anak",
    "240_esrb_only",
    "214950_esrb_rating_pending",
    "644560_explicit_cd_3_and_4",
    "275850_huge_gallery",
    "2138330_dlc_non_game",
    "1091500_igrs_banned_generated",
    "436150_failed_fetch",
    "1_nonexistent_appid",
]


@requires_reference
def test_steamspy_job_on_fixtures_labels_downloads_and_finalizes(settings, db, worker, steam):
    appids = [steam.add_fixture(APPDETAILS_DIR / f"{name}.json") for name in FIXTURES]
    steam.set_page(0, appids)

    job_id = queue_job(db, settings, source="steamspy", preset="top_1000")
    run_all(worker)

    job = job_row(db, job_id)
    assert job.status == "done", job.error
    assert set(item_statuses(db, job_id).values()) == {"done"}
    assert steam.steamspy_calls == [0]
    assert all(count == 1 for count in steam.calls.values())

    games = games_by_id(db)
    assert games[730].steamspy_rank == 1 and games[1].steamspy_rank == 14
    assert games[436150].fetch_status == "unavailable"
    assert games[1].exclusion_reason == "unavailable"
    in_dataset = {appid for appid, game in games.items() if game.in_dataset}
    assert in_dataset == {1599340, 1245620, 291550, 252950, 240, 214950, 275850, 1091500}
    assert games[730].exclusion_reason == "no_rating"
    assert games[252490].exclusion_reason == "invalid_rating"
    assert games[644560].exclusion_reason == "no_rating"
    assert games[644560].is_explicit and games[644560].is_blurred
    assert games[2138330].exclusion_reason == "not_game"
    assert games[1599340].is_blurred and not games[1599340].is_explicit
    assert games[1245620].label_conflict and games[1245620].label == "remaja"
    assert games[291550].label == "anak" and not games[291550].label_conflict  # PEGI 7, ESRB E10+
    assert games[214950].esrb_pending
    assert games[1091500].igrs_steam_rating == "BANNED"
    assert games[1245620].dev_group == "fromsoftware"
    assert games[1245620].cv_group == "fromsoftware"

    # Cap 5 in store order; nothing downloaded for unrated, explicit, or non-game apps.
    no_mans_sky = shots_of(db, 275850)
    assert len(no_mans_sky) == 189
    assert [s.order_idx for s in no_mans_sky if s.download_status == "downloaded"] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert {s.download_status for s in no_mans_sky[5:]} == {"not_requested"}
    for appid in (730, 252490, 644560, 2138330):
        assert {s.download_status for s in shots_of(db, appid)} == {"not_requested"}
    assert not any("/644560/" in url for url in steam.image_calls)
    first = shots_of(db, 240)[0]
    assert first.qa_status == "ok" and len(first.phash) == 16
    assert (settings.paths.images_dir / "240" / "240_0.jpg").exists()
    assert first.local_path == "240/240_0.jpg"

    raw = json.loads(
        gzip.decompress((settings.paths.raw_dir / "appdetails" / "240.json.gz").read_bytes())
    )
    assert raw["240"]["data"]["name"] == "Counter-Strike: Source"

    progress = job.progress
    assert progress["funnel"] == {
        "fetched": 14,
        "unavailable": 2,
        "games": 11,
        "labeled": 8,
        "explicit": 1,
        "eligible_for_download": 8,
    }
    assert progress["labels"] == {
        "anak": 2,
        "remaja": 3,
        "dewasa": 3,
        "source_pegi": 6,
        "source_esrb": 2,
        "conflicts": 1,
    }
    assert progress["screenshots"] == {
        "total": 40,
        "done": 40,
        "failed": 0,
        "blank": 0,
        "duplicate_in_game": 0,
    }
    assert job.result["database"]["in_dataset"] == 8
    assert job.result["seconds_per_detail"] >= settings.rate_limits.appdetails_interval_s
    with db.read() as session:
        assert (
            session.get(SettingKV, SECONDS_PER_DETAIL_KEY).value == job.result["seconds_per_detail"]
        )


def test_requests_are_spaced_by_the_configured_interval(settings, db, worker, steam, clock):
    started = clock()
    starts: list[float] = []
    steam.after_appdetails = lambda _appid, _count: starts.append(clock())
    for appid in (10, 20, 30, 40):
        steam.add_game(appid, pegi="12")
    queue_job(db, settings, source="appids", preset="appids", appids=[10, 20, 30, 40])
    run_all(worker)

    interval = settings.rate_limits.appdetails_interval_s
    gaps = [later - earlier for earlier, later in zip([started, *starts], starts, strict=False)]
    assert len(starts) == 4
    assert min(gaps) >= interval - 1e-9  # the first request after a start waits too


def test_http_429_grows_the_interval_without_failing(settings, db, worker, steam, clock):
    steam.add_game(10, pegi="12")
    steam.add_game(20, pegi="18")
    steam.queue(20, httpx.Response(429), httpx.Response(429))

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[10, 20])
    run_all(worker)

    job = job_row(db, job_id)
    assert job.status == "done"
    assert item_statuses(db, job_id) == {10: "done", 20: "done"}
    assert job.progress["http"]["refused"] == 2
    assert job.progress["http"]["current_interval_s"] == pytest.approx(1.6 * 1.25 * 1.25, 0.01)
    assert all(gap >= settings.rate_limits.backoff_on_429_s for gap in gaps(steam.call_times[20]))
    assert sum("HTTP 429" in message for message in events_of(db, job_id)) == 2


def test_interval_relaxes_after_a_quiet_period(settings, clock):
    from app.scraper.http import RateLimiter

    limiter = RateLimiter(1.6, settings.rate_limits, clock)
    limiter.on_refusal()
    limiter.on_refusal()
    assert limiter.interval == pytest.approx(2.5)
    clock.sleep(settings.rate_limits.relax_after_s)
    limiter.delay()
    assert limiter.interval == pytest.approx(2.0)
    clock.sleep(settings.rate_limits.relax_after_s)
    limiter.delay()
    assert limiter.interval == pytest.approx(1.6)


def test_server_errors_retry_with_backoff_then_mark_the_item_failed(
    settings, db, worker, steam, clock
):
    steam.add_game(10, pegi="12")
    steam.add_game(20, pegi="12")
    steam.queue(20, *[httpx.Response(503)] * 6)

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[20, 10])
    run_all(worker)

    job = job_row(db, job_id)
    assert job.status == "done"
    assert item_statuses(db, job_id) == {20: "failed", 10: "done"}
    assert steam.calls[20] == 6  # first attempt plus appdetails_max_retries
    assert gaps(steam.call_times[20]) == [2, 4, 8, 16, 32]
    game = games_by_id(db)[20]
    assert game.fetch_status == "failed"
    assert game.exclusion_reason == "fetch_failed"
    assert "HTTP 503" in game.fetch_error
    assert job.progress["http"]["retries"] == 5


def test_null_body_is_retried_not_unavailable(settings, db, worker, steam):
    steam.add_game(10, pegi="12")
    steam.queue(10, httpx.Response(200, json=None))

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[10])
    run_all(worker)

    assert item_statuses(db, job_id) == {10: "done"}
    assert games_by_id(db)[10].fetch_status == "ok"
    assert steam.calls[10] == 2


def test_success_false_marks_the_app_unavailable(settings, db, worker, steam):
    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[999])
    run_all(worker)

    assert item_statuses(db, job_id) == {999: "done"}
    game = games_by_id(db)[999]
    assert game.fetch_status == "unavailable"
    assert game.exclusion_reason == "unavailable"


def test_pause_finishes_the_current_item_and_resume_continues(settings, db, worker, steam):
    appids = [10, 20, 30, 40, 50, 60]
    for appid in appids:
        steam.add_game(appid, pegi="16")
    job_id = queue_job(db, settings, source="appids", preset="appids", appids=appids)

    def pause_on_third(_appid: int, count: int) -> None:
        if count == 3:
            request_action(db, job_id, "pause")

    steam.after_appdetails = pause_on_third
    run_all(worker)

    assert job_row(db, job_id).status == "paused"
    statuses = item_statuses(db, job_id)
    assert [statuses[a] for a in appids] == ["done"] * 3 + ["pending"] * 3
    downloaded = [
        s for a in appids[:3] for s in shots_of(db, a) if s.download_status == "downloaded"
    ]
    assert len(downloaded) == 15  # in-flight downloads finished before pausing

    steam.after_appdetails = None
    assert request_action(db, job_id, "resume") == "queued"
    run_all(worker)

    job = job_row(db, job_id)
    assert job.status == "done"
    assert set(item_statuses(db, job_id).values()) == {"done"}
    assert all(steam.calls[a] == 1 for a in appids)
    assert job.progress["screenshots"]["done"] == 30
    assert job.progress["funnel"]["fetched"] == 6


def test_cancel_stops_finalizes_and_a_skip_job_continues(settings, db, worker, steam):
    appids = [10, 20, 30, 40]
    for appid in appids:
        steam.add_game(appid, pegi="7")
    job_id = queue_job(db, settings, source="appids", preset="appids", appids=appids)

    def cancel_on_second(_appid: int, count: int) -> None:
        if count == 2:
            request_action(db, job_id, "cancel")

    steam.after_appdetails = cancel_on_second
    run_all(worker)

    job = job_row(db, job_id)
    assert job.status == "cancelled"
    assert item_statuses(db, job_id) == {10: "done", 20: "done", 30: "pending", 40: "pending"}
    games = games_by_id(db)
    assert games[10].in_dataset and games[20].in_dataset  # finalize ran on what was collected
    assert games[30].exclusion_reason == "not_fetched"

    steam.after_appdetails = None
    second = queue_job(db, settings, source="appids", preset="appids", appids=appids)
    run_all(worker)

    assert item_statuses(db, second) == {10: "skipped", 20: "skipped", 30: "done", 40: "done"}
    assert all(steam.calls[a] == 1 for a in appids)
    assert all(game.in_dataset for game in games_by_id(db).values())


def test_cancel_before_start_and_invalid_actions(settings, db, steam):
    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[10])
    assert request_action(db, job_id, "cancel") == "cancelled"
    with pytest.raises(InvalidAction):
        request_action(db, job_id, "pause")


def test_crash_mid_job_recovers_without_duplicates(settings, db, make_worker, steam):
    appids = [10, 20, 30, 40, 50]
    for appid in appids:
        steam.add_game(appid, esrb="t", n_shots=8)
    steam.queue(40, SimulatedCrash())
    job_id = queue_job(db, settings, source="appids", preset="appids", appids=appids)

    with pytest.raises(SimulatedCrash):
        make_worker().run_next_job()

    assert job_row(db, job_id).status == "running"
    assert item_statuses(db, job_id)[40] == "in_progress"

    assert recover_after_restart(db) == [job_id]
    assert "resumed after restart" in events_of(db, job_id)
    run_all(make_worker())

    job = job_row(db, job_id)
    assert job.status == "done"
    assert set(item_statuses(db, job_id).values()) == {"done"}
    assert steam.calls[40] == 2 and all(steam.calls[a] == 1 for a in (10, 20, 30, 50))
    with db.read() as session:
        assert session.scalar(select(func.count()).select_from(Game)) == 5
        assert session.scalar(select(func.count()).select_from(Screenshot)) == 40
        assert session.scalar(select(func.count()).select_from(JobItem)) == 5
        downloaded = session.scalar(
            select(func.count()).where(Screenshot.download_status == "downloaded")
        )
    assert downloaded == 25
    assert job.progress["screenshots"] == {
        "total": 25,
        "done": 25,
        "failed": 0,
        "blank": 0,
        "duplicate_in_game": 0,
    }


def test_skip_job_with_a_higher_cap_downloads_only_missing_screenshots(settings, db, worker, steam):
    steam.add_game(10, pegi="12", n_shots=9)
    queue_job(db, settings, source="appids", preset="appids", appids=[10], screenshot_cap=3)
    run_all(worker)
    first_downloads = sum(steam.image_calls.values())

    job_id = queue_job(
        db, settings, source="appids", preset="appids", appids=[10], screenshot_cap=7
    )
    run_all(worker)

    assert first_downloads == 3
    assert steam.calls[10] == 1
    assert item_statuses(db, job_id) == {10: "skipped"}
    assert sum(steam.image_calls.values()) == 7
    statuses = [s.download_status for s in shots_of(db, 10)]
    assert statuses == ["downloaded"] * 7 + ["not_requested"] * 2


def test_download_scope_all_adds_unrated_games_but_never_explicit_ones(settings, db, worker, steam):
    steam.add_game(10)  # unrated
    steam.add_game(20, content_ids=[1, 3, 5])  # unrated and explicit
    steam.add_game(30, pegi="18", content_ids=[4])  # rated and explicit

    queue_job(
        db,
        settings,
        source="appids",
        preset="appids",
        appids=[10, 20, 30],
        download_scope="all",
    )
    run_all(worker)

    games = games_by_id(db)
    assert {s.download_status for s in shots_of(db, 10)[:5]} == {"downloaded"}
    assert {s.download_status for s in shots_of(db, 20)} == {"not_requested"}
    assert {s.download_status for s in shots_of(db, 30)} == {"not_requested"}
    assert games[10].exclusion_reason == "no_rating"
    assert not games[10].eligible_for_download
    assert games[30].exclusion_reason == "explicit_content"
    assert not any("/20/" in url or "/30/" in url for url in steam.image_calls)


def test_esrb_mapping_is_applied_at_scrape_and_recomputed_by_finalize(
    settings, make_settings, db, worker, steam
):
    steam.add_game(10, esrb="m")
    steam.add_game(20, esrb="e10")
    steam.add_game(30, pegi="7", esrb="e10")
    steam.add_game(40, pegi="4", esrb="e10")  # PEGI off the scale: ESRB is the only rating
    queue_job(db, settings, source="appids", preset="appids", appids=[10, 20, 30, 40])
    run_all(worker)

    games = games_by_id(db)
    assert (games[10].label, games[10].label_source, games[10].in_dataset) == (
        "dewasa",
        "ESRB",
        True,
    )
    for appid in (20, 40):
        assert games[appid].label is None
        assert games[appid].label_status == "unmapped_rating"
        assert games[appid].exclusion_reason == "unmapped_rating"
    assert (games[30].label, games[30].label_conflict, games[30].in_dataset) == (
        "anak",
        False,
        True,
    )
    with db.read() as session:
        steps = {step.step: step for step in stats.funnel(session)}
    assert steps["age group"].reasons == {"unmapped_rating": 2}
    assert steps["age group"].remaining == steps["labeled"].remaining - 2

    # A changed mapping reaches stored games at the next finalize, without fetching again.
    calls = sum(steam.calls.values())
    changed = make_settings({"labels": {"esrb": {"e10": "anak", "m": "remaja"}}})
    result = finalize_database(db, changed)
    games = games_by_id(db)
    assert result["labels_changed"] == 3
    assert (games[10].label, games[20].label, games[40].label) == ("remaja", "anak", "anak")
    # Games 20 and 40 had no label at scrape time, so they have no screenshots, and finalize
    # downloads nothing.
    assert games[20].exclusion_reason == games[40].exclusion_reason == "too_few_screenshots"
    assert sum(steam.calls.values()) == calls


def test_duplicate_editions_keep_one_representative_and_merge_cv_groups(
    settings, db, worker, steam
):
    shared = [f"https://cdn.test/shared/ss_{i}.600x338.jpg" for i in range(5)]
    steam.add_game(100, pegi="18", developer="Treyarch", shot_urls=shared)
    steam.add_game(
        200,
        pegi="18",
        developer="Infinity Ward",
        shot_urls=shared[:3] + [f"https://cdn.test/200/ss_{i}.600x338.jpg" for i in range(3)],
    )
    steam.add_game(300, pegi="18", developer="Treyarch")
    steam.add_game(400, pegi="3", developer="Nintendo")

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[100, 200, 300, 400])
    run_all(worker)

    games = games_by_id(db)
    assert games[100].duplicate_of is None and games[100].in_dataset
    assert games[200].duplicate_of == 100
    assert games[200].exclusion_reason == "duplicate_edition"
    assert games[100].edition_group == games[200].edition_group == 100
    assert games[100].cv_group == games[200].cv_group == games[300].cv_group == "infinity ward"
    assert games[400].cv_group == "nintendo"
    summary = job_row(db, job_id).result["database"]
    assert summary["edition_pairs"] == 1
    assert summary["duplicate_editions_removed"] == 1


def test_within_game_duplicates_and_blank_images_count_against_the_game(
    settings, db, worker, steam
):
    from tests.fake_steam import noise_jpeg

    urls = [f"https://cdn.test/10/ss_{i}.600x338.jpg" for i in range(5)]
    steam.add_game(10, pegi="12", shot_urls=urls)
    steam.images[urls[1]] = steam.images[urls[0]]
    steam.images[urls[2]] = steam.images[urls[0]]
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (600, 338), (12, 12, 12)).save(buffer, format="JPEG")
    steam.images[urls[3]] = buffer.getvalue()
    steam.images[urls[4]] = noise_jpeg(99)

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[10])
    run_all(worker)

    assert [s.qa_status for s in shots_of(db, 10)] == [
        "ok",
        "duplicate_in_game",
        "duplicate_in_game",
        "blank",
        "ok",
    ]
    game = games_by_id(db)[10]
    assert game.n_screenshots_valid == 2
    assert game.exclusion_reason == "too_few_screenshots"
    assert job_row(db, job_id).progress["screenshots"]["duplicate_in_game"] == 2
    assert job_row(db, job_id).progress["screenshots"]["blank"] == 1


def test_refetch_with_a_changed_gallery_redownloads_changed_images(settings, db, worker, steam):
    steam.add_game(10, pegi="12", n_shots=6)
    queue_job(db, settings, source="appids", preset="appids", appids=[10])
    run_all(worker)

    urls = [f"https://cdn.test/apps/10/ss_{i}.600x338.jpg?t=2" for i in range(4)]
    urls[1] = "https://cdn.test/apps/10/ss_new.600x338.jpg?t=2"
    steam.add_game(10, pegi="12", shot_urls=urls)
    queue_job(
        db,
        settings,
        source="appids",
        preset="appids",
        appids=[10],
        existing_policy="refresh_details",
    )
    run_all(worker)

    shots = shots_of(db, 10)
    assert len(shots) == 4  # the gallery shrank from 6 to 4
    assert steam.image_calls["https://cdn.test/apps/10/ss_new.600x338.jpg?t=2"] == 1
    assert steam.image_calls["https://cdn.test/apps/10/ss_0.600x338.jpg?t=2"] == 0
    assert {s.download_status for s in shots} == {"downloaded"}


def test_steamspy_pages_are_at_least_60_seconds_apart(settings, db, worker, steam, clock):
    steam.set_page(2, [10, 20])
    steam.set_page(3, [30])
    for appid in (10, 20, 30):
        steam.add_game(appid, pegi="12")

    job_id = queue_job(db, settings, source="steamspy", preset="custom", pages=(2, 3))
    run_all(worker)

    assert steam.steamspy_calls == [2, 3]
    assert gaps(steam.steamspy_times)[0] >= settings.rate_limits.steamspy_all_interval_s
    assert item_statuses(db, job_id) == {10: "done", 20: "done", 30: "done"}
    games = games_by_id(db)
    assert (games[10].steamspy_rank, games[30].steamspy_rank) == (2001, 3001)
    assert (settings.paths.raw_dir / "steamspy").is_dir()


def test_alias_app_ids_store_data_under_the_canonical_id(settings, db, worker, steam):
    payload = steam.add_game(111, pegi="12", steam_appid=222)
    steam.apps[111] = payload
    steam.apps[222] = {"222": payload["111"]}

    job_id = queue_job(db, settings, source="appids", preset="appids", appids=[111, 222])
    run_all(worker)

    games = games_by_id(db)
    assert games[111].canonical_appid == 222
    assert games[111].exclusion_reason == "alias"
    assert job_row(db, job_id).progress["funnel"]["games"] == 1
    assert games[222].fetch_status == "ok" and games[222].in_dataset
    assert len(shots_of(db, 222)) == 6 and not shots_of(db, 111)
    assert any("served as app 222" in m for m in events_of(db, job_id))


def test_steamspy_spacing_survives_a_worker_restart(settings, db, make_worker, steam):
    steam.set_page(0, [10])
    steam.set_page(1, [20])
    for appid in (10, 20):
        steam.add_game(appid, pegi="12")

    queue_job(db, settings, source="steamspy", preset="custom", pages=(0, 0))
    run_all(make_worker())
    queue_job(db, settings, source="steamspy", preset="custom", pages=(1, 1))
    run_all(make_worker())  # a fresh process has no in-memory limiter state

    assert steam.steamspy_calls == [0, 1]
    assert gaps(steam.steamspy_times)[0] >= settings.rate_limits.steamspy_all_interval_s
