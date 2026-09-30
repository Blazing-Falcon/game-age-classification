import logging

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.worker import Worker


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_health_returns_ok(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_layout_shows_navigation(client: TestClient):
    html = client.get("/").text
    for label in ("Dashboard", "Scrape", "Jobs", "Games", "Quality", "Export"):
        assert f">{label}</a>" in html
    assert 'aria-current="page">Dashboard' in html


def test_worker_logs_idle_when_no_job_is_queued(settings, db, caplog):
    class Stop(Exception):
        pass

    def sleep(_seconds: float) -> None:
        raise Stop

    caplog.set_level(logging.INFO, logger="app.worker")
    with pytest.raises(Stop):
        Worker(settings, db, sleep=sleep).run_forever()

    assert "idle, polling for jobs every 2s" in caplog.text
