import json

import pytest
from sqlalchemy import select

from app import cli
from app.db import utcnow
from app.models import Job


@pytest.fixture
def use_config(settings, tmp_path, monkeypatch):
    monkeypatch.setenv("APP_CONFIG", str(tmp_path / "config.yaml"))
    return settings


def jobs(db) -> list[Job]:
    with db.read() as session:
        return list(session.scalars(select(Job).order_by(Job.id)))


def test_scrape_queues_jobs_with_validated_parameters(use_config, db, capsys):
    assert (
        cli.main(["scrape", "--appids", "10, 20,20", "--cap", "3", "--existing", "refresh_all"])
        == 0
    )
    assert cli.main(["scrape", "--pages", "2-4"]) == 0
    assert cli.main(["scrape", "--preset", "test", "--scope", "all"]) == 0

    first, second, third = (job.params for job in jobs(db))
    assert (first["preset"], first["appids"], first["screenshot_cap"]) == ("appids", [10, 20], 3)
    assert first["existing_policy"] == "refresh_all"
    assert (second["preset"], second["pages"], second["screenshot_cap"]) == ("custom", [2, 4], 5)
    assert (third["preset"], third["download_scope"]) == ("test", "all")
    assert "job 1 queued" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["scrape", "--top-n", "0"],
        ["scrape", "--preset", "test", "--cap", "16"],
        ["scrape", "--appids", "12, abc"],
        ["scrape", "--pages", "4-2"],
    ],
)
def test_invalid_scrape_arguments_are_rejected(use_config, db, capsys, argv):
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert jobs(db) == []


def test_stats_and_finalize_run_on_an_empty_database(use_config, capsys):
    assert cli.main(["stats"]) == 0
    assert "scraped app IDs" in capsys.readouterr().out
    assert cli.main(["finalize"]) == 0
    assert json.loads(capsys.readouterr().out)["games_total"] == 0


def test_follow_job_returns_when_the_job_is_finished(use_config, db, capsys):
    with db.write() as session:
        session.add(
            Job(
                kind="scrape",
                params={},
                status="done",
                created_at=utcnow(),
                progress={"stage": "finalize", "details": {"total": 2, "done": 2}},
                result={"database": {"in_dataset": 1}},
            )
        )
    assert cli.follow_job(use_config, db, 1) == 0
    output = capsys.readouterr().out
    assert "[done/finalize] details 2/2" in output
    assert '"in_dataset": 1' in output
