from app.cli import main


def test_stats_runs_on_an_empty_database(settings, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("APP_CONFIG", str(tmp_path / "config.yaml"))

    assert main(["stats"]) == 0
    result = capsys.readouterr().out
    assert "Funnel (all time)" in result
    assert "Screenshots: known 0" in result
    assert settings.paths.db_path.stat().st_mode & 0o777 == 0o444
