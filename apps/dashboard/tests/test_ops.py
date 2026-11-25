"""Operations: network file system refusal, optional Basic auth, and the backup script."""

from __future__ import annotations

import base64
import sqlite3
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.config import PROJECT_ROOT, ConfigError
from app.db import ensure_local_disk, filesystem_type
from app.main import create_app
from tests.conftest import fixture_session

MOUNTS = """\
/dev/sda2 / ext4 rw,relatime 0 0
proc /proc proc rw,nosuid,nodev,noexec,relatime 0 0
truenas:/mnt/tank/steam /srv/share nfs4 rw,relatime,vers=4.2 0 0
//truenas/games /srv/smb\\040share cifs rw,relatime 0 0
/dev/sdb1 /srv/share/local ext4 rw,relatime 0 0
"""


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/home/juan/project/data/db/app.sqlite", "ext4"),
        ("/srv/share/db/app.sqlite", "nfs4"),
        ("/srv/smb share/app.sqlite", "cifs"),
        ("/srv/share/local/app.sqlite", "ext4"),  # the longest mount point wins
        ("/srv/sharex/app.sqlite", "ext4"),  # a prefix of the name is not a parent
    ],
)
def test_filesystem_type_picks_the_mount_that_holds_the_path(path, expected):
    assert filesystem_type(Path(path), MOUNTS) == expected


def test_database_on_a_network_share_is_refused(tmp_path):
    mounts = tmp_path / "mounts"
    mounts.write_text(MOUNTS)
    with pytest.raises(ConfigError, match=r"network file system \(nfs4\)"):
        ensure_local_disk(Path("/srv/share/db/app.sqlite"), mounts)
    ensure_local_disk(Path("/srv/share/local/app.sqlite"), mounts)
    ensure_local_disk(Path("/anything"), tmp_path / "missing")  # not Linux: no check


def basic(user: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {token}"}


def test_app_password_protects_every_page_except_health(settings):
    with TestClient(create_app(settings, password="s3cret")) as client:
        assert client.get("/health").status_code == 200
        denied = client.get("/")
        assert denied.status_code == 401
        assert denied.headers["X-Robots-Tag"] == "noindex, nofollow"
        assert denied.headers["WWW-Authenticate"].startswith("Basic")
        assert client.get("/static/app.css").status_code == 401
        assert client.get("/", headers=basic("owner", "wrong")).status_code == 401
        assert client.get("/", headers={"Authorization": "Basic !!!"}).status_code == 401
        assert client.get("/", headers=basic("anyone", "s3cret")).status_code == 200


def test_no_password_means_no_authentication(settings):
    with TestClient(create_app(settings, password="")) as client:
        assert client.get("/").status_code == 200


def test_backup_script_copies_the_database_and_checks_integrity(settings, tmp_path):
    with fixture_session(settings) as session:
        session.execute(
            text(
                "INSERT INTO games (appid, fetch_status, first_seen_at) "
                "VALUES (10, 'ok', '2026-09-30T00:00:00.000+00:00')"
            )
        )
    dest = tmp_path / "backups"

    result = subprocess.run(
        [str(PROJECT_ROOT / "scripts" / "backup_db.sh"), str(dest)],
        env={"DB_PATH": str(settings.paths.db_path), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "integrity_check ok, 1 games" in result.stdout
    (backup,) = dest.glob("app_*.sqlite")
    with sqlite3.connect(backup) as copy:
        assert copy.execute("SELECT appid FROM games").fetchall() == [(10,)]


def test_backup_script_reports_a_missing_database(tmp_path):
    result = subprocess.run(
        [str(PROJECT_ROOT / "scripts" / "backup_db.sh"), str(tmp_path)],
        env={"DB_PATH": str(tmp_path / "nope.sqlite"), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "database not found" in result.stderr
