import hashlib
import os

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.web import templating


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
    for label in ("Dasbor", "Prediksi", "Penelitian", "Dataset"):
        assert f">{label}</a>" in html
    assert 'aria-current="page">Dasbor' in html

    html = client.get("/games?lang=en").text
    for label in ("Overview", "Games", "Gallery", "Annotations", "Quality", "Download"):
        assert f">{label}</a>" in html
    assert 'aria-current="page">Dataset' in html and 'aria-current="page">Games' in html


def test_static_urls_carry_a_content_hash(client, tmp_path, monkeypatch):
    css = (templating.STATIC_DIR / "app.css").read_bytes()
    expected = hashlib.sha256(css).hexdigest()[:10]
    html = client.get("/").text
    assert f'href="/static/app.css?v={expected}"' in html
    assert '"/static/htmx.min.js?v=' in html
    assert client.get(f"/static/app.css?v={expected}").status_code == 200

    monkeypatch.setattr(templating, "STATIC_DIR", tmp_path)
    asset = tmp_path / "site.css"
    asset.write_text("a { color: red }")
    first = templating.static_url("site.css")
    asset.write_text("a { color: blue }")
    os.utime(asset, ns=(asset.stat().st_atime_ns, asset.stat().st_mtime_ns + 1_000_000))
    assert templating.static_url("site.css") != first
