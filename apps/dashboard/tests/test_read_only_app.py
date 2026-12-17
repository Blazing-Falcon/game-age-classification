"""Bilingual pages, startup validation, and read-only HTTP endpoints."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from fastapi import Request
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from sqlalchemy import select
from starlette.datastructures import Headers
from starlette.types import Message, Scope

from app.config import PROJECT_ROOT, ConfigError, load_settings
from app.core.numbers import format_number
from app.main import create_app
from app.models import Screenshot
from app.services.dataset import EXPORT_FILES
from app.web.templating import WEB_DIR

REAL_DB = PROJECT_ROOT / "data/db/app.sqlite"
REAL_EXPORT = PROJECT_ROOT / "data/exports/dataset_20261125_102221"
ROBOTS_TAG = "noindex, nofollow"


@pytest.fixture
def client(seeded_settings):
    with TestClient(create_app(seeded_settings)) as test_client:
        yield test_client


def check_pages(client: TestClient, appid: int, screenshot_id: int) -> None:
    pages = (
        "/",
        "/predict",
        "/research",
        "/research/dataset",
        "/research/classical",
        "/research/cnn",
        "/research/transfer",
        "/research/holdout",
        "/research/explainability",
        "/dataset",
        "/games",
        f"/games/{appid}",
        "/gallery",
        "/gallery?all=1",
        "/annotations",
        "/quality",
    )
    partials = (
        "/games/table",
        f"/games/{appid}/raw",
        "/gallery/grid?seed=13",
        f"/gallery/view/{screenshot_id}?seed=13",
        "/annotations/list",
    )
    for lang in ("id", "en"):
        for path in (*pages, *partials):
            response = (
                client.get(path, params={"lang": lang})
                if "?" not in path
                else client.get(f"{path}&lang={lang}")
            )
            assert response.status_code == 200, path
            assert response.headers["X-Robots-Tag"] == ROBOTS_TAG
            assert "Cookie" in response.headers["Vary"]
            if path in pages:
                assert f'<html lang="{lang}">' in response.text, path
        robots = client.get("/robots.txt", params={"lang": lang})
        assert robots.status_code == 200
        assert robots.text == "User-agent: *\nDisallow: /\n"
        assert robots.headers["X-Robots-Tag"] == ROBOTS_TAG


def check_files(client: TestClient, filenames: tuple[str, ...]) -> None:
    for lang in ("id", "en"):
        for filename in filenames:
            response = client.get(f"/dataset/download/{filename}", params={"lang": lang})
            assert response.status_code == 200, filename
            assert filename in response.headers["Content-Disposition"]
            assert response.headers["X-Robots-Tag"] == ROBOTS_TAG


def test_fixture_pages_and_downloads_render_in_both_languages(client, seeded_settings):
    check_pages(client, appid=40, screenshot_id=40)
    check_files(client, (*EXPORT_FILES, f"{seeded_settings.dataset.export_name}.zip"))
    for lang, month, numbers in (
        ("id", "Oktober", ("2.966", "17.114", "2.450", "516", "334", "9.959", "hanya ESRB E10+")),
        ("en", "October", ("2,966", "17,114", "2,450", "516", "334", "9,959", "ESRB E10+ only")),
    ):
        html = client.get(f"/dataset?lang={lang}").text
        assert all(value in html for value in (*numbers, f"29 {month} 2026", "a" * 64))
        assert all(filename in html for filename in EXPORT_FILES)
        assert "PEGI 3, 7 · ESRB EC, E" in client.get(f"/?lang={lang}").text


def catalog_keys(tree: dict[str, Any], prefix: str = "") -> Iterator[str]:
    for key, value in tree.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from catalog_keys(value, f"{dotted}.")
        else:
            assert isinstance(value, str), dotted
            yield dotted


def test_catalogs_have_the_same_keys():
    id_catalog, en_catalog = (
        yaml.safe_load((WEB_DIR / "locales" / f"{lang}.yaml").read_text(encoding="utf-8"))
        for lang in ("id", "en")
    )
    assert set(catalog_keys(id_catalog)) == set(catalog_keys(en_catalog))


def test_catalog_missing_key_fails_the_render(client):
    template = client.app.state.templates.env.from_string("{{ t('missing.key') }}")
    request = Request({"type": "http", "state": {"language": "id"}})
    with pytest.raises(KeyError, match="missing"):
        template.render(request=request)


def test_only_predict_routes_accept_post(client):
    assert [
        route.path
        for route in iter_route_contexts(client.app.routes)
        if "POST" in (route.methods or ())
    ] == ["/predict", "/predict/explain"]
    assert client.post("/dataset").status_code == 405


@pytest.mark.parametrize(
    ("language", "integer", "decimal", "percentage"),
    [("id", "2.966", "0,814", "67,5%"), ("en", "2,966", "0.814", "67.5%")],
)
def test_number_formats(language, integer, decimal, percentage):
    assert format_number(2966, language) == integer
    assert format_number(0.814, language, 3) == decimal
    assert format_number(0.675, language, 1, percent=True) == percentage
    assert format_number(0.8, language, 3) == decimal[:2] + "800"


@pytest.mark.parametrize(("language", "separator"), [("id", ","), ("en", ".")])
def test_number_formats_scientific_notation_and_unsigned_zero(language, separator):
    assert format_number(0.000615472, language, 1, scientific=True) == f"6{separator}2e-4"
    assert format_number(0.001, language, 1, scientific=True) == f"1{separator}0e-3"
    assert format_number(-0.0006, language, 3, signed=True) == f"-0{separator}001"
    assert format_number(0.0006, language, 3, signed=True) == f"+0{separator}001"
    for value in (-0.0004, -0.0, 0, 0.0004):
        assert format_number(value, language, 3) == f"0{separator}000"
        assert format_number(value, language, 3, signed=True) == f"0{separator}000"
    assert format_number(-0.0, language, None, signed=True) == "0"
    assert format_number(-0.0, language, 1, scientific=True, signed=True) == f"0{separator}0e0"
    assert format_number(-0.0004, language, 1, percent=True, signed=True) == f"0{separator}0%"


def test_language_precedence_cookie_and_switch(client):
    default = client.get("/")
    assert '<html lang="id">' in default.text and "set-cookie" not in default.headers
    supplied = client.get("/games?label=anak&label=dewasa&lang=en&q=war")
    assert '<html lang="en">' in supplied.text
    cookie = supplied.headers["Set-Cookie"]
    assert all(
        token in cookie for token in ("lang=en", "Max-Age=31536000", "Path=/", "SameSite=lax")
    )
    assert supplied.headers["Vary"] == "Cookie"
    for lang in ("id", "en"):
        url = re.search(rf'href="([^"]+)" lang="{lang}"', supplied.text).group(1)
        query = parse_qs(urlsplit(url.replace("&amp;", "&")).query)
        assert query == {"label": ["anak", "dewasa"], "q": ["war"], "lang": [lang]}
    assert '<html lang="en">' in client.get("/").text
    assert '<html lang="en">' in client.get("/?lang=fr").text
    assert '<html lang="id">' in client.get("/?lang=id").text
    assert '<html lang="id">' in client.get("/").text
    client.cookies.set("lang", "fr")
    assert '<html lang="id">' in client.get("/").text


def test_media_uses_startup_allow_list(client):
    allowed = client.get("/media/10/10_0.jpg")
    assert allowed.status_code == 200
    assert allowed.content == b"fixture image"
    for path in ("10/broken.jpg", "unlisted.jpg", "10/%2e%2e/10/10_0.jpg", "%2e%2e/config.yaml"):
        assert client.get(f"/media/{path}").status_code == 404


def test_crawler_header_is_present_on_success_errors_and_redirects(client):
    @client.app.get("/m1-test-error")
    async def error() -> None:
        raise RuntimeError("intentional test error")

    with TestClient(client.app, raise_server_exceptions=False) as local_client:
        for path, status in (
            ("/", 200),
            ("/health", 200),
            ("/static/app.css", 200),
            ("/media/10/10_0.jpg", 200),
            ("/export", 301),
            ("/missing", 404),
            ("/media/nonexistent.jpg", 404),
            ("/games/invalid", 422),
            ("/m1-test-error", 500),
        ):
            response = local_client.get(path, follow_redirects=False)
            assert response.status_code == status
            assert response.headers["X-Robots-Tag"] == ROBOTS_TAG


def test_download_allow_list_and_redirect(client, seeded_settings):
    archive = seeded_settings.dataset.export_name + ".zip"
    for filename in ("images/10.jpg", "extra.csv", f"{archive}.sha256", "images%2F..%2Fgames.csv"):
        assert client.get(f"/dataset/download/{filename}").status_code == 404
    response = client.get("/export", follow_redirects=False)
    assert response.status_code == 301
    assert response.headers["Location"] == "/dataset#download"


def test_startup_refuses_wrong_database_revision(make_settings):
    settings = make_settings({"db": {"expected_revision": "9999"}})
    with pytest.raises(ConfigError, match=r"Database revision 0003; expected 9999"):
        create_app(settings)


@pytest.mark.parametrize("missing", ["folder", "manifest"])
def test_startup_refuses_missing_export(settings, missing):
    folder = settings.paths.exports_dir / settings.dataset.export_name
    if missing == "folder":
        folder.rename(folder.with_name("other-export"))
    else:
        (folder / "manifest.json").unlink()
    with pytest.raises(ConfigError, match=rf"Dataset (export )?{missing} not found:"):
        create_app(settings)


@pytest.mark.skipif(
    not REAL_DB.is_file() or not REAL_EXPORT.is_dir(), reason="frozen data unavailable"
)
def test_real_frozen_data_in_both_languages():
    settings = load_settings(PROJECT_ROOT / "config.example.yaml")
    assert settings.paths.db_path == REAL_DB
    assert settings.paths.db_path.stat().st_mode & 0o777 == 0o444
    app = create_app(settings, password="")
    with app.state.db.read() as session:
        shot_id = session.scalar(
            select(Screenshot.id)
            .where(Screenshot.appid == 1252330, Screenshot.qa_status == "ok")
            .order_by(Screenshot.order_idx)
            .limit(1)
        )
    assert shot_id is not None
    archive = REAL_EXPORT.with_suffix(".zip")

    async def check_archive(lang: str) -> None:
        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": f"/dataset/download/{archive.name}",
            "query_string": f"lang={lang}".encode(),
            "headers": [],
            "extensions": {"http.response.pathsend": {}},
        }
        messages: list[Message] = []

        async def receive() -> Message:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: Message) -> None:
            messages.append(message)

        await app(scope, receive, send)
        start, file = messages
        headers = Headers(raw=start["headers"])
        assert start["status"] == 200
        assert headers["X-Robots-Tag"] == ROBOTS_TAG
        assert archive.name in headers["Content-Disposition"]
        assert headers["Content-Length"] == str(archive.stat().st_size)
        assert file == {"type": "http.response.pathsend", "path": str(archive)}

    with TestClient(app) as client:
        check_pages(client, appid=1252330, screenshot_id=shot_id)
        check_files(client, EXPORT_FILES)
        for lang in ("id", "en"):
            response = client.get(
                f"/dataset/download/{archive.name}",
                params={"lang": lang},
                headers={"Range": "bytes=0-3"},
            )
            assert response.status_code == 206
            assert response.content == b"PK\x03\x04"
            assert archive.name in response.headers["Content-Disposition"]
            assert response.headers["X-Robots-Tag"] == ROBOTS_TAG

    for language in ("id", "en"):
        asyncio.run(check_archive(language))
