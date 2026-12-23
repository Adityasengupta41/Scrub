"""The website's files, and how the server sends them. How they behave is checked in a browser."""

import json
import re
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ytrag.api import FRONTEND, create_app
from ytrag.transcript import VIDEO_ID

FILES = sorted(path for path in FRONTEND.rglob("*") if path.is_file())
SCRIPTS = [path for path in FILES if path.suffix == ".js"]
# Ways to turn text into markup or code.
BANNED = re.compile(
    r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\b|new\s+Function"
    r"|\bon[a-z]+\s*=(?!=)"
)
API_PATH = re.compile(r"[\"'`](/api/[^\"'`?]*)")


@pytest.fixture
def site() -> Iterator[TestClient]:
    app = create_app(lambda: nullcontext(None))  # type: ignore[arg-type, return-value]
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def test_the_front_page_comes_with_the_policy(site: TestClient) -> None:
    page = site.get("/")
    assert (page.status_code, page.text) == (200, Path("frontend/index.html").read_text("utf-8"))
    policy = dict(
        rule.split(" ", 1) for rule in page.headers["Content-Security-Policy"].split("; ")
    )
    assert policy["default-src"] == "'none'"
    assert policy["script-src"] == "'self' https://www.youtube.com"
    assert policy["frame-src"] == "https://www.youtube-nocookie.com"
    assert "unsafe" not in page.headers["Content-Security-Policy"]


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: path.name)
def test_scripts_are_sent_as_javascript_and_checked_for_a_new_version(
    site: TestClient, path: Path
) -> None:
    reply = site.get(f"/{path.relative_to(FRONTEND).as_posix()}")
    assert reply.status_code == 200
    assert reply.headers["Content-Type"].startswith("text/javascript")
    assert reply.headers["Cache-Control"] == "no-cache"


def test_the_api_still_answers_beside_the_website(site: TestClient) -> None:
    assert site.get("/api/health").json() == {"status": "ok"}
    missing = site.get("/api/nothing")
    assert (missing.status_code, missing.json()["error"]["code"]) == (404, "INVALID_REQUEST")


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.name)
def test_no_file_can_turn_text_into_markup_or_code(path: Path) -> None:
    assert BANNED.findall(path.read_text("utf-8")) == []


def test_the_page_has_no_inline_scripts_or_styles() -> None:
    page = (FRONTEND / "index.html").read_text("utf-8")
    assert re.findall(r"<script[^>]*>", page) == ['<script type="module" src="js/app.js">']
    assert not re.search(r"<style|\sstyle=", page)  # the policy would block them


def test_every_api_path_in_the_scripts_is_a_route(site: TestClient) -> None:
    routes = [
        re.compile(re.sub(r"\{\w+\}", "[^/]+", route)) for route in site.app.openapi()["paths"]
    ]
    paths = {
        re.sub(r"\$\{[^}]*\}", "x", found)
        for script in SCRIPTS
        for found in API_PATH.findall(script.read_text("utf-8"))
    }
    assert len(paths) >= 6
    assert [path for path in paths if not any(route.fullmatch(path) for route in routes)] == []


def test_the_demo_videos_are_different_video_ids() -> None:
    ids = json.loads((FRONTEND / "demo-videos.json").read_text("utf-8"))
    assert ids and len(set(ids)) == len(ids)
    assert all(VIDEO_ID.fullmatch(video_id) for video_id in ids)
