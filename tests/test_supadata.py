import logging
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace

import httpx
import pytest
from fakes import World
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from youtube_transcript_api import IpBlocked, PoTokenRequired, TranscriptsDisabled, VideoUnavailable

from ytrag.api import create_app
from ytrag.clients import ProviderError
from ytrag.config import Settings
from ytrag.ingest import ingest
from ytrag.models import Line
from ytrag.service import open_services
from ytrag.store import COLLECTION, _supadata_point_id
from ytrag.supadata import JOB_CHECKS, Supadata
from ytrag.transcript import NoCaptions, TrackList, TranscriptBlocked
from ytrag.transcript import VideoUnavailable as OurVideoUnavailable

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
KEY = "sd_very_secret"
SESSION = {"X-Session-Id": "session-one-aaaaaa"}
DAY_S = 24 * 60 * 60
PANEL = "0:00\nhello and welcome\n0:05\nbinary search halves the array\n"
# The shape of a real reply: milliseconds, overlapping cues, and spaces at the start of a text.
CUES = [
    {"lang": "hi", "text": "आज का सवाल", "offset": 160, "duration": 3759},
    {"lang": "hi", "text": " [संगीत]", "offset": 1839, "duration": 100},
    {"lang": "hi", "text": " बाइनरी सर्च &amp; एरे", "offset": 3919, "duration": 4161},
]
TRANSCRIPT = {"lang": "hi", "availableLangs": ["hi"], "content": CUES, "source": "native"}

TWENTY_LINES = {
    "lang": "en",
    "content": [{"text": f"line {i}", "offset": i * 4000, "duration": 4000} for i in range(20)],
}


class FakeSupadata:
    """Gives the replies in order, and the last one again and again."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def ok(body: object = TRANSCRIPT) -> httpx.Response:
    return httpx.Response(200, json=body)


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    yield made
    made.close()


Make = Callable[..., Supadata]


@pytest.fixture
def make() -> Iterator[Make]:
    opened: list[httpx.Client] = []

    def build(fake: FakeSupadata) -> Supadata:
        http = httpx.Client(transport=httpx.MockTransport(fake))
        opened.append(http)
        return Supadata(KEY, http, wait=lambda seconds: None)

    yield build
    for http in opened:
        http.close()


def test_the_reply_becomes_ordinary_lines(make: Make) -> None:
    fake = FakeSupadata(ok())
    captions = make(fake).fetch(VIDEO, "hi")
    assert [(line.idx, line.start, line.end, line.text) for line in captions.lines] == [
        (0, 0.16, 1.839, "आज का सवाल"),
        (1, 3.919, 8.08, "बाइनरी सर्च & एरे"),
    ]
    assert (captions.language_code, captions.source) == ("hi", "supadata")


def test_only_existing_captions_are_asked_for_and_the_key_is_in_a_header(make: Make) -> None:
    fake = FakeSupadata(ok())
    make(fake).fetch(VIDEO)
    [request] = fake.requests
    assert dict(request.url.params) == {
        "url": f"https://www.youtube.com/watch?v={VIDEO}",
        "mode": "native",
        "text": "false",
    }
    assert request.headers["x-api-key"] == KEY
    assert KEY not in str(request.url)


@pytest.mark.parametrize(
    ("asked", "sent", "guessed"),
    [(None, None, True), ("hi-IN", "hi", False), ("en-US", "en", True)],
)
def test_language(make: Make, asked: str | None, sent: str | None, guessed: bool) -> None:
    fake = FakeSupadata(ok())
    captions = make(fake).fetch(VIDEO, asked)
    assert fake.requests[0].url.params.get("lang") == sent
    assert (captions.language_code, captions.language_guessed) == ("hi", guessed)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (httpx.Response(206, json={"error": "transcript-unavailable"}), NoCaptions),
        (ok({**TRANSCRIPT, "content": []}), NoCaptions),
        (httpx.Response(404, json={"error": "not-found"}), OurVideoUnavailable),
        (httpx.Response(403, json={"error": "forbidden"}), TranscriptBlocked),
        (httpx.Response(401, json={"error": "unauthorized"}), TranscriptBlocked),
        (httpx.Response(429, json={"error": "limit-exceeded"}), TranscriptBlocked),
        (httpx.Response(500, text="oops"), TranscriptBlocked),
        (httpx.ReadTimeout("slow"), TranscriptBlocked),
        (httpx.Response(200, text="<html>"), TranscriptBlocked),
        (ok(["not an object"]), TranscriptBlocked),
        (ok({"lang": "hi", "content": "plain text"}), TranscriptBlocked),
        (ok({"lang": "hi", "content": [{"text": "no times"}]}), TranscriptBlocked),
        (ok({"lang": None, "content": CUES}), TranscriptBlocked),
    ],
)
def test_failures(make: Make, reply: httpx.Response | Exception, error: type[Exception]) -> None:
    fake = FakeSupadata(reply)
    with pytest.raises(error) as caught:
        make(fake).fetch(VIDEO)
    assert type(caught.value) is error
    assert KEY not in str(caught.value)
    assert len(fake.requests) == 1  # a second try could cost another credit


def test_requests_for_two_videos_are_a_second_apart() -> None:
    now = [100.0]
    sent: list[float] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(now[0])
        now[0] += 0.4
        return ok()

    def wait(seconds: float) -> None:
        now[0] += seconds

    with httpx.Client(transport=httpx.MockTransport(reply)) as http:
        supadata = Supadata(KEY, http, wait=wait, clock=lambda: now[0])
        supadata.fetch(VIDEO)
        supadata.fetch(OTHER)
    assert sent[1] - sent[0] >= 1


def test_a_job_is_followed_to_its_end(make: Make) -> None:
    job = httpx.Response(202, json={"jobId": "job-1"})
    fake = FakeSupadata(job, ok({"status": "active"}), ok({"status": "completed", **TRANSCRIPT}))
    assert len(make(fake).fetch(VIDEO).lines) == 2
    assert [request.url.path for request in fake.requests] == [
        "/v1/transcript",
        "/v1/transcript/job-1",
        "/v1/transcript/job-1",
    ]


@pytest.mark.parametrize(
    ("end", "error", "checks"),
    [
        ({"status": "failed", "error": {"error": "transcript-unavailable"}}, NoCaptions, 1),
        ({"status": "failed", "error": {"error": "internal-error"}}, TranscriptBlocked, 1),
        ({"status": "failed", "error": None}, TranscriptBlocked, 1),
        ({"status": "queued"}, TranscriptBlocked, JOB_CHECKS),
    ],
)
def test_a_job_that_gives_nothing(
    make: Make, end: dict[str, object], error: type[Exception], checks: int
) -> None:
    fake = FakeSupadata(httpx.Response(202, json={"jobId": "job-1"}), ok(end))
    with pytest.raises(error):
        make(fake).fetch(VIDEO)
    assert len(fake.requests) == 1 + checks


# Through the API

Start = Callable[..., TestClient]


@pytest.fixture
def start(world: World, make: Make) -> Iterator[Start]:
    """The API on a server that YouTube blocks, with Supadata as the fallback."""
    clients: list[TestClient] = []
    world.transcripts.error = IpBlocked(VIDEO)

    def build(fake: FakeSupadata) -> TestClient:
        services = replace(world.services, fallback=make(fake))
        client = TestClient(
            create_app(lambda: nullcontext(services)), raise_server_exceptions=False
        )
        client.__enter__()
        clients.append(client)
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)


def add(api: TestClient, video_id: str = VIDEO) -> dict:
    api.post("/api/videos", json={"url": video_id})
    return api.get(f"/api/videos/{video_id}").json()


def ask(api: TestClient) -> dict:
    body = {"video_id": VIDEO, "question": "What is binary search?"}
    return api.post("/api/ask", json=body, headers=SESSION).json()


def test_a_blocked_video_becomes_ready_without_pasting(start: Start, world: World) -> None:
    fake = FakeSupadata(ok(TWENTY_LINES))
    api = start(fake)

    video = add(api)

    assert (video["status"], video["title"]) == ("ready", "Binary Search")
    assert (video["transcript_source"], video["duration"]) == ("supadata", 80)
    stored = world.services.store.stored_video(VIDEO)
    assert stored is not None and stored.language == "en"
    answer, again = ask(api), ask(api)
    assert (answer["covered"], answer["transcript_source"]) == (True, "supadata")
    assert answer["evidence"][0] == {"idx": 3, "start": 12.0, "end": 16.0, "text": "line 3"}
    assert (again["cache"], again["transcript_source"]) == ("exact", "supadata")


def test_a_supadata_video_added_again_tries_only_youtube(start: Start, world: World) -> None:
    fake = FakeSupadata(ok(TWENTY_LINES))
    api = start(fake)
    add(api)
    embedded = world.embedder.calls
    ask(api)

    video = add(api)
    assert (video["status"], video["transcript_source"]) == ("ready", "supadata")
    assert (len(fake.requests), world.transcripts.calls) == (1, 2)
    assert world.embedder.calls == embedded + 1  # the question; the captions stay as they were
    assert ask(api)["cache"] == "exact"

    world.transcripts.error = None
    assert add(api)["transcript_source"] == "youtube"
    assert len(fake.requests) == 1


def test_a_supadata_video_from_before_the_record_is_not_asked_for_again(
    start: Start, world: World
) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    add(api)
    world.client.delete(COLLECTION, points_selector=[_supadata_point_id(VIDEO)])
    assert world.services.store.supadata_record(VIDEO) is None
    assert add(api)["transcript_source"] == "supadata"
    assert len(fake.requests) == 1


def test_a_pasted_video_added_again_tries_only_youtube(start: Start, world: World) -> None:
    fake = FakeSupadata(ok())
    lines = [Line(0, 0.0, 5.0, "pasted")]
    services = world.services
    ingest(
        VIDEO,
        lines,
        store=services.store,
        embedder=services.embedder,
        http=services.http,
        forget_answers=services.cache.delete_video,
    )
    assert add(start(fake))["transcript_source"] == "uploaded"
    assert (len(fake.requests), world.transcripts.calls) == (0, 1)


def test_no_captions_is_remembered_after_a_restart(start: Start, world: World) -> None:
    fake = FakeSupadata(httpx.Response(206, json={"error": "transcript-unavailable"}))
    for _ in range(2):  # each `start` is a new server on the same database
        api = start(fake)
        assert add(api)["error"]["code"] == "NO_CAPTIONS"
    assert (len(fake.requests), world.transcripts.calls) == (1, 2)
    assert api.post(f"/api/videos/{VIDEO}/transcript", json={"text": PANEL}).status_code == 202
    assert add(api)["transcript_source"] == "uploaded"
    assert len(fake.requests) == 1


def test_paid_captions_survive_a_failure_after_them(start: Start, world: World) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    world.embedder.error = ProviderError("Cloudflare is down")
    assert add(api)["error"]["code"] == "BUSY"

    world.embedder.error = None
    video = add(api)
    assert (video["status"], video["transcript_source"]) == ("ready", "supadata")
    stored = world.services.store.stored_video(VIDEO)
    assert stored is not None and stored.language == "hi"
    lines = api.get(f"/api/videos/{VIDEO}/transcript").json()["lines"]
    assert [line["text"] for line in lines] == ["आज का सवाल", "बाइनरी सर्च & एरे"]
    assert len(fake.requests) == 1


def test_a_deleted_video_uses_the_captions_it_already_paid_for(start: Start, world: World) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    add(api)
    world.services.store.delete_video(VIDEO)
    assert world.services.store.count(VIDEO) == 0
    assert add(api)["transcript_source"] == "supadata"
    assert len(fake.requests) == 1


def test_without_a_place_to_remember_it_supadata_is_not_asked(
    start: Start, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)

    def refuse(*args: object, **kwargs: object) -> None:
        raise ResponseHandlingException(ConnectionError("down"))

    monkeypatch.setattr(world.client, "upsert", refuse)
    assert add(api)["error"]["code"] == "BUSY"
    assert fake.requests == []


def test_each_video_has_its_own_request(start: Start) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    assert [add(api, video)["status"] for video in (VIDEO, OTHER)] == ["ready", "ready"]
    assert len(fake.requests) == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (None, None),
        (TranscriptsDisabled(VIDEO), "NO_CAPTIONS"),
        (VideoUnavailable(VIDEO), "VIDEO_UNAVAILABLE"),
        (ConnectionError("down"), "BUSY"),
    ],
)
def test_supadata_is_not_used_unless_youtube_blocks(
    start: Start, world: World, error: Exception | None, code: str | None
) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    world.transcripts.error = error
    video = add(api)
    assert (video["error"] or {}).get("code") == code
    assert video["transcript_source"] == ("youtube" if error is None else None)
    assert fake.requests == []


class BlockedTrack:
    language_code = "hi"
    is_generated = True

    def fetch(self) -> list:
        raise PoTokenRequired(VIDEO)


def test_the_spoken_language_is_passed_on_if_youtube_listed_it(
    start: Start, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    tracks = TrackList((BlockedTrack(),), "hi")
    monkeypatch.setattr(world.transcripts, "list_tracks", lambda video_id: tracks)
    assert add(api)["status"] == "ready"
    assert fake.requests[0].url.params["lang"] == "hi"


@pytest.mark.parametrize(
    "reply", [httpx.Response(429, json={"error": "limit-exceeded"}), httpx.ReadTimeout("slow")]
)
def test_when_supadata_fails_the_transcript_can_be_pasted(
    start: Start, reply: httpx.Response | Exception
) -> None:
    fake = FakeSupadata(reply)
    api = start(fake)
    video = add(api)
    assert (video["status"], video["error"]["code"]) == ("failed", "TRANSCRIPT_BLOCKED")
    assert video["error"]["message"] == (
        "We couldn't fetch this video's captions automatically right now. "
        "Paste its transcript below to use it."
    )
    assert len(fake.requests) == 1
    assert api.post(f"/api/videos/{VIDEO}/transcript", json={"text": PANEL}).status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["transcript_source"] == "uploaded"


def make_older(world: World, seconds: float) -> None:
    """Move the time of the last request back."""
    record = world.services.store.supadata_record(VIDEO)
    assert record is not None
    older = replace(record, asked_at=record.asked_at - seconds)
    world.services.store.save_supadata_record(VIDEO, older)


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(429, json={"error": "limit-exceeded"}),
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("no network"),
        httpx.Response(500),
        httpx.Response(404),
    ],
)
def test_after_a_failure_supadata_is_asked_again_a_day_later(
    start: Start, world: World, failure: httpx.Response | Exception
) -> None:
    fake = FakeSupadata(failure, failure, ok())
    api = start(fake)
    before = time.time()
    assert add(api)["status"] == "failed"
    record = world.services.store.supadata_record(VIDEO)
    assert record is not None and before <= record.asked_at <= time.time()

    make_older(world, DAY_S - 60)
    assert add(api)["error"]["code"] == "TRANSCRIPT_BLOCKED"
    assert len(fake.requests) == 1
    make_older(world, 60)
    add(api)
    assert len(fake.requests) == 2

    add(api)  # the second failure starts a new day
    assert len(fake.requests) == 2
    make_older(world, DAY_S)
    assert add(api)["transcript_source"] == "supadata"
    assert len(fake.requests) == 3


def test_no_captions_is_final_even_a_day_later(start: Start, world: World) -> None:
    fake = FakeSupadata(httpx.Response(206))
    api = start(fake)
    add(api)
    make_older(world, 30 * DAY_S)
    assert add(api)["error"]["code"] == "NO_CAPTIONS"
    assert len(fake.requests) == 1


def test_captions_are_final_even_a_day_later(start: Start, world: World) -> None:
    fake = FakeSupadata(ok())
    api = start(fake)
    add(api)
    world.services.store.delete_video(VIDEO)
    make_older(world, 30 * DAY_S)
    assert add(api)["transcript_source"] == "supadata"
    assert len(fake.requests) == 1


def test_a_video_pasted_after_a_failure_is_never_asked_for_again(
    start: Start, world: World
) -> None:
    fake = FakeSupadata(httpx.Response(429))
    api = start(fake)
    add(api)
    api.post(f"/api/videos/{VIDEO}/transcript", json={"text": PANEL})
    make_older(world, 30 * DAY_S)
    assert add(api)["transcript_source"] == "uploaded"
    assert len(fake.requests) == 1


def test_the_key_is_never_logged(start: Start, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    add(start(FakeSupadata(httpx.Response(401, text=KEY))))
    assert "Supadata: HTTP 401" in caplog.text
    assert KEY not in caplog.text


@pytest.mark.parametrize(("key", "used"), [(None, False), (KEY, True)])
def test_the_fallback_needs_a_key(
    monkeypatch: pytest.MonkeyPatch, key: str | None, used: bool
) -> None:
    client = QdrantClient(location=":memory:")
    monkeypatch.setattr("ytrag.service.open_client", lambda settings: client)
    settings = Settings(
        _env_file=None,
        groq_api_key="x",
        cloudflare_account_id="x",
        cloudflare_api_token="x",
        jina_api_key="x",
        supadata_api_key=key,
    )
    with open_services(settings) as services:
        assert (services.fallback is not None) is used
