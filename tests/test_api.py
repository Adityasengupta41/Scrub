from collections.abc import Iterator
from contextlib import nullcontext

import httpx
import pytest
from fakes import World
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException
from youtube_transcript_api import IpBlocked, TranscriptsDisabled, VideoUnavailable

from ytrag.api import create_app
from ytrag.clients import ProviderError

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
QUESTION = "What is binary search?"
SESSION = {"X-Session-Id": "session-one-aaaaaa"}
SECOND_SESSION = {"X-Session-Id": "session-two-bbbbbb"}
PANEL = "0:00\nhello and welcome\n0:05\nbinary search halves the array\n"
GROQ_DAILY = ProviderError(
    "Groq: HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization "
    "`org_secret` service tier `on_demand` on tokens per day (TPD): Limit 200000",
    429,
)
GROQ_MINUTE = ProviderError(
    "Groq: HTTP 429: Rate limit reached for model `openai/gpt-oss-120b` in organization "
    "`org_secret` service tier `on_demand` on tokens per minute (TPM): Limit 8000",
    429,
)


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    yield made
    made.close()


@pytest.fixture
def api(world: World) -> Iterator[TestClient]:
    app = create_app(lambda: nullcontext(world.services))
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def ask(
    api: TestClient,
    question: str = QUESTION,
    session: dict[str, str] = SESSION,
    video_id: str = VIDEO,
) -> httpx.Response:
    body = {"video_id": video_id, "question": question}
    return api.post("/api/ask", json=body, headers=session)


def assert_error(response: httpx.Response, status: int, code: str) -> str:
    """Check the shape and return the message."""
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code
    assert "Traceback" not in response.text
    assert "org_secret" not in response.text
    return body["error"]["message"]


def test_from_link_to_answer(api: TestClient, world: World) -> None:
    added = api.post("/api/videos", json={"url": f"https://youtu.be/{VIDEO}"})
    assert added.status_code == 202
    assert added.json() == {
        "video_id": VIDEO,
        "status": "indexing",
        "title": None,
        "stage": "fetching",
        "error": None,
    }
    video = api.get(f"/api/videos/{VIDEO}").json()
    assert (video["status"], video["title"]) == ("ready", "Binary Search")

    response = ask(api)

    assert response.status_code == 200
    answer = response.json()
    assert set(answer.pop("timings_ms")) == {"embed", "search", "rerank", "llm", "total"}
    assert answer == {
        "covered": True,
        "summary": "It halves.",
        "language": "en",
        "moment": {"start": 12, "end": 12, "label": "0:12"},
        "also_at": [],
        "evidence": [
            {"idx": 3, "start": 12.0, "end": 16.0, "text": "line 3"},
            {"idx": 4, "start": 16.0, "end": 20.0, "text": "line 4"},
        ],
        "cache": "miss",
        "similarity": None,
    }


def test_adding_a_ready_video_again_fetches_nothing(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    response = api.post("/api/videos", json={"url": VIDEO})
    assert (response.status_code, response.json()["status"]) == (200, "ready")
    assert world.transcripts.calls == 0


def test_a_cache_hit_makes_no_llm_call(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    first, second = ask(api).json(), ask(api, "  what is BINARY search ").json()
    assert (first["cache"], second["cache"], second["similarity"]) == ("miss", "exact", 1.0)
    assert second["moment"] == first["moment"]
    assert len(world.llm.prompts) == 1


def test_transcript_lists_every_line_in_order(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    body = api.get(f"/api/videos/{VIDEO}/transcript").json()
    assert (body["video_id"], body["title"]) == (VIDEO, "Binary Search")
    assert [line["idx"] for line in body["lines"]] == list(range(20))
    assert body["lines"][1] == {"idx": 1, "start": 4.0, "end": 8.0, "text": "line 1"}


def test_a_blocked_video_can_be_added_by_pasting(api: TestClient, world: World) -> None:
    world.transcripts.error = IpBlocked(VIDEO)
    api.post("/api/videos", json={"url": VIDEO})
    failed = api.get(f"/api/videos/{VIDEO}").json()
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "TRANSCRIPT_BLOCKED"
    assert "Show transcript" in failed["error"]["message"]

    pasted = api.post(f"/api/videos/{VIDEO}/transcript", json={"text": PANEL})

    assert pasted.status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"
    lines = api.get(f"/api/videos/{VIDEO}/transcript").json()["lines"]
    assert [line["text"] for line in lines] == [
        "hello and welcome",
        "binary search halves the array",
    ]


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (TranscriptsDisabled(VIDEO), "NO_CAPTIONS"),
        (VideoUnavailable(VIDEO), "VIDEO_UNAVAILABLE"),
        (IpBlocked(VIDEO), "TRANSCRIPT_BLOCKED"),
        (ConnectionError("down"), "BUSY"),
        (RuntimeError("a bug"), "BUSY"),
    ],
)
def test_failed_indexing_is_reported_and_can_be_retried(
    api: TestClient, world: World, error: Exception, code: str
) -> None:
    world.transcripts.error = error
    api.post("/api/videos", json={"url": VIDEO})
    video = api.get(f"/api/videos/{VIDEO}")
    assert video.status_code == 200
    assert (video.json()["status"], video.json()["error"]["code"]) == ("failed", code)
    assert_error(ask(api), 404, "NOT_INDEXED")

    world.transcripts.error = None
    assert api.post("/api/videos", json={"url": VIDEO}).status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"


def test_a_video_being_indexed_is_not_started_twice_or_answered(
    api: TestClient, world: World
) -> None:
    api.app.state.jobs.start(VIDEO)  # type: ignore[attr-defined]
    world.index(VIDEO)  # some chunks are stored already
    again = api.post("/api/videos", json={"url": VIDEO})
    assert (again.status_code, again.json()["status"]) == (202, "indexing")
    assert world.transcripts.calls == 0
    assert "still being prepared" in assert_error(ask(api), 409, "NOT_INDEXED")
    assert_error(api.get(f"/api/videos/{VIDEO}/transcript"), 409, "NOT_INDEXED")


def test_invalid_links(api: TestClient) -> None:
    assert_error(api.post("/api/videos", json={"url": "https://vimeo.com/1"}), 400, "INVALID_URL")
    assert_error(api.get("/api/videos/short"), 400, "INVALID_URL")
    assert_error(ask(api, video_id="short"), 400, "INVALID_URL")


def test_unknown_videos(api: TestClient) -> None:
    assert_error(api.get(f"/api/videos/{VIDEO}"), 404, "NOT_INDEXED")
    assert_error(api.get(f"/api/videos/{VIDEO}/transcript"), 404, "NOT_INDEXED")
    assert_error(ask(api), 404, "NOT_INDEXED")


def test_groq_limits_for_the_day_and_the_minute_differ(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.llm.error = GROQ_DAILY
    assert "tomorrow" in assert_error(ask(api), 429, "DAILY_LIMIT")
    world.llm.error = GROQ_MINUTE
    assert_error(ask(api), 503, "BUSY")


def test_qdrant_failure_is_busy(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(video_id: str) -> None:
        raise ResponseHandlingException(ConnectionError("down"))

    monkeypatch.setattr(world.services.store, "stored_video", fail)
    assert_error(ask(api), 503, "BUSY")


def test_an_unexpected_error_shows_no_details(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.llm.error = RuntimeError("secret detail")  # type: ignore[assignment]
    response = ask(api)
    assert_error(response, 500, "BUSY")
    assert "secret detail" not in response.text


def test_ten_new_questions_an_hour_but_cached_ones_are_free(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    for number in range(10):
        assert ask(api, f"What is step {number}?").json()["cache"] == "miss"
    message = assert_error(ask(api, "What is step 10?"), 429, "BUSY")
    assert "60 minutes" in message
    assert ask(api, "What is step 3?").json()["cache"] == "exact"
    assert ask(api, "What is step 10?", SECOND_SESSION).status_code == 200
    assert len(world.llm.prompts) == 11


@pytest.mark.parametrize("question", ["", "  a  ", "x" * 301])
def test_question_length(api: TestClient, world: World, question: str) -> None:
    world.index(VIDEO)
    assert "3 to 300" in assert_error(ask(api, question), 422, "INVALID_REQUEST")
    assert world.embedder.calls == 0


def test_other_invalid_requests_have_the_same_shape(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    assert "X-Session-Id" in assert_error(ask(api, session={}), 422, "INVALID_REQUEST")
    assert_error(ask(api, session={"X-Session-Id": "short"}), 422, "INVALID_REQUEST")
    assert_error(api.post("/api/videos", json={}), 422, "INVALID_REQUEST")
    assert_error(api.get("/api/history?limit=0", headers=SESSION), 422, "INVALID_REQUEST")
    assert_error(api.get("/api/nothing"), 404, "INVALID_REQUEST")
    paste = api.post(f"/api/videos/{OTHER}/transcript", json={"text": "no times here"})
    assert "Show transcript" in assert_error(paste, 422, "INVALID_REQUEST")


def test_history_is_newest_first_and_full(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.index(OTHER)
    first = ask(api, "What is step 1?").json()
    ask(api, "What is step 2?")
    ask(api, "What is step 3?", video_id=OTHER)
    calls = len(world.llm.prompts)

    items = api.get("/api/history", headers=SESSION).json()["items"]
    one_video = api.get(f"/api/history?video_id={VIDEO}&limit=1", headers=SESSION).json()["items"]

    assert [item["question"] for item in items] == [
        "What is step 3?",
        "What is step 2?",
        "What is step 1?",
    ]
    assert items[2]["answer"] == first
    assert set(items[0]) == {"id", "video_id", "question", "created_at", "answer"}
    assert [item["question"] for item in one_video] == ["What is step 2?"]
    assert len(world.llm.prompts) == calls


def test_history_is_kept_apart_between_sessions(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    ask(api)
    ask(api, session=SECOND_SESSION)
    assert api.delete("/api/history", headers=SESSION).status_code == 204
    assert api.get("/api/history", headers=SESSION).json() == {"items": []}
    assert len(api.get("/api/history", headers=SECOND_SESSION).json()["items"]) == 1
    assert_error(api.get("/api/history"), 422, "INVALID_REQUEST")


def test_a_history_failure_does_not_lose_the_answer(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise ResponseHandlingException(ConnectionError("down"))

    world.index(VIDEO)
    monkeypatch.setattr(world.services.history, "add", fail)
    assert ask(api).status_code == 200


def test_health_calls_no_service() -> None:
    # Without entering the client, startup never runs, so there are no services to call.
    app = create_app(lambda: nullcontext(None))  # type: ignore[arg-type, return-value]
    response = TestClient(app).get("/api/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})
