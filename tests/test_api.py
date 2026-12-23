import logging
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace

import httpx
import pytest
from fakes import VECTOR, World
from fastapi.testclient import TestClient
from qdrant_client.common.client_exceptions import QdrantException, ResourceExhaustedResponse
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from youtube_transcript_api import IpBlocked, TranscriptsDisabled, VideoUnavailable

from ytrag.answer import ANSWER_SCHEMA
from ytrag.api import _open_from_env, create_app
from ytrag.cache import COLLECTION as CACHE
from ytrag.clients import CloudflareEmbedder, GroqLLM, ProviderError
from ytrag.ingest import INDEX_VERSION
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.store import Source, StoredVideo
from ytrag.text import sparse_vector

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
QUESTION = "What is binary search?"
SESSION = {"X-Session-Id": "session-one-aaaaaa"}
VIDEO_DETAILS = ("duration", "chunk_count", "transcript_source")
SECOND_SESSION = {"X-Session-Id": "session-two-bbbbbb"}
QDRANT_FAILURES = [
    ResponseHandlingException(httpx.ReadTimeout("too slow")),
    ResourceExhaustedResponse("slow down", 3),
    UnexpectedResponse(429, "Too Many Requests", b"", httpx.Headers()),
    # What the client raises for a 429 whose Retry-After header is a date.
    QdrantException("Retry-After header value is not a valid integer"),
]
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
        "duration": None,
        "chunk_count": None,
        "transcript_source": None,
    }
    assert api.get(f"/api/videos/{VIDEO}").json() == {
        "video_id": VIDEO,
        "status": "ready",
        "title": "Binary Search",
        "stage": "ready",
        "error": None,
        "duration": 80,
        "chunk_count": 2,
        "transcript_source": "youtube",
    }

    response = ask(api)

    assert response.status_code == 200
    answer = response.json()
    retrieval = answer.pop("retrieval")
    assert (retrieval["candidates"], retrieval["kept"], retrieval["reranked_by"]) == (2, 2, "jina")
    assert set(answer.pop("timings_ms")) == {"embed", "search", "rerank", "llm", "total"}
    assert answer == {
        "covered": True,
        "summary": "It halves.",
        "language": "en",
        "moment": {"start": 7, "end": 7, "label": "0:07"},
        "also_at": [],
        "evidence": [
            {"idx": 3, "start": 12.0, "end": 16.0, "text": "line 3"},
            {"idx": 4, "start": 16.0, "end": 20.0, "text": "line 4"},
        ],
        "cache": "miss",
        "similarity": None,
        "transcript_source": "youtube",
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
    assert first["retrieval"] is not None and second["retrieval"] is None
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
    assert "Paste its transcript below" in failed["error"]["message"]

    pasted = api.post(f"/api/videos/{VIDEO}/transcript", json={"text": PANEL})

    assert pasted.status_code == 202
    video = api.get(f"/api/videos/{VIDEO}").json()
    assert (video["status"], video["chunk_count"]) == ("ready", 1)
    assert video["transcript_source"] == "uploaded"
    lines = api.get(f"/api/videos/{VIDEO}/transcript").json()["lines"]
    assert video["duration"] == int(lines[-1]["end"])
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
    assert [video.json()[name] for name in VIDEO_DETAILS] == [None, None, None]
    assert_error(ask(api), 404, "NOT_INDEXED")

    world.transcripts.error = None
    assert api.post("/api/videos", json={"url": VIDEO}).status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"


def test_a_video_being_indexed_is_not_started_twice_or_answered(
    api: TestClient, world: World
) -> None:
    jobs = api.app.state.jobs  # type: ignore[attr-defined]
    jobs.start(VIDEO)
    assert "still being prepared" in assert_error(ask(api), 409, "NOT_INDEXED")
    jobs.advance(VIDEO, "storing")
    world.index(VIDEO)  # some chunks are stored already
    status = api.get(f"/api/videos/{VIDEO}").json()
    assert (status["status"], status["stage"]) == ("indexing", "storing")
    assert [status[name] for name in VIDEO_DETAILS] == [None, None, None]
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


def break_qdrant(
    monkeypatch: pytest.MonkeyPatch, world: World, method: str, error: Exception
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(world.client, method, fail)


@pytest.mark.parametrize("error", QDRANT_FAILURES)
@pytest.mark.parametrize("method", ["scroll", "retrieve", "query_points"])
def test_every_qdrant_failure_while_asking_is_busy(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch, method: str, error: Exception
) -> None:
    world.index(VIDEO)
    break_qdrant(monkeypatch, world, method, error)
    assert_error(ask(api), 503, "BUSY")


@pytest.mark.parametrize("error", QDRANT_FAILURES)
def test_every_qdrant_failure_while_adding_a_video_is_busy(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    with monkeypatch.context() as broken:
        break_qdrant(broken, world, "scroll", error)
        assert_error(api.post("/api/videos", json={"url": VIDEO}), 503, "BUSY")
    break_qdrant(monkeypatch, world, "upsert", error)
    assert api.post("/api/videos", json={"url": VIDEO}).status_code == 202
    failed = api.get(f"/api/videos/{VIDEO}").json()
    assert failed["status"] == "failed"
    assert failed["error"] == {
        "code": "BUSY",
        "message": "The service is busy. Wait a minute and try again.",
    }


def test_a_failed_search_counts_on_no_limit(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.index(VIDEO)
    with monkeypatch.context() as broken:

        def fail(*args: object) -> None:
            raise QDRANT_FAILURES[0]

        broken.setattr(world.services.store, "search_hybrid", fail)
        for number in range(11):  # one more than the session may ask in an hour
            assert_error(ask(api, f"What is step {number}?"), 503, "BUSY")
    limits = api.app.state.limits  # type: ignore[attr-defined]
    assert limits._budget._used == 0
    assert not any(limits._questions._used.values())
    assert ask(api).status_code == 200
    assert limits._budget._used == 1


def test_a_question_counts_once_the_llm_was_called(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.llm.error = GROQ_MINUTE
    for number in range(10):
        assert_error(ask(api, f"What is step {number}?"), 503, "BUSY")
    assert "60 minutes" in assert_error(ask(api, "What is step 10?"), 429, "BUSY")
    assert api.app.state.limits._budget._used == 10  # type: ignore[attr-defined]


def test_an_unexpected_error_shows_no_details(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.llm.error = RuntimeError("secret detail")  # type: ignore[assignment]
    response = ask(api)
    assert_error(response, 500, "BUSY")
    assert "secret detail" not in response.text


def from_ip(address: str, session: dict[str, str] = SESSION) -> dict[str, str]:
    return {**session, "X-Forwarded-For": address}


def block(api: TestClient, world: World, video_id: str = VIDEO) -> None:
    """Make fetching from YouTube fail, as it may on a server."""
    world.transcripts.error = IpBlocked(video_id)
    api.post("/api/videos", json={"url": video_id})


def paste(
    api: TestClient, video_id: str = VIDEO, text: str = PANEL, headers: dict[str, str] | None = None
) -> httpx.Response:
    return api.post(f"/api/videos/{video_id}/transcript", json={"text": text}, headers=headers)


def test_the_second_start_of_a_running_video_does_nothing(api: TestClient, world: World) -> None:
    api.app.state.jobs.start(VIDEO)  # type: ignore[attr-defined]
    again = api.post("/api/videos", json={"url": VIDEO})
    assert (again.status_code, again.json()["status"]) == (202, "indexing")
    assert world.transcripts.calls == 0


@pytest.mark.parametrize("error", [None, VideoUnavailable(VIDEO), ConnectionError("down")])
def test_pasting_is_refused_unless_captions_were_blocked_or_missing(
    api: TestClient, world: World, error: Exception | None
) -> None:
    if error is not None:
        world.transcripts.error = error
        api.post("/api/videos", json={"url": VIDEO})
    assert "by its link first" in assert_error(paste(api), 409, "INVALID_REQUEST")
    assert_error(ask(api), 404, "NOT_INDEXED")


def test_pasting_is_allowed_for_a_video_without_captions(api: TestClient, world: World) -> None:
    world.transcripts.error = TranscriptsDisabled(VIDEO)
    api.post("/api/videos", json={"url": VIDEO})
    assert paste(api).status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"


def test_a_stored_transcript_cannot_be_overwritten_by_pasting(
    api: TestClient, world: World
) -> None:
    block(api, world)
    paste(api)
    block(api, world)  # fails again, but the pasted transcript stays
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"
    other = paste(api, text="0:00\nsomething else\n")
    assert "already has a transcript" in assert_error(other, 409, "INVALID_REQUEST")
    lines = api.get(f"/api/videos/{VIDEO}/transcript").json()["lines"]
    assert lines[0]["text"] == "hello and welcome"


def test_pasting_can_be_retried_after_the_paste_itself_failed(
    api: TestClient, world: World
) -> None:
    block(api, world)
    world.embedder.error = ProviderError("Cloudflare: HTTP 400", 400)
    paste(api)
    assert api.get(f"/api/videos/{VIDEO}").json()["error"]["code"] == "BUSY"
    world.embedder.error = None
    assert paste(api).status_code == 202
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"


def test_answers_say_that_the_transcript_was_uploaded_until_youtube_replaces_it(
    api: TestClient, world: World
) -> None:
    long_panel = "".join(f"0:{i:02d}\npasted {i}\n" for i in range(10))
    block(api, world)
    paste(api, text=long_panel)
    stored = world.services.store.stored_video(VIDEO)
    assert stored is not None and stored.caption_type == "uploaded"
    uploaded = [ask(api).json() for _ in range(2)]
    assert [answer["cache"] for answer in uploaded] == ["miss", "exact"]
    assert [answer["transcript_source"] for answer in uploaded] == ["uploaded", "uploaded"]

    world.transcripts.error = None
    assert api.post("/api/videos", json={"url": VIDEO}).status_code == 202

    fetched = ask(api).json()
    assert (fetched["cache"], fetched["transcript_source"]) == ("miss", "youtube")
    assert fetched["evidence"][0]["text"] == "line 3"
    lines = api.get(f"/api/videos/{VIDEO}/transcript").json()["lines"]
    assert [line["text"] for line in lines] == [f"line {i}" for i in range(20)]


def panel(word: str, gap_s: int) -> str:
    return "".join(f"0:{i * gap_s:02d}\n{word} {i}\n" for i in range(6))


def test_youtube_captions_leave_no_answers_from_the_pasted_transcript(
    api: TestClient, world: World
) -> None:
    block(api, world)
    paste(api, text=panel("pasted", 5))
    ask(api)
    assert world.services.cache.count(VIDEO) == 1
    world.transcripts.error = None
    api.post("/api/videos", json={"url": VIDEO})
    assert world.services.cache.count(VIDEO) == 0


def test_a_second_pasted_transcript_gets_no_answers_from_the_first(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    block(api, world)
    paste(api, text=panel("first", 5))
    assert [ask(api).json()["cache"] for _ in range(2)] == ["miss", "exact"]

    # YouTube works again, but saving its captions fails, so the first transcript is lost.
    world.transcripts.error = None
    with monkeypatch.context() as broken:
        break_qdrant(broken, world, "upsert", QDRANT_FAILURES[0])
        api.post("/api/videos", json={"url": VIDEO})
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "failed"
    block(api, world)
    assert paste(api, text=panel("second", 9)).status_code == 202

    for expected in ("miss", "exact"):
        answer = ask(api).json()
        assert answer["cache"] == expected
        evidence = [(line["text"], line["start"]) for line in answer["evidence"]]
        assert evidence == [("second 3", 27.0), ("second 4", 36.0)]


def test_if_the_old_answers_cannot_be_deleted_the_old_transcript_stays(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    block(api, world)
    paste(api, text=panel("pasted", 5))
    before = ask(api).json()
    world.transcripts.error = None
    real = world.client.delete

    def fail_for_answers(collection: str, **kwargs: object) -> object:
        if collection == CACHE:
            raise QDRANT_FAILURES[0]
        return real(collection, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as broken:
        broken.setattr(world.client, "delete", fail_for_answers)
        api.post("/api/videos", json={"url": VIDEO})
    assert api.app.state.jobs.get(VIDEO).failure.code == "BUSY"  # type: ignore[attr-defined]
    assert api.get(f"/api/videos/{VIDEO}").json()["status"] == "ready"
    after = ask(api).json()
    assert (after["cache"], after["transcript_source"]) == ("exact", "uploaded")
    assert after["evidence"] == before["evidence"]

    api.post("/api/videos", json={"url": VIDEO})  # and it can be tried again
    assert ask(api).json()["transcript_source"] == "youtube"


def test_the_uploaded_transcript_answers_while_youtube_is_tried_again(
    api: TestClient, world: World
) -> None:
    block(api, world)
    paste(api, text="".join(f"0:{i:02d}\npasted {i}\n" for i in range(10)))
    api.app.state.jobs.start(VIDEO)  # type: ignore[attr-defined]
    assert ask(api).json()["transcript_source"] == "uploaded"


def test_three_uploads_an_hour_for_each_address(api: TestClient, world: World) -> None:
    ids = [f"video{i:06d}" for i in range(4)]
    for video_id in ids:
        block(api, world, video_id)
    home = {"X-Forwarded-For": "203.0.113.7"}
    assert_error(paste(api, ids[0], "no times", home), 422, "INVALID_REQUEST")  # is not counted
    for video_id in ids[:3]:
        assert paste(api, video_id, headers=home).status_code == 202
    message = assert_error(paste(api, ids[3], headers=home), 429, "BUSY")
    assert "transcripts" in message
    assert paste(api, ids[3], headers={"X-Forwarded-For": "203.0.113.8"}).status_code == 202


def ask_thirty(api: TestClient, addresses: list[str]) -> None:
    """Thirty new questions, each from a new session, so only the address can be limited."""
    for number, address in enumerate(addresses):
        headers = from_ip(address, {"X-Session-Id": f"session-{number:010d}"})
        assert ask(api, f"What is step {number}?", headers).status_code == 200


def test_thirty_questions_an_hour_for_each_address(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    ask_thirty(api, ["203.0.113.7"] * 30)
    question = "What is step 30?"
    assert_error(ask(api, question, from_ip("203.0.113.7")), 429, "BUSY")
    assert ask(api, question, from_ip("203.0.113.8")).status_code == 200


def test_fake_addresses_in_front_do_not_get_around_the_limit(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    ask_thirty(api, [f"198.51.100.{number}, 203.0.113.7" for number in range(30)])
    fake_first = from_ip("198.51.100.99, 203.0.113.7")
    assert_error(ask(api, "What is step 30?", fake_first), 429, "BUSY")


def test_the_last_address_counts_when_the_header_is_sent_twice(
    api: TestClient, world: World
) -> None:
    world.index(VIDEO)
    ask_thirty(api, ["203.0.113.7"] * 30)
    headers = [*SESSION.items(), ("X-Forwarded-For", "198.51.100.1")]
    headers.append(("X-Forwarded-For", "203.0.113.7"))
    body = {"video_id": VIDEO, "question": "What is step 30?"}
    assert_error(api.post("/api/ask", json=body, headers=headers), 429, "BUSY")


def test_without_the_header_the_connection_address_counts(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    for number in range(30):
        session = {"X-Session-Id": f"session-{number:010d}"}
        assert ask(api, f"What is step {number}?", session).status_code == 200
    assert_error(ask(api, "What is step 30?"), 429, "BUSY")
    assert ask(api, "What is step 30?", from_ip("203.0.113.7")).status_code == 200


def through_render(visitor: str) -> str:
    """The chain in the live log: the visitor, then Cloudflare, then Render's own network."""
    return f"{visitor}, 104.23.160.10, 10.16.5.2"


def test_visitors_behind_the_same_proxies_have_separate_limits(
    api: TestClient, world: World
) -> None:
    world.index(VIDEO)
    ask_thirty(api, [through_render(f"198.51.100.{n}, 203.0.113.7") for n in range(30)])
    question = "What is step 30?"
    assert_error(ask(api, question, from_ip(through_render("203.0.113.7"))), 429, "BUSY")
    assert ask(api, question, from_ip(through_render("203.0.113.8"))).status_code == 200


@pytest.mark.parametrize("header", ["", "104.23.160.10, 10.16.5.2"])
def test_a_header_without_a_visitor_counts_the_connection_address(
    api: TestClient, world: World, header: str
) -> None:
    world.index(VIDEO)
    ask_thirty(api, [header] * 30)
    assert_error(ask(api, "What is step 30?"), 429, "BUSY")


def test_a_forwarded_header_that_is_no_address_is_ignored(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    ask_thirty(api, [f"made-up-{number}" for number in range(30)])
    assert_error(ask(api, "What is step 30?", from_ip("made-up-30")), 429, "BUSY")


def test_the_daily_budget_stops_before_groq_but_not_the_cache(
    api: TestClient, world: World
) -> None:
    world.index(VIDEO)
    for number in range(90):
        headers = from_ip(f"203.0.113.{number}", {"X-Session-Id": f"session-{number:010d}"})
        assert ask(api, f"What is step {number}?", headers).status_code == 200
    message = assert_error(
        ask(api, "What is step 90?", from_ip("198.51.100.1")), 429, "DAILY_LIMIT"
    )
    assert "tomorrow" in message
    assert len(world.llm.prompts) == 90
    assert ask(api, "What is step 3?").json()["cache"] == "exact"


def test_history_saved_before_the_newer_fields_still_opens(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    old = ask(api).json()
    api.delete("/api/history", headers=SESSION)
    del old["transcript_source"], old["retrieval"]
    world.services.history.add(SESSION["X-Session-Id"], VIDEO, QUESTION, old)
    items = api.get("/api/history", headers=SESSION).json()["items"]
    assert items[0]["answer"]["transcript_source"] == "youtube"
    assert items[0]["answer"]["retrieval"] is None


def test_ten_new_questions_an_hour_but_cached_ones_are_free(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    for number in range(10):
        assert ask(api, f"What is step {number}?").json()["cache"] == "miss"
    message = assert_error(ask(api, "What is step 10?"), 429, "BUSY")
    assert "60 minutes" in message
    assert ask(api, "What is step 3?").json()["cache"] == "exact"
    elsewhere = from_ip("203.0.113.7", SECOND_SESSION)
    assert ask(api, "What is step 10?", elsewhere).status_code == 200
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
    world.transcripts.error = IpBlocked(OTHER)
    api.post("/api/videos", json={"url": OTHER})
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
    assert first["retrieval"]["kept"] == 1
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


@pytest.mark.parametrize("error", QDRANT_FAILURES)
def test_a_failed_cache_and_history_save_do_not_lose_the_answer(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    world.index(VIDEO)
    break_qdrant(monkeypatch, world, "upsert", error)  # only the two saves use it here
    response = ask(api)
    assert (response.status_code, response.json()["summary"]) == (200, "It halves.")
    monkeypatch.undo()
    assert api.get("/api/history", headers=SESSION).json() == {"items": []}
    assert ask(api).json()["cache"] == "miss"


def test_a_request_that_is_too_large_is_refused(api: TestClient) -> None:
    headers = {"Content-Type": "application/json"}
    response = api.post("/api/ask", content=b"x" * 13_000_001, headers=headers)
    assert "too large" in assert_error(response, 413, "INVALID_REQUEST")


def test_health_calls_no_service() -> None:
    # Without entering the client, startup never runs, so there are no services to call.
    app = create_app(lambda: nullcontext(None))  # type: ignore[arg-type, return-value]
    response = TestClient(app).get("/api/health")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


def fill_the_server(api: TestClient) -> None:
    for number in range(3):
        api.app.state.jobs.start(f"video{number:06d}")  # type: ignore[attr-defined]


def test_a_fourth_video_must_wait_until_another_is_done(api: TestClient, world: World) -> None:
    fill_the_server(api)
    refused = api.post("/api/videos", json={"url": VIDEO})
    assert "being prepared" in assert_error(refused, 503, "BUSY")
    api.app.state.jobs.finish("video000000")  # type: ignore[attr-defined]
    assert api.post("/api/videos", json={"url": VIDEO}).status_code == 202


def test_a_pasted_transcript_still_opens_while_the_server_is_full(
    api: TestClient, world: World
) -> None:
    block(api, world)
    paste(api)
    fill_the_server(api)
    again = api.post("/api/videos", json={"url": VIDEO})
    assert (again.status_code, again.json()["status"]) == (200, "ready")


def test_a_paste_refused_because_the_server_is_full_does_not_count(
    api: TestClient, world: World
) -> None:
    block(api, world)
    fill_the_server(api)
    assert_error(paste(api), 503, "BUSY")
    assert not api.app.state.limits._uploads._used  # type: ignore[attr-defined]


def failing_http(status: int, body: dict[str, object]) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    )


def test_the_log_names_groqs_daily_limit_but_not_the_organisation(
    api: TestClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.index(VIDEO)
    message = "Rate limit reached in organization `org_secret` on tokens per day (TPD): Limit 1"
    with failing_http(429, {"error": {"message": message}}) as http:
        llm = GroqLLM("groq-key", "m", http)
        api.app.state.services = replace(world.services, llm=llm)  # type: ignore[attr-defined]
        assert_error(ask(api), 429, "DAILY_LIMIT")
    assert "POST /api/ask failed: Groq: HTTP 429 (daily limit)" in caplog.text
    assert "org_secret" not in caplog.text


def test_the_log_leaves_out_what_cloudflare_quotes(
    api: TestClient, world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.index(OTHER)
    message = f"acct-secret cannot embed: {QUESTION}"
    with failing_http(400, {"errors": [{"message": message}]}) as http:
        embedder = CloudflareEmbedder("acct-secret", "cf-token", "m", http)
        api.app.state.services = replace(  # type: ignore[attr-defined]
            world.services, embedder=embedder
        )
        assert_error(ask(api, video_id=OTHER), 503, "BUSY")
        api.post("/api/videos", json={"url": VIDEO})
    assert "POST /api/ask failed: Cloudflare: HTTP 400\n" in caplog.text
    assert f"Indexing {VIDEO} failed: Cloudflare: HTTP 400\n" in caplog.text
    assert QUESTION not in caplog.text
    assert "acct-secret" not in caplog.text


@pytest.mark.parametrize("error", [None, IpBlocked(VIDEO)])
def test_each_indexing_job_logs_the_peak_memory_once(
    api: TestClient,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception | None,
) -> None:
    monkeypatch.setattr("ytrag.api.peak_memory_mb", lambda: 123)
    caplog.set_level(logging.INFO, "ytrag")
    world.transcripts.error = error
    api.post("/api/videos", json={"url": VIDEO})
    assert caplog.text.count(f"Peak memory after indexing {VIDEO}: 123 MB\n") == 1


@pytest.fixture
def ytrag_log_level() -> Iterator[None]:
    """Put the package's log level back afterwards."""
    ytrag = logging.getLogger("ytrag")
    level = ytrag.level
    yield
    ytrag.setLevel(level)


def test_the_server_logs_info_for_this_package_only(
    ytrag_log_level: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with monkeypatch.context() as server:
        server.setattr("ytrag.api.load_settings", lambda: None)
        server.setattr("ytrag.api.open_services", nullcontext)
        # basicConfig does nothing while the root logger has handlers, and pytest adds some.
        server.setattr(logging.getLogger(), "handlers", [])
        _open_from_env()
        logging.getLogger("ytrag.clients").info("Groq tokens: 7 prompt")
        logging.getLogger("httpx").info("a URL with the account ID")
    assert capsys.readouterr().err == "INFO ytrag.clients: Groq tokens: 7 prompt\n"


def test_asking_reads_the_stored_video_once(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.index(VIDEO)
    real = world.services.store.stored_video
    calls: list[str] = []

    def counted(video_id: str) -> StoredVideo | None:
        calls.append(video_id)
        return real(video_id)

    monkeypatch.setattr(world.services.store, "stored_video", counted)
    assert ask(api).status_code == 200
    assert calls == [VIDEO]


def index_steps(world: World, count: int, filler: str = "") -> None:
    """One line of 45.5 seconds in each chunk, from 1000.7 seconds on, so times are easy to spot."""
    chunks = []
    for i in range(count):
        start = 1000.7 + i * 45.5
        chunks.append(Chunk(i, (Line(i, start, start + 45.5, f"step {i} {filler}"),)))
    source = Source(VideoInfo(VIDEO, "Binary Search", None), "en", "automatic")
    sparse = [sparse_vector(chunk.text) for chunk in chunks]
    world.services.store.add_chunks(source, chunks, [VECTOR] * count, sparse, INDEX_VERSION)


class LaterIsBetter:
    """Scores a chunk 0.0123 for each step, so the last chunk of the video wins."""

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        return [int(text.split()[1]) * 0.0123 for text in texts]


def test_retrieval_lists_the_kept_chunks_best_first_and_never_reaches_the_llm(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_steps(world, 25)
    monkeypatch.setattr(world.jina, "rerank", LaterIsBetter().rerank)
    retrieval = ask(api, "What is step 24?").json()["retrieval"]

    assert (retrieval["candidates"], retrieval["kept"]) == (20, 5)
    assert retrieval["reranked_by"] == "jina"
    matches = retrieval["matches"]
    steps = [round(match["score"] / 0.0123) for match in matches]
    assert steps == sorted(steps, reverse=True) and len(steps) == 5
    assert steps[0] == 24
    for step, match in zip(steps, matches, strict=True):
        start = 1000.7 + step * 45.5
        assert (match["start"], match["end"]) == (int(start), int(start + 45.5))

    [prompt] = world.llm.prompts
    for match in matches:
        for value in match.values():
            assert str(value) not in prompt
    assert set(ANSWER_SCHEMA["properties"]) == {  # type: ignore[call-overload]
        "covered",
        "summary",
        "evidence_lines",
        "main_line",
    }


def test_without_jina_the_matches_have_no_score(api: TestClient, world: World) -> None:
    world.index(VIDEO)
    world.jina.error = ProviderError("Jina: HTTP 402", 402)
    assert ask(api).json()["retrieval"] == {
        "candidates": 1,
        "kept": 1,
        "reranked_by": "none",
        "matches": [{"start": 0, "end": 80, "score": None}],
    }


def test_kept_leaves_out_chunks_that_did_not_fit_in_the_prompt(
    api: TestClient, world: World
) -> None:
    index_steps(world, 8, filler="word " * 600)
    retrieval = ask(api).json()["retrieval"]
    sent = world.llm.prompts[0].count("[L")
    assert 1 <= sent < 5
    assert (retrieval["candidates"], retrieval["kept"]) == (8, sent)
    assert len(retrieval["matches"]) == sent


def test_a_video_stored_earlier_gets_its_details_from_one_read(
    api: TestClient, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_steps(world, 4)
    real = world.client.scroll
    fields: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        fields.append(kwargs["with_payload"])
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(world.client, "scroll", counted)
    for _ in range(3):
        video = api.get(f"/api/videos/{VIDEO}").json()
        assert [video[name] for name in VIDEO_DETAILS] == [1182, 4, "youtube"]
    assert fields.count(["chunk_idx", "end"]) == 1
    assert world.transcripts.calls == world.embedder.calls == 0


def test_the_details_change_when_youtube_replaces_a_pasted_transcript(
    api: TestClient, world: World
) -> None:
    block(api, world)
    paste(api)
    assert api.get(f"/api/videos/{VIDEO}").json()["transcript_source"] == "uploaded"
    world.transcripts.error = None
    api.post("/api/videos", json={"url": VIDEO})
    video = api.get(f"/api/videos/{VIDEO}").json()
    assert [video[name] for name in VIDEO_DETAILS] == [80, 2, "youtube"]
