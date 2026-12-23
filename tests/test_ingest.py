from collections.abc import Iterator

import httpx
import pytest
from qdrant_client import QdrantClient

from ytrag import ingest as ingest_module
from ytrag.clients import EMBED_DIM
from ytrag.ingest import INDEX_VERSION, ingest
from ytrag.models import Line
from ytrag.store import COLLECTION, UPSERT_BATCH, ChunkStore, point_id
from ytrag.transcript import LanguageNotAvailable, NoCaptions, TrackList

VIDEO_ID = "dQw4w9WgXcQ"
URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.texts.extend(texts)
        return [[1.0] + [0.0] * (EMBED_DIM - 1) for _ in texts]


class FailingEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding service down")


class FakeSnippet:
    def __init__(self, text: str, start: float, duration: float) -> None:
        self.text, self.start, self.duration = text, start, duration


class FakeTranscript:
    is_generated = True

    def __init__(self, count: int, language_code: str = "hi") -> None:
        self._count = count
        self.language_code = language_code

    def fetch(self) -> list[FakeSnippet]:
        return [FakeSnippet(f"वाक्य {i} सर्च", i * 4.0, 4.0) for i in range(self._count)]


class FakeTranscriptApi:
    """Automatic tracks in hi and en; hi is the spoken language unless `original` says not."""

    def __init__(self, count: int, original: str | None = "hi") -> None:
        self.calls = 0
        self._count = count
        self._original = original

    def list_tracks(self, video_id: str) -> TrackList:
        self.calls += 1
        tracks = (FakeTranscript(self._count, "en"), FakeTranscript(self._count, "hi"))
        return TrackList(tracks, self._original)


def oembed(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"title": "Binary Search", "author_name": "Teacher"})


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    qdrant = QdrantClient(location=":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def http() -> Iterator[httpx.Client]:
    with httpx.Client(transport=httpx.MockTransport(oembed)) as fake_http:
        yield fake_http


def run(
    client: QdrantClient,
    http: httpx.Client,
    api: FakeTranscriptApi,
    embedder: FakeEmbedder | FailingEmbedder | None = None,
    **kwargs: object,
) -> ingest_module.IngestResult:
    options: dict[str, object] = {"forget_answers": lambda video_id: None, **kwargs}
    return ingest(
        URL,
        store=ChunkStore(client),
        embedder=embedder or FakeEmbedder(),
        http=http,
        transcript_api=api,
        **options,  # type: ignore[arg-type]
    )


def all_payloads(client: QdrantClient) -> list[dict]:
    records, _ = client.scroll(COLLECTION, limit=10_000, with_payload=True)
    return [record.payload or {} for record in records]


def test_ingest_stores_every_line_with_payload_and_progress(
    client: QdrantClient, http: httpx.Client
) -> None:
    stages: list[str] = []
    embedder = FakeEmbedder()
    result = run(client, http, FakeTranscriptApi(100), embedder, on_progress=stages.append)

    assert stages == ["fetching", "chunking", "embedding", "storing", "ready"]
    assert not result.already_indexed
    assert (result.title, result.language, result.caption_type) == (
        "Binary Search",
        "hi",
        "automatic",
    )
    assert result.language_guessed is False
    payloads = all_payloads(client)
    assert len(payloads) == result.chunk_count > 1
    stored_lines = {line["idx"] for p in payloads for line in p["lines"]}
    assert stored_lines == set(range(100))
    first = min(payloads, key=lambda p: p["chunk_idx"])
    assert first["video_id"] == VIDEO_ID
    assert first["title"] == "Binary Search"
    assert first["channel"] == "Teacher"
    assert first["language"] == "hi"
    assert first["caption_type"] == "automatic"
    assert first["index_version"] == INDEX_VERSION
    assert first["start"] == 0.0
    assert first["lines"][0] == {"idx": 0, "start": 0.0, "end": 4.0, "text": "वाक्य 0 सर्च"}
    assert embedder.texts[0].startswith("Binary Search\nवाक्य 0 सर्च")


def test_indexing_twice_keeps_the_same_count_and_skips_the_work(
    client: QdrantClient, http: httpx.Client
) -> None:
    api = FakeTranscriptApi(100)
    first = run(client, http, api)
    stages: list[str] = []
    embedder = FakeEmbedder()
    second = run(client, http, api, embedder, on_progress=stages.append)

    assert second.already_indexed
    assert second.chunk_count == first.chunk_count
    assert (second.title, second.language, second.caption_type) == (
        "Binary Search",
        "hi",
        "automatic",
    )
    assert client.count(COLLECTION).count == first.chunk_count
    assert api.calls == 1
    assert embedder.texts == []
    assert stages == ["ready"]


def test_new_index_version_replaces_old_chunks(
    client: QdrantClient, http: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    run(client, http, FakeTranscriptApi(100))
    monkeypatch.setattr(ingest_module, "INDEX_VERSION", INDEX_VERSION + 1)
    result = run(client, http, FakeTranscriptApi(30))

    assert not result.already_indexed
    payloads = all_payloads(client)
    assert len(payloads) == result.chunk_count
    assert {p["index_version"] for p in payloads} == {INDEX_VERSION + 1}


def test_failed_store_leaves_nothing_behind(
    client: QdrantClient, http: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_upsert = client.upsert
    calls: list[int] = []

    def upsert_then_fail(*args: object, **kwargs: object) -> object:
        calls.append(1)
        if len(calls) > 1:
            raise ConnectionError("lost the store halfway")
        return real_upsert(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(client, "upsert", upsert_then_fail)
    # Enough lines for more than one upsert batch, so the first batch is really written.
    with pytest.raises(ConnectionError):
        run(client, http, FakeTranscriptApi(UPSERT_BATCH * 20))

    assert len(calls) == 2
    assert client.count(COLLECTION).count == 0


def test_failed_embedding_leaves_nothing_behind(client: QdrantClient, http: httpx.Client) -> None:
    with pytest.raises(RuntimeError):
        run(client, http, FakeTranscriptApi(100), FailingEmbedder())
    assert client.count(COLLECTION).count == 0


def test_uploaded_lines_are_used_instead_of_fetching(
    client: QdrantClient, http: httpx.Client
) -> None:
    api = FakeTranscriptApi(100)
    lines = [Line(0, 0.0, 3.0, "pasted line"), Line(1, 3.0, 6.0, "another")]
    result = run(client, http, api, lines=lines)

    assert api.calls == 0
    assert result.chunk_count == 1
    payload = all_payloads(client)[0]
    assert payload["text"] == "pasted line another"
    assert payload["language"] is None
    assert payload["caption_type"] == "uploaded"


def test_requested_language_is_indexed_and_a_different_one_replaces_it(
    client: QdrantClient, http: httpx.Client
) -> None:
    api = FakeTranscriptApi(100)
    first = run(client, http, api, language="en")
    assert first.language == "en"
    again = run(client, http, api, language="en-US")
    assert again.already_indexed
    no_preference = run(client, http, api)
    assert no_preference.already_indexed and no_preference.language == "en"
    switched = run(client, http, api, language="hi")
    assert not switched.already_indexed
    assert {p["language"] for p in all_payloads(client)} == {"hi"}
    assert api.calls == 2


def test_missing_requested_language_is_reported_and_stores_nothing(
    client: QdrantClient, http: httpx.Client
) -> None:
    with pytest.raises(LanguageNotAvailable, match="en, hi"):
        run(client, http, FakeTranscriptApi(100), language="bn")
    assert client.count(COLLECTION).count == 0


def test_guessed_language_is_reported(client: QdrantClient, http: httpx.Client) -> None:
    result = run(client, http, FakeTranscriptApi(100, original=None))
    assert result.language == "en"
    assert result.language_guessed is True


def test_empty_uploaded_lines_are_refused(client: QdrantClient, http: httpx.Client) -> None:
    with pytest.raises(NoCaptions):
        run(client, http, FakeTranscriptApi(1), lines=[])
    assert client.count(COLLECTION).count == 0


def test_point_ids_are_stable_and_distinct() -> None:
    assert point_id(VIDEO_ID, 0) == point_id(VIDEO_ID, 0)
    assert point_id(VIDEO_ID, 0) != point_id(VIDEO_ID, 1)
    assert point_id(VIDEO_ID, 0) != point_id("aaaaaaaaaaa", 0)


def test_collection_has_dense_and_idf_sparse_vectors(client: QdrantClient) -> None:
    store = ChunkStore(client)
    store.ensure_collection()
    store.ensure_collection()  # a second call must not fail
    info = client.get_collection(COLLECTION)
    dense = info.config.params.vectors["dense"]  # type: ignore[index]
    sparse = info.config.params.sparse_vectors["sparse"]  # type: ignore[index]
    assert dense.size == EMBED_DIM
    assert sparse.modifier == "idf"


def test_a_partly_stored_video_is_not_usable_and_is_indexed_again(
    client: QdrantClient, http: httpx.Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_upsert, real_delete = client.upsert, client.delete
    upserts: list[int] = []
    deletes: list[int] = []

    def upsert_once(*args: object, **kwargs: object) -> object:
        upserts.append(1)
        if len(upserts) > 1:
            raise ConnectionError("lost the store halfway")
        return real_upsert(*args, **kwargs)  # type: ignore[arg-type]

    def delete_once(*args: object, **kwargs: object) -> object:
        deletes.append(1)
        if len(deletes) > 1:
            raise ConnectionError("still down, so the clean-up fails too")
        return real_delete(*args, **kwargs)  # type: ignore[arg-type]

    api = FakeTranscriptApi(UPSERT_BATCH * 20)
    with monkeypatch.context() as broken:
        broken.setattr(client, "upsert", upsert_once)
        broken.setattr(client, "delete", delete_once)
        with pytest.raises(ConnectionError):
            run(client, http, api)

    store = ChunkStore(client)
    assert store.count(VIDEO_ID) == UPSERT_BATCH
    assert store.stored_video(VIDEO_ID) is None
    again = run(client, http, api)
    assert not again.already_indexed
    assert store.stored_video(VIDEO_ID) is not None
    assert len(store.lines(VIDEO_ID)) == UPSERT_BATCH * 20


def test_answers_are_forgotten_while_the_old_transcript_is_still_there(
    client: QdrantClient, http: httpx.Client
) -> None:
    store = ChunkStore(client)
    seen: list[tuple[str, int]] = []

    def forget(video_id: str) -> None:
        stored = store.stored_video(video_id)
        seen.append((video_id, store.count(video_id) if stored else 0))

    first = run(client, http, FakeTranscriptApi(100), forget_answers=forget)
    again = run(client, http, FakeTranscriptApi(100), forget_answers=forget)
    other = run(client, http, FakeTranscriptApi(10), forget_answers=forget, language="en")
    assert [result.replaced for result in (first, again, other)] == [False, False, True]
    assert seen == [(VIDEO_ID, 0), (VIDEO_ID, first.chunk_count)]  # nothing for `again`
