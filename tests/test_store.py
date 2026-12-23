from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fakes import VECTOR
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

from ytrag.answer import not_covered
from ytrag.cache import AnswerCache, CacheKey
from ytrag.config import Settings
from ytrag.history import HistoryStore
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.store import ChunkStore, Source, StoreError, open_client

# Every field the app filters or sorts by, written out so a dropped index fails the test.
EXPECTED_INDEXES = {
    "ytrag_chunks": {"video_id"},
    "ytrag_cache": {
        "video_id",
        "language",
        "index_version",
        "prompt_version",
        "caption_language",
    },
    "ytrag_history": {"session_id", "video_id", "created_at"},
}


class FakeCloud:
    """Remembers collections and payload indexes, which Qdrant's in-memory mode does not report."""

    def __init__(self) -> None:
        self.indexes: dict[str, set[str]] = {}
        self.created: list[tuple[str, str]] = []
        self.fail_after: int | None = None

    def collection_exists(self, name: str) -> bool:
        return name in self.indexes

    def create_collection(self, name: str, **config: object) -> None:
        assert name not in self.indexes, "Qdrant refuses to create a collection twice"
        self.indexes[name] = set()

    def get_collection(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(payload_schema=dict.fromkeys(self.indexes[name]))

    def create_payload_index(self, name: str, field_name: str, **config: object) -> None:
        if self.fail_after is not None and len(self.created) >= self.fail_after:
            raise ConnectionError("lost the store")
        self.indexes[name].add(field_name)
        self.created.append((name, field_name))


def ensure_all(cloud: FakeCloud) -> None:
    client: QdrantClient = cloud  # type: ignore[assignment]
    store = ChunkStore(client)
    for collection in (store, AnswerCache(client, store), HistoryStore(client)):
        collection.ensure_collection()


@pytest.fixture
def local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setattr("ytrag.store.LOCAL_PATH", str(tmp_path / "qdrant"))
    return Settings(_env_file=None, qdrant_mode="local")


def test_the_local_client_works_from_many_threads_and_keeps_its_data(local: Settings) -> None:
    client = open_client(local)
    history = HistoryStore(client)
    history.ensure_collection()

    def add_and_read(number: int) -> int:
        history.add("s", "aaaaaaaaaaa", f"question {number}", {})
        return len(history.recent("s", None, 100))

    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(add_and_read, range(40)))
    client.close()
    assert max(counts) == 40

    reopened = open_client(local)
    questions = {item.question for item in HistoryStore(reopened).recent("s", None, 100)}
    reopened.close()
    assert questions == {f"question {i}" for i in range(40)}


def test_a_folder_in_use_is_named_in_the_error(local: Settings) -> None:
    client = open_client(local)
    with pytest.raises(StoreError, match="in use by another process"):
        open_client(local)
    client.close()


def test_every_collection_gets_its_indexes_once() -> None:
    cloud = FakeCloud()
    ensure_all(cloud)
    assert cloud.indexes == EXPECTED_INDEXES
    created = list(cloud.created)
    ensure_all(cloud)
    assert cloud.created == created


@pytest.mark.parametrize("fail_after", range(9))
def test_indexes_lost_to_a_broken_connection_are_created_next_time(fail_after: int) -> None:
    cloud = FakeCloud()
    cloud.fail_after = fail_after
    with pytest.raises(ConnectionError):
        ensure_all(cloud)
    cloud.fail_after = None
    ensure_all(cloud)
    assert cloud.indexes == EXPECTED_INDEXES


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The timeout of every request a cloud client tries to send. Each request then fails."""
    timeouts: list[float] = []

    def refuse(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        phases = set(request.extensions["timeout"].values())
        assert len(phases) == 1
        timeouts.append(phases.pop())
        raise httpx.ReadTimeout("too slow")

    monkeypatch.setattr(httpx.Client, "send", refuse)
    return timeouts


@pytest.fixture
def cloud_client(sent: list[float]) -> QdrantClient:
    settings = Settings(
        _env_file=None,
        qdrant_mode="cloud",
        qdrant_url="https://qdrant.invalid",
        qdrant_api_key="not-a-key",
    )
    client = open_client(settings)
    sent.clear()  # the client asks for the server's version when it is made
    return client


KEY = CacheKey("aaaaaaaaaaa", "en", 1, 1, "en")


@pytest.mark.parametrize(
    "call",
    [
        lambda client: ChunkStore(client).stored_video("aaaaaaaaaaa"),
        lambda client: ChunkStore(client).lines("aaaaaaaaaaa"),
        lambda client: ChunkStore(client).search_dense("aaaaaaaaaaa", VECTOR, 5),
        lambda client: ChunkStore(client).search_hybrid("aaaaaaaaaaa", VECTOR, [1], 5),
        lambda client: AnswerCache(client, ChunkStore(client)).find_exact(KEY, "why?"),
        lambda client: AnswerCache(client, ChunkStore(client)).find_similar(KEY, "why?", VECTOR),
        lambda client: AnswerCache(client, ChunkStore(client)).save(
            KEY, "why?", VECTOR, not_covered("en"), "jina"
        ),
        lambda client: HistoryStore(client).add("s", "aaaaaaaaaaa", "why?", {}),
        lambda client: HistoryStore(client).recent("s", None, 5),
        lambda client: HistoryStore(client).clear("s"),
    ],
)
def test_calls_a_student_waits_for_give_up_after_ten_seconds(
    cloud_client: QdrantClient, sent: list[float], call: Callable[[QdrantClient], object]
) -> None:
    with pytest.raises(ResponseHandlingException):
        call(cloud_client)
    assert sent == [10]


def test_indexing_writes_may_take_longer(
    cloud_client: QdrantClient, sent: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ChunkStore(cloud_client)
    with pytest.raises(ResponseHandlingException):
        store.delete_video("aaaaaaaaaaa")
    source = Source(VideoInfo("aaaaaaaaaaa", "Title", None), "en", "automatic")
    chunks = [Chunk(0, (Line(0, 0.0, 4.0, "hello"),))]
    with pytest.raises(ResponseHandlingException):
        store.add_chunks(source, chunks, [VECTOR], [([1], [1.0])], 1)
    monkeypatch.setattr(cloud_client, "upsert", lambda *args, **kwargs: None)
    with pytest.raises(ResponseHandlingException):  # now from marking the video complete
        store.add_chunks(source, chunks, [VECTOR], [([1], [1.0])], 1)
    assert sent == [30, 30, 30]
