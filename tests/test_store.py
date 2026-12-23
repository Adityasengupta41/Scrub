from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from ytrag.cache import AnswerCache
from ytrag.config import Settings
from ytrag.history import HistoryStore
from ytrag.store import ChunkStore, StoreError, open_client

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

    def create_payload_index(self, name: str, field_name: str, field_schema: object) -> None:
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
