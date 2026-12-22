from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from ytrag.config import Settings
from ytrag.history import HistoryStore
from ytrag.store import StoreError, open_client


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
