"""Stand-ins for the providers, shared by the service and API tests."""

import json

import httpx
from qdrant_client import QdrantClient

from ytrag.cache import AnswerCache
from ytrag.clients import EMBED_DIM, ProviderError
from ytrag.history import HistoryStore
from ytrag.ingest import INDEX_VERSION
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.service import Services
from ytrag.store import ChunkStore, Source
from ytrag.text import sparse_vector
from ytrag.transcript import TrackList

VECTOR = [1.0] + [0.0] * (EMBED_DIM - 1)


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0
        self.error: ProviderError | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return [VECTOR for _ in texts]


class FakeJina:
    """Ranks the texts in the order they came."""

    def __init__(self) -> None:
        self.error: ProviderError | None = None

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        if self.error is not None:
            raise self.error
        return [1.0 / (i + 1) for i in range(len(texts))]


class FakeLLM:
    """Cites lines 3 and 4 of the transcript."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.error: ProviderError | None = None

    def complete_json(self, system: str, user: str, schema: dict[str, object]) -> str:
        self.prompts.append(user)
        if self.error is not None:
            raise self.error
        reply = {"covered": True, "summary": "It halves.", "evidence_lines": [3, 4], "main_line": 3}
        return json.dumps(reply)


class FakeSnippet:
    def __init__(self, idx: int) -> None:
        self.text, self.start, self.duration = f"line {idx}", idx * 4.0, 4.0


class FakeTrack:
    language_code = "en"
    is_generated = True

    def fetch(self) -> list[FakeSnippet]:
        return [FakeSnippet(i) for i in range(20)]


class FakeTranscripts:
    def __init__(self) -> None:
        self.calls = 0
        self.error: Exception | None = None

    def list_tracks(self, video_id: str) -> TrackList:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return TrackList((FakeTrack(),), "en")


def oembed(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"title": "Binary Search", "author_name": "Teacher"})


class World:
    """Services over an in-memory Qdrant, with every fake in reach of the test."""

    def __init__(self) -> None:
        self.client = QdrantClient(location=":memory:", force_disable_check_same_thread=True)
        self.embedder = FakeEmbedder()
        self.jina = FakeJina()
        self.llm = FakeLLM()
        self.transcripts = FakeTranscripts()
        self.http = httpx.Client(transport=httpx.MockTransport(oembed))
        store = ChunkStore(self.client)
        self.services = Services(
            store=store,
            cache=AnswerCache(self.client, store),
            history=HistoryStore(self.client),
            embedder=self.embedder,
            jina=self.jina,
            llm=self.llm,
            http=self.http,
            transcripts=self.transcripts,
        )
        for collection in (store, self.services.cache, self.services.history):
            collection.ensure_collection()

    def index(self, video_id: str, word: str = "line") -> None:
        """Store 20 lines of 4 seconds in one chunk."""
        lines = tuple(Line(i, i * 4.0, (i + 1) * 4.0, f"{word} {i}") for i in range(20))
        source = Source(VideoInfo(video_id, "Binary Search", None), "en", "automatic")
        sparse = [sparse_vector(word)]
        self.services.store.add_chunks(source, [Chunk(0, lines)], [VECTOR], sparse, INDEX_VERSION)

    def close(self) -> None:
        self.http.close()
        self.client.close()
