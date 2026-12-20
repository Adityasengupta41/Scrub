from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from ytrag.clients import EMBED_DIM
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.retrieval import EmptyQuestion, SearchMode, SearchResult, search
from ytrag.store import ChunkStore, Source
from ytrag.text import sparse_vector

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
MODES: tuple[SearchMode, ...] = ("dense", "sparse", "hybrid")


def unit(axis: int) -> list[float]:
    vector = [0.0] * EMBED_DIM
    vector[axis] = 1.0
    return vector


# Every question embeds to NEAR. Chunks stored with FAR are the last thing dense search returns.
NEAR = unit(0)
FAR = unit(1)


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [list(NEAR) for _ in texts]


@pytest.fixture
def store() -> Iterator[ChunkStore]:
    client = QdrantClient(location=":memory:")
    chunk_store = ChunkStore(client)
    chunk_store.ensure_collection()
    yield chunk_store
    client.close()


def index(store: ChunkStore, video_id: str, chunks: list[tuple[str, list[float]]]) -> None:
    """Store one chunk per (text, dense vector), 30 seconds each."""
    stored = [
        Chunk(i, (Line(i, i * 30.0, i * 30.0 + 30.0, text),)) for i, (text, _) in enumerate(chunks)
    ]
    source = Source(VideoInfo(video_id, "Title", None), "en", "automatic")
    dense = [vector for _, vector in chunks]
    sparse = [sparse_vector(text) for text, _ in chunks]
    store.add_chunks(source, stored, dense, sparse, index_version=2)


def run(store: ChunkStore, question: str, mode: SearchMode, limit: int = 20) -> SearchResult:
    return search(VIDEO, question, mode, limit, store=store, embedder=FakeEmbedder())


@pytest.mark.parametrize("mode", MODES)
def test_results_never_leave_the_chosen_video(store: ChunkStore, mode: SearchMode) -> None:
    index(store, VIDEO, [("loops repeat code", FAR), ("functions return values", FAR)])
    # The other video matches the question better on both dense and keywords.
    index(store, OTHER, [("binary search binary search", NEAR)] * 5)

    result = run(store, "binary search loops functions", mode, limit=20)

    assert result.hits
    assert {hit.video_id for hit in result.hits} == {VIDEO}


def test_sparse_finds_an_exact_rare_word_that_dense_ranks_last(store: ChunkStore) -> None:
    common = [(f"array sum example {i}", NEAR) for i in range(10)]
    index(store, VIDEO, [*common[:5], ("kadane array trick", FAR), *common[5:]])

    dense = run(store, "kadane array", "dense", limit=11)
    sparse = run(store, "kadane array", "sparse", limit=11)
    hybrid = run(store, "kadane array", "hybrid", limit=11)

    assert dense.hits[-1].text == "kadane array trick"
    assert sparse.hits[0].text == "kadane array trick"
    assert sparse.hits[0].chunk_idx == 5
    assert (sparse.hits[0].start, sparse.hits[0].end) == (150.0, 180.0)
    # RRF may still rank chunks that are good on both lists higher, but sparse lifts it off last.
    assert hybrid.hits[-1].text != "kadane array trick"


@pytest.mark.parametrize("mode", ["sparse", "hybrid"])
def test_hindi_query_matches_hindi_chunk(store: ChunkStore, mode: SearchMode) -> None:
    index(
        store,
        VIDEO,
        [
            ("loop ek hi code baar baar chalata hai", NEAR),
            ("बाइनरी सर्च में हम एरे को आधा करते हैं", FAR),
            ("function values return karta hai", NEAR),
        ],
    )

    result = run(store, "बाइनरी सर्च क्या है?", mode)

    assert result.hits[0].text == "बाइनरी सर्च में हम एरे को आधा करते हैं"


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_empty_question_is_rejected_before_embedding(store: ChunkStore, question: str) -> None:
    embedder = FakeEmbedder()
    with pytest.raises(EmptyQuestion):
        search(VIDEO, question, "hybrid", store=store, embedder=embedder)
    assert embedder.calls == 0


def test_question_without_tokens_runs_dense_only(store: ChunkStore) -> None:
    index(store, VIDEO, [("far chunk", FAR), ("near chunk", NEAR)])

    hybrid = run(store, "?!", "hybrid")
    sparse = run(store, "?!", "sparse")

    assert [hit.text for hit in hybrid.hits] == ["near chunk", "far chunk"]
    assert sparse.hits == []


def test_question_vector_is_returned_with_one_embedding_call(store: ChunkStore) -> None:
    index(store, VIDEO, [("near chunk", NEAR)])
    embedder = FakeEmbedder()

    result = search(VIDEO, "near", "hybrid", store=store, embedder=embedder)

    assert result.question_vector == NEAR
    assert embedder.calls == 1


def test_limit_caps_the_number_of_hits(store: ChunkStore) -> None:
    index(store, VIDEO, [(f"array example {i}", NEAR) for i in range(10)])
    for mode in MODES:
        assert len(run(store, "array", mode, limit=3).hits) == 3


def test_unknown_mode_is_refused(store: ChunkStore) -> None:
    with pytest.raises(ValueError, match="Unknown search mode"):
        run(store, "array", "keyword")  # type: ignore[arg-type]
