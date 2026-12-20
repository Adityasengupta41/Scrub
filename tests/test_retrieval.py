from collections.abc import Iterator

import pytest
from qdrant_client import QdrantClient

from ytrag.clients import EMBED_DIM, ProviderError
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.retrieval import (
    EmptyQuestion,
    Reranked,
    SearchMode,
    SearchResult,
    rerank_hits,
    retrieve,
    search,
)
from ytrag.store import ChunkStore, Hit, Source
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


class ScriptedReranker:
    """Replies to each call with the next item: an exception to raise, or None for real scores.

    Real scores give a text starting "c<i>" the score i, so the best chunk is the one hybrid
    ranked last.
    """

    def __init__(self, *replies: ProviderError | None) -> None:
        self._replies = list(replies)
        self.calls = 0

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        reply = self._replies[self.calls]
        self.calls += 1
        if reply is not None:
            raise reply
        return [float(text.split()[0].removeprefix("c")) for text in texts]


def hits(count: int) -> list[Hit]:
    """Hybrid order: c0 first, with falling hybrid scores."""
    return [Hit(VIDEO, i, i * 30.0, i * 30.0 + 30.0, f"c{i}", 1.0 / (i + 1)) for i in range(count)]


SERVER_ERROR = ProviderError("Jina: HTTP 503", status_code=503)
RATE_LIMIT = ProviderError("Jina: HTTP 429", status_code=429)
QUOTA_FINISHED = ProviderError("Jina: HTTP 402", status_code=402)
NETWORK = ProviderError("Jina: ConnectError")
CF_DOWN = ProviderError("Cloudflare: HTTP 500", status_code=500)


def rerank(jina: ScriptedReranker, cloudflare: ScriptedReranker, count: int = 20) -> Reranked:
    return rerank_hits("q", hits(count), jina=jina, cloudflare=cloudflare)


def test_jina_scores_reorder_and_keep_the_top_five() -> None:
    jina, cloudflare = ScriptedReranker(None), ScriptedReranker()

    result = rerank(jina, cloudflare)

    assert result.reranked_by == "jina"
    assert [hit.text for hit in result.hits] == ["c19", "c18", "c17", "c16", "c15"]
    assert [hit.score for hit in result.hits] == [19.0, 18.0, 17.0, 16.0, 15.0]
    assert [hit.start for hit in result.hits] == [570.0, 540.0, 510.0, 480.0, 450.0]
    assert (jina.calls, cloudflare.calls) == (1, 0)


@pytest.mark.parametrize("first_failure", [SERVER_ERROR, RATE_LIMIT, NETWORK])
def test_jina_failing_once_is_retried(first_failure: ProviderError) -> None:
    jina, cloudflare = ScriptedReranker(first_failure, None), ScriptedReranker()

    result = rerank(jina, cloudflare)

    assert result.reranked_by == "jina"
    assert (jina.calls, cloudflare.calls) == (2, 0)


@pytest.mark.parametrize("failure", [SERVER_ERROR, RATE_LIMIT, NETWORK])
def test_jina_failing_twice_falls_back_to_cloudflare(failure: ProviderError) -> None:
    jina, cloudflare = ScriptedReranker(failure, failure), ScriptedReranker(None)

    result = rerank(jina, cloudflare)

    assert result.reranked_by == "cloudflare"
    assert result.hits[0].text == "c19"
    assert (jina.calls, cloudflare.calls) == (2, 1)


@pytest.mark.parametrize("status", [401, 402, 403])
def test_finished_quota_or_bad_key_falls_back_without_a_retry(status: int) -> None:
    failure = ProviderError(f"Jina: HTTP {status}", status_code=status)
    jina, cloudflare = ScriptedReranker(failure), ScriptedReranker(None)

    result = rerank(jina, cloudflare)

    assert result.reranked_by == "cloudflare"
    assert (jina.calls, cloudflare.calls) == (1, 1)


def test_both_failing_keeps_the_hybrid_order_and_scores() -> None:
    jina, cloudflare = ScriptedReranker(SERVER_ERROR, SERVER_ERROR), ScriptedReranker(CF_DOWN)

    result = rerank(jina, cloudflare)

    assert result.reranked_by == "none"
    assert result.hits == hits(20)[:5]


def test_fewer_hits_than_five_are_all_kept() -> None:
    result = rerank(ScriptedReranker(None), ScriptedReranker(), count=3)
    assert [hit.text for hit in result.hits] == ["c2", "c1", "c0"]


def test_no_hits_calls_no_reranker() -> None:
    jina, cloudflare = ScriptedReranker(), ScriptedReranker()

    result = rerank_hits("q", [], jina=jina, cloudflare=cloudflare)

    assert result == Reranked([], "none")
    assert (jina.calls, cloudflare.calls) == (0, 0)


def test_equal_scores_keep_the_hybrid_order() -> None:
    class Flat:
        def rerank(self, question: str, texts: list[str]) -> list[float]:
            return [0.5] * len(texts)

    result = rerank_hits("q", hits(8), jina=Flat(), cloudflare=ScriptedReranker())
    assert [hit.text for hit in result.hits] == ["c0", "c1", "c2", "c3", "c4"]


def test_retrieve_reranks_hybrid_candidates_from_this_video_only(store: ChunkStore) -> None:
    index(store, VIDEO, [(f"c{i} array", NEAR) for i in range(30)])
    index(store, OTHER, [("c99 array", NEAR)])
    jina = ScriptedReranker(None)

    result = retrieve(
        VIDEO, "array", store=store, embedder=FakeEmbedder(), jina=jina, cloudflare=jina
    )

    assert result.reranked_by == "jina"
    assert len(result.hits) == 5
    assert {hit.video_id for hit in result.hits} == {VIDEO}
    assert all(hit.text != "c99 array" for hit in result.hits)
    assert result.question_vector == NEAR
    assert jina.calls == 1
