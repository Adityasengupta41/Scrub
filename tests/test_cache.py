import json
import math
from collections.abc import Iterator
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from ytrag.answer import Answer, not_covered
from ytrag.cache import CACHE_THRESHOLD, COLLECTION, AnswerCache, CacheKey, Lookup
from ytrag.cli import Asked, answer_with_cache
from ytrag.clients import EMBED_DIM, ProviderError
from ytrag.models import Chunk, Line, VideoInfo
from ytrag.store import ChunkStore, Source
from ytrag.text import sparse_vector
from ytrag.timestamps import resolve_moments

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
KEY = CacheKey(VIDEO, "en", index_version=3, prompt_version=1, caption_language="hi")
QUESTION = "What is binary search?"
REWORDED = "What does binary search mean?"
LINES = {i: Line(i, i * 7.25, (i + 1) * 7.25, f"line {i}") for i in range(300)}


def at_similarity(similarity: float) -> list[float]:
    """A unit vector whose cosine similarity with at_similarity(1.0) is `similarity`."""
    return [similarity, math.sqrt(1 - similarity**2), *[0.0] * (EMBED_DIM - 2)]


VECTOR = at_similarity(1.0)


def index(store: ChunkStore, video_id: str, lines: dict[int, Line]) -> None:
    """Store the lines twenty to a chunk, all with the same dense vector."""
    ordered = list(lines.values())
    chunks = [Chunk(n, tuple(ordered[i : i + 20])) for n, i in enumerate(range(0, len(lines), 20))]
    source = Source(VideoInfo(video_id, "Title", None), "hi", "automatic")
    store.add_chunks(
        source, chunks, [VECTOR] * len(chunks), [sparse_vector(c.text) for c in chunks], 3
    )


def covered(cited: tuple[int, ...] = (50, 51, 200), main_line: int = 50) -> Answer:
    moment, also_at = resolve_moments(list(cited), main_line, LINES)
    evidence = tuple(LINES[i] for i in cited)
    return Answer(True, "It halves the array.", "en", moment, evidence, main_line, also_at)


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    qdrant = QdrantClient(location=":memory:")
    yield qdrant
    qdrant.close()


@pytest.fixture
def store(client: QdrantClient) -> ChunkStore:
    chunk_store = ChunkStore(client)
    chunk_store.ensure_collection()
    index(chunk_store, VIDEO, LINES)
    return chunk_store


@pytest.fixture
def cache(client: QdrantClient, store: ChunkStore) -> AnswerCache:
    answer_cache = AnswerCache(client, store)
    answer_cache.ensure_collection()
    return answer_cache


def lookup(cache: AnswerCache, key: CacheKey, question: str, vector: list[float]) -> Lookup:
    """Both steps, in the order the app runs them."""
    return cache.find_exact(key, question) or cache.find_similar(key, question, vector)


def test_an_empty_cache_is_a_miss_without_a_similarity(cache: AnswerCache) -> None:
    found = lookup(cache, KEY, QUESTION, VECTOR)
    assert (found.status, found.similarity, found.answer) == ("miss", None, None)


def test_the_same_question_is_an_exact_hit_with_the_same_answer(cache: AnswerCache) -> None:
    assert cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    # A far vector shows that the match came from the text.
    found = lookup(cache, KEY, "  what is BINARY search ", at_similarity(0.1))
    assert (found.status, found.similarity) == ("exact", 1.0)
    assert found.answer == covered()


def test_a_reworded_question_is_a_semantic_hit(cache: AnswerCache) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    found = lookup(cache, KEY, REWORDED, at_similarity(CACHE_THRESHOLD + 0.01))
    assert found.status == "semantic"
    assert found.similarity == pytest.approx(CACHE_THRESHOLD + 0.01, abs=1e-4)
    assert found.answer == covered()


def test_below_the_threshold_is_a_miss_that_reports_the_similarity(cache: AnswerCache) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    found = lookup(cache, KEY, REWORDED, at_similarity(CACHE_THRESHOLD - 0.01))
    assert (found.status, found.answer) == ("miss", None)
    assert found.similarity == pytest.approx(CACHE_THRESHOLD - 0.01, abs=1e-4)


@pytest.mark.parametrize(
    "change",
    [
        {"video_id": OTHER},
        {"language": "hinglish"},
        {"index_version": 4},
        {"prompt_version": 2},
        {"caption_language": "en"},
    ],
)
@pytest.mark.parametrize("question", [QUESTION, REWORDED])
def test_no_hit_when_any_part_of_the_key_differs(
    cache: AnswerCache, store: ChunkStore, change: dict[str, object], question: str
) -> None:
    index(store, OTHER, LINES)
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    assert lookup(cache, KEY, question, VECTOR).status != "miss"
    assert lookup(cache, replace(KEY, **change), question, VECTOR).status == "miss"


def test_the_guard_rejects_a_near_identical_question(cache: AnswerCache) -> None:
    cache.save(KEY, "Best case of binary search", VECTOR, covered(), "jina")
    found = lookup(cache, KEY, "Worst case of binary search", at_similarity(0.99))
    assert (found.status, found.answer) == ("miss", None)


def test_a_match_behind_a_rejected_one_is_still_found(cache: AnswerCache) -> None:
    cache.save(KEY, "Worst case of binary search", VECTOR, covered((10,), 10), "jina")
    cache.save(KEY, "Best case of binary search", at_similarity(0.95), covered(), "jina")
    found = lookup(cache, KEY, "Best case for binary search", VECTOR)
    assert found.status == "semantic"
    assert found.answer == covered()


def test_not_covered_is_cached(cache: AnswerCache) -> None:
    assert cache.save(KEY, QUESTION, VECTOR, not_covered("en"), "jina")
    found = lookup(cache, KEY, QUESTION, VECTOR)
    assert found.status == "exact"
    assert found.answer == not_covered("en")


def test_an_answer_without_jina_reranking_is_not_stored(
    cache: AnswerCache, client: QdrantClient
) -> None:
    assert not cache.save(KEY, QUESTION, VECTOR, covered(), "none")
    assert client.count(COLLECTION).count == 0


def test_a_summary_in_the_wrong_script_is_not_stored(
    cache: AnswerCache, client: QdrantClient
) -> None:
    wrong = replace(covered(), summary="बाइनरी सर्च")
    assert not cache.save(KEY, QUESTION, VECTOR, wrong, "jina")
    assert client.count(COLLECTION).count == 0


def test_no_time_is_stored(cache: AnswerCache, client: QdrantClient) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    payload = client.scroll(COLLECTION)[0][0].payload
    assert payload is not None
    assert set(payload) == {
        "video_id",
        "language",
        "index_version",
        "prompt_version",
        "caption_language",
        "question",
        "covered",
        "summary",
        "evidence_lines",
        "main_line",
    }
    assert payload["evidence_lines"] == [50, 51, 200]


def test_a_hit_takes_its_times_from_the_transcript_stored_now(
    cache: AnswerCache, store: ChunkStore
) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    later = {i: Line(i, line.start + 100, line.end + 100, line.text) for i, line in LINES.items()}
    index(store, VIDEO, later)
    answer = lookup(cache, KEY, QUESTION, VECTOR).answer
    assert answer is not None and answer.moment is not None
    assert (answer.moment.start, answer.moment.end) == (462, 477)
    assert [moment.start for moment in answer.also_at] == [1550]


def test_a_cited_line_that_is_gone_makes_it_a_miss(cache: AnswerCache, store: ChunkStore) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    store.delete_video(VIDEO)
    index(store, VIDEO, {i: LINES[i] for i in range(100)})
    assert lookup(cache, KEY, QUESTION, VECTOR).answer is None


def test_store_lines_reads_every_page(store: ChunkStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ytrag.store.SCROLL_PAGE", 7)
    assert store.lines(VIDEO) == LINES
    assert store.lines(OTHER) == {}


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [VECTOR for _ in texts]


class FakeJina:
    def __init__(self, fails: bool = False) -> None:
        self._fails = fails

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        if self._fails:
            raise ProviderError("Jina: HTTP 402", status_code=402)
        # Best first: the first chunk, so its line 3 is always in the prompt.
        return [1.0 if text.startswith("line 0 ") else 0.0 for text in texts]


class FakeLLM:
    def __init__(self, error: ProviderError | None = None) -> None:
        self._error = error
        self.calls = 0

    def complete_json(self, system: str, user: str, schema: dict[str, object]) -> str:
        self.calls += 1
        if self._error is not None:
            raise self._error
        reply = {"covered": True, "summary": "It halves.", "evidence_lines": [3], "main_line": 3}
        return json.dumps(reply)


def ask(
    cache: AnswerCache,
    store: ChunkStore,
    llm: FakeLLM,
    question: str,
    jina_fails: bool = False,
    embedder: FakeEmbedder | None = None,
) -> Asked:
    return answer_with_cache(
        question,
        KEY,
        cache=cache,
        store=store,
        embedder=embedder or FakeEmbedder(),
        jina=FakeJina(jina_fails),
        llm=llm,
    )


def test_only_the_first_ask_calls_the_llm(cache: AnswerCache, store: ChunkStore) -> None:
    llm = FakeLLM()
    results = [ask(cache, store, llm, q) for q in (QUESTION, QUESTION, REWORDED)]
    assert [result.cache.status for result in results] == ["miss", "exact", "semantic"]
    assert results[0].answer.covered
    assert results[0].answer == results[1].answer == results[2].answer
    assert llm.calls == 1


def test_an_exact_hit_does_not_embed_the_question(cache: AnswerCache, store: ChunkStore) -> None:
    embedder = FakeEmbedder()
    calls = []
    for question in (QUESTION, QUESTION, REWORDED):
        ask(cache, store, FakeLLM(), question, embedder=embedder)
        calls.append(embedder.calls)
    assert calls == [1, 1, 2]


def test_an_llm_error_is_raised_and_not_stored(
    cache: AnswerCache, store: ChunkStore, client: QdrantClient
) -> None:
    with pytest.raises(ProviderError):
        ask(cache, store, FakeLLM(ProviderError("Groq: HTTP 429", 429)), QUESTION)
    assert client.count(COLLECTION).count == 0


def test_asking_while_jina_is_down_answers_but_stores_nothing(
    cache: AnswerCache, store: ChunkStore, client: QdrantClient
) -> None:
    result = ask(cache, store, FakeLLM(), "line 3", jina_fails=True)
    assert result.reranked_by == "none"
    assert client.count(COLLECTION).count == 0
