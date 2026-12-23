import math
from collections.abc import Iterator
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from ytrag.answer import Answer, not_covered
from ytrag.cache import CACHE_THRESHOLD, COLLECTION, AnswerCache, CacheKey, Lookup
from ytrag.clients import EMBED_DIM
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


def covered(
    cited: tuple[int, ...] = (50, 51, 200), main_line: int = 50, start_line: int | None = None
) -> Answer:
    moment, also_at = resolve_moments(list(cited), main_line, LINES, start_line)
    evidence = tuple(LINES[i] for i in cited)
    return Answer(
        True,
        "It halves the array.",
        "en",
        moment,
        evidence,
        main_line,
        also_at,
        start_line=start_line,
    )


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
        "evidence_texts",
        "main_line",
        "start_line",
    }
    assert payload["evidence_lines"] == [50, 51, 200]
    assert payload["evidence_texts"] == ["line 50", "line 51", "line 200"]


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


def test_a_hit_starts_at_the_stored_start_line_with_todays_times(
    cache: AnswerCache, client: QdrantClient, store: ChunkStore
) -> None:
    saved = covered(start_line=200)
    cache.save(KEY, QUESTION, VECTOR, saved, "jina")
    payload = client.scroll(COLLECTION)[0][0].payload
    assert payload is not None and payload["start_line"] == 200
    assert lookup(cache, KEY, QUESTION, VECTOR).answer == saved
    later = {i: Line(i, line.start + 100, line.end + 100, line.text) for i, line in LINES.items()}
    index(store, VIDEO, later)
    answer = lookup(cache, KEY, QUESTION, VECTOR).answer
    assert answer is not None and answer.moment is not None
    assert answer.moment.start == 1545  # line 200 now starts at 1550
    assert [moment.start for moment in answer.also_at] == [462]


def test_an_answer_stored_before_start_lines_uses_the_main_line(
    cache: AnswerCache, client: QdrantClient
) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    point = client.scroll(COLLECTION)[0][0]
    client.delete_payload(COLLECTION, keys=["start_line"], points=[point.id])
    assert lookup(cache, KEY, QUESTION, VECTOR).answer == covered()


def test_a_cited_line_that_is_gone_makes_it_a_miss(cache: AnswerCache, store: ChunkStore) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    store.delete_video(VIDEO)
    index(store, VIDEO, {i: LINES[i] for i in range(100)})
    assert lookup(cache, KEY, QUESTION, VECTOR).answer is None


def test_store_lines_reads_every_page(store: ChunkStore, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ytrag.store.SCROLL_PAGE", 7)
    assert store.lines(VIDEO) == LINES
    assert store.lines(OTHER) == {}


def test_hits_read_the_line_times_from_qdrant_once(
    cache: AnswerCache, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    asked_for: list[object] = []
    real = client.scroll

    def counted(*args: object, **kwargs: object) -> object:
        asked_for.append(kwargs["with_payload"])
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(client, "scroll", counted)
    answers = [lookup(cache, KEY, question, VECTOR).answer for question in (QUESTION, REWORDED)]
    assert answers == [covered(), covered()]
    assert asked_for == [["lines[].idx", "lines[].start", "lines[].end"]]  # never the text


def test_times_of_a_transcript_replaced_by_another_process_are_not_used(
    cache: AnswerCache, client: QdrantClient
) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    assert lookup(cache, KEY, QUESTION, VECTOR).answer == covered()
    later = {i: Line(i, line.start + 100, line.end + 100, line.text) for i, line in LINES.items()}
    index(ChunkStore(client), VIDEO, later)  # another store, as in `ytrag add` on a laptop
    english = replace(KEY, caption_language="en")
    cache.save(english, QUESTION, VECTOR, covered(), "jina")
    answer = lookup(cache, english, QUESTION, VECTOR).answer
    assert answer is not None and answer.moment is not None
    assert answer.moment.start == 462


def test_an_answer_stored_without_the_text_of_its_lines_is_a_miss(
    cache: AnswerCache, client: QdrantClient
) -> None:
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")
    point = client.scroll(COLLECTION)[0][0]
    client.delete_payload(COLLECTION, keys=["evidence_texts"], points=[point.id])
    assert lookup(cache, KEY, QUESTION, VECTOR).answer is None
    cache.save(KEY, QUESTION, VECTOR, covered(), "jina")  # as the app does after a miss
    assert lookup(cache, KEY, QUESTION, VECTOR).answer == covered()
