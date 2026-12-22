"""Find the chunks of one video that best match a question: search, then rerank."""

from dataclasses import dataclass, replace
from typing import Literal, get_args

from ytrag.clients import ProviderError, Reranker
from ytrag.ingest import Embedder
from ytrag.store import ChunkStore, Hit
from ytrag.text import sparse_vector

SearchMode = Literal["dense", "sparse", "hybrid"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)
# Reranker and hybrid scores are on different scales, so a score only means something next to
# what gave it. Cloudflare reranking is not used here: it measured worse than no reranking.
RerankedBy = Literal["jina", "none"]
CANDIDATES = 20
KEEP = 5


class EmptyQuestion(ValueError):
    """The question has no text. The message is safe to show the user."""


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    question_vector: list[float]


@dataclass(frozen=True)
class Reranked:
    # Each hit's score is Jina's score, or the hybrid score when reranked_by is "none".
    hits: list[Hit]
    reranked_by: RerankedBy


def embed_question(question: str, embedder: Embedder) -> list[float]:
    if not question.strip():
        raise EmptyQuestion("The question is empty.")
    return embedder.embed([question])[0]


def search_with_vector(
    video_id: str,
    question: str,
    question_vector: list[float],
    mode: SearchMode,
    limit: int = CANDIDATES,
    *,
    store: ChunkStore,
) -> list[Hit]:
    indices, _ = sparse_vector(question)
    if mode == "dense" or (mode == "hybrid" and not indices):
        return store.search_dense(video_id, question_vector, limit)
    if mode == "sparse":
        return store.search_sparse(video_id, indices, limit) if indices else []
    return store.search_hybrid(video_id, question_vector, indices, limit)


def search(
    video_id: str,
    question: str,
    mode: SearchMode,
    limit: int = CANDIDATES,
    *,
    store: ChunkStore,
    embedder: Embedder,
) -> SearchResult:
    if mode not in SEARCH_MODES:
        raise ValueError(f"Unknown search mode {mode!r}; use one of {', '.join(SEARCH_MODES)}")
    vector = embed_question(question, embedder)
    hits = search_with_vector(video_id, question, vector, mode, limit, store=store)
    return SearchResult(hits, vector)


def _fails_again(exc: ProviderError) -> bool:
    """A 4xx other than 429, such as a bad key or a finished quota, fails the same on a retry."""
    code = exc.status_code
    return code is not None and 400 <= code < 500 and code != 429


def _jina_scores(question: str, texts: list[str], jina: Reranker) -> list[float] | None:
    for _ in range(2):
        try:
            return jina.rerank(question, texts)
        except ProviderError as exc:
            if _fails_again(exc):
                return None
    return None


def _by_score(hits: list[Hit], scores: list[float], keep: int) -> list[Hit]:
    rescored = [replace(hit, score=score) for hit, score in zip(hits, scores, strict=True)]
    # sorted() is stable, so equal scores keep the hybrid order.
    return sorted(rescored, key=lambda hit: hit.score, reverse=True)[:keep]


def rerank_hits(
    question: str,
    hits: list[Hit],
    keep: int = KEEP,
    *,
    jina: Reranker,
) -> Reranked:
    """Jina, tried twice; if it still fails, the hybrid order unchanged."""
    if not hits:
        return Reranked([], "none")
    scores = _jina_scores(question, [hit.text for hit in hits], jina)
    if scores is None:
        return Reranked(hits[:keep], "none")
    return Reranked(_by_score(hits, scores, keep), "jina")


def retrieve(
    video_id: str,
    question: str,
    question_vector: list[float],
    *,
    store: ChunkStore,
    jina: Reranker,
) -> Reranked:
    """Hybrid top 20, reranked, top 5. The caller embeds, as the cache needs the vector first."""
    hits = search_with_vector(video_id, question, question_vector, "hybrid", store=store)
    return rerank_hits(question, hits, jina=jina)
