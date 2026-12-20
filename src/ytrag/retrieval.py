"""Find the chunks of one video that best match a question: search, then rerank."""

from dataclasses import dataclass, replace
from typing import Literal, get_args

from ytrag.clients import ProviderError, Reranker
from ytrag.ingest import Embedder
from ytrag.store import ChunkStore, Hit
from ytrag.text import sparse_vector

SearchMode = Literal["dense", "sparse", "hybrid"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)
# Jina and Cloudflare score on different scales, so a score only means something next to
# the name of the model that gave it.
RerankedBy = Literal["jina", "cloudflare", "none"]
CANDIDATES = 20
KEEP = 5


class EmptyQuestion(ValueError):
    """The question has no text. The message is safe to show the user."""


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    # Kept so the semantic cache can reuse it without a second embedding call.
    question_vector: list[float]


@dataclass(frozen=True)
class Reranked:
    # Each hit's score is the reranker's score, or the hybrid score when reranked_by is "none".
    hits: list[Hit]
    reranked_by: RerankedBy


@dataclass(frozen=True)
class Retrieved:
    hits: list[Hit]
    reranked_by: RerankedBy
    question_vector: list[float]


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
    if not question.strip():
        raise EmptyQuestion("The question is empty.")
    dense = embedder.embed([question])[0]
    indices, _ = sparse_vector(question)
    if mode == "dense" or (mode == "hybrid" and not indices):
        hits = store.search_dense(video_id, dense, limit)
    elif mode == "sparse":
        hits = store.search_sparse(video_id, indices, limit) if indices else []
    else:
        hits = store.search_hybrid(video_id, dense, indices, limit)
    return SearchResult(hits, dense)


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


def _cloudflare_scores(question: str, texts: list[str], cloudflare: Reranker) -> list[float] | None:
    try:
        return cloudflare.rerank(question, texts)
    except ProviderError:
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
    cloudflare: Reranker,
) -> Reranked:
    """Jina, tried twice; then Cloudflare; then the hybrid order unchanged."""
    if not hits:
        return Reranked([], "none")
    texts = [hit.text for hit in hits]
    scores = _jina_scores(question, texts, jina)
    if scores is not None:
        return Reranked(_by_score(hits, scores, keep), "jina")
    scores = _cloudflare_scores(question, texts, cloudflare)
    if scores is not None:
        return Reranked(_by_score(hits, scores, keep), "cloudflare")
    return Reranked(hits[:keep], "none")


def retrieve(
    video_id: str,
    question: str,
    *,
    store: ChunkStore,
    embedder: Embedder,
    jina: Reranker,
    cloudflare: Reranker,
) -> Retrieved:
    """Hybrid top 20, reranked, top 5."""
    found = search(video_id, question, "hybrid", CANDIDATES, store=store, embedder=embedder)
    reranked = rerank_hits(question, found.hits, jina=jina, cloudflare=cloudflare)
    return Retrieved(reranked.hits, reranked.reranked_by, found.question_vector)
