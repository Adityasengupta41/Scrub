"""Find the chunks of one video that best match a question: dense, sparse or hybrid search."""

from dataclasses import dataclass
from typing import Literal, get_args

from ytrag.ingest import Embedder
from ytrag.store import ChunkStore, Hit
from ytrag.text import sparse_vector

SearchMode = Literal["dense", "sparse", "hybrid"]
SEARCH_MODES: tuple[str, ...] = get_args(SearchMode)


class EmptyQuestion(ValueError):
    """The question has no text. The message is safe to show the user."""


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    # Kept so the semantic cache can reuse it without a second embedding call.
    question_vector: list[float]


def search(
    video_id: str,
    question: str,
    mode: SearchMode,
    limit: int = 20,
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
