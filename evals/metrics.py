"""Retrieval metrics: is a correct chunk near the top, and how fast was the answer."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

Span = tuple[float, float]
HIT_CUTOFFS = (1, 3, 5)
MRR_CUTOFF = 10


def overlaps(chunk: Span, gold: Sequence[Span]) -> bool:
    """True if the chunk shares some time with any gold range. Touching ends do not count."""
    start, end = chunk
    return any(start < gold_end and end > gold_start for gold_start, gold_end in gold)


def first_correct_rank(chunks: Sequence[Span], gold: Sequence[Span]) -> int | None:
    """1-based rank of the first chunk that overlaps the gold ranges, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if overlaps(chunk, gold):
            return rank
    return None


def hit_at(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None, cutoff: int = MRR_CUTOFF) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear interpolation between the closest ranks; None when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass(frozen=True)
class Summary:
    count: int
    hits: dict[int, int]  # k -> questions with a correct chunk in the top k
    mrr: float


def summarize(ranks: Sequence[int | None]) -> Summary:
    hits = {k: sum(hit_at(rank, k) for rank in ranks) for k in HIT_CUTOFFS}
    mrr = sum(reciprocal_rank(rank) for rank in ranks) / len(ranks) if ranks else 0.0
    return Summary(len(ranks), hits, mrr)
