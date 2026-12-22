import pytest

from evals.metrics import (
    first_correct_rank,
    hit_at,
    overlaps,
    percentile,
    reciprocal_rank,
    summarize,
)

GOLD = [(100.0, 130.0)]


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ((90.0, 110.0), True),  # covers the gold start
        ((120.0, 150.0), True),  # covers the gold end
        ((105.0, 125.0), True),  # inside
        ((60.0, 200.0), True),  # around
        ((40.0, 100.0), False),  # ends exactly where gold starts
        ((130.0, 160.0), False),  # starts exactly where gold ends
        ((0.0, 50.0), False),
    ],
)
def test_overlaps(chunk: tuple[float, float], expected: bool) -> None:
    assert overlaps(chunk, GOLD) is expected


def test_overlaps_any_extra_range() -> None:
    assert overlaps((500.0, 560.0), [(100.0, 130.0), (540.0, 600.0)])
    assert not overlaps((500.0, 560.0), [])


def test_first_correct_rank_is_one_based() -> None:
    chunks = [(0.0, 60.0), (200.0, 260.0), (110.0, 170.0), (90.0, 120.0)]
    assert first_correct_rank(chunks, GOLD) == 3
    assert first_correct_rank(chunks[:2], GOLD) is None
    assert first_correct_rank([], GOLD) is None


def test_hit_at() -> None:
    assert hit_at(1, 1)
    assert hit_at(3, 3)
    assert not hit_at(4, 3)
    assert not hit_at(None, 5)


def test_reciprocal_rank_stops_at_the_cutoff() -> None:
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(10) == 0.1
    assert reciprocal_rank(11) == 0.0
    assert reciprocal_rank(None) == 0.0


def test_summarize_hand_worked() -> None:
    # Ranks 1, 2, 4, missing, 12: hit@1 = 1, hit@3 = 2, hit@5 = 3.
    # MRR@10 = (1 + 1/2 + 1/4 + 0 + 0) / 5 = 0.35.
    summary = summarize([1, 2, 4, None, 12])
    assert summary.count == 5
    assert summary.hits == {1: 1, 3: 2, 5: 3}
    assert summary.mrr == pytest.approx(0.35)


def test_summarize_empty() -> None:
    summary = summarize([])
    assert summary.count == 0
    assert summary.hits == {1: 0, 3: 0, 5: 0}
    assert summary.mrr == 0.0


def test_percentile_interpolates() -> None:
    values = [40.0, 10.0, 30.0, 20.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 0) == 10.0
    assert percentile(values, 100) == 50.0
    # Position (5 - 1) * 0.95 = 3.8: 40 + 0.8 * (50 - 40) = 48.
    assert percentile(values, 95) == pytest.approx(48.0)
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None
