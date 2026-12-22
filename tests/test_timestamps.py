from collections.abc import Collection, Sequence

import pytest

from ytrag.models import Line
from ytrag.timestamps import (
    Moment,
    pick_main_line,
    pick_start_line,
    resolve_moments,
    start_windows,
)


def lines(first: int, last: int, seconds: float = 5.0) -> dict[int, Line]:
    return {i: Line(i, i * seconds, (i + 1) * seconds, f"t{i}") for i in range(first, last + 1)}


def fallback(
    cited: list[int], allowed: dict[int, Line], chunks: Sequence[Collection[int]]
) -> int | None:
    return pick_main_line(cited, None, allowed, chunks)


@pytest.mark.parametrize("cited", [[], [99], [-1, 0, 500]])
@pytest.mark.parametrize("main_line", [None, 12, 99])
def test_no_valid_cited_line_gives_no_main_line(cited: list[int], main_line: int | None) -> None:
    assert pick_main_line(cited, main_line, lines(10, 20), [range(10, 21)]) is None


def test_a_cited_main_line_beats_rank_and_size() -> None:
    chunks = [range(30, 40), range(0, 10)]
    assert pick_main_line([1, 30, 31, 32], 1, lines(0, 50), chunks) == 1


@pytest.mark.parametrize("main_line", [None, -1, 5, 999])
def test_an_uncited_or_made_up_main_line_is_replaced(main_line: int | None) -> None:
    chunks = [range(30, 40), range(0, 10)]
    assert pick_main_line([1, 2, 3, 30, 999], main_line, lines(0, 50), chunks) == 30


def test_fallback_group_counts_the_best_of_the_chunks_it_overlaps() -> None:
    # Lines 9-11 reach into the first chunk by one line; 20-24 are only in the second.
    chunks = [range(5, 10), range(10, 25)]
    assert fallback([9, 10, 11, 20, 21, 22, 23, 24], lines(0, 30), chunks) == 9


def test_fallback_tie_in_one_chunk_goes_to_the_larger_group() -> None:
    assert fallback([1, 20, 21, 23], lines(0, 30), [range(0, 30)]) == 20


def test_fallback_full_tie_goes_to_the_earlier_group() -> None:
    assert fallback([14, 15, 10, 11], lines(10, 20), [range(10, 21)]) == 10


def test_fallback_ignores_duplicates() -> None:
    # Counting duplicates would make the [18] group the larger one.
    assert fallback([18, 18, 18, 18, 12, 11, 10], lines(10, 20), [range(10, 21)]) == 10


def test_moment_is_the_group_around_the_main_line_and_others_are_in_video_order() -> None:
    moment, others = resolve_moments([40, 21, 20, 23, 1, 999], 21, lines(0, 50))
    assert moment == Moment(100, 120, "1:40–2:00")
    assert others == (Moment(5, 5, "0:05"), Moment(200, 200, "3:20"))


@pytest.mark.parametrize(
    ("main_line", "expected"),
    [
        (10, Moment(100, 160, "1:40–2:40")),  # never before the group
        (12, Moment(115, 160, "1:55–2:40")),  # line 12 starts at 120
        (15, Moment(145, 160, "2:25–2:40")),
    ],
)
def test_a_moment_starts_5_seconds_before_the_main_line(main_line: int, expected: Moment) -> None:
    moment, _ = resolve_moments(list(range(10, 16)), main_line, lines(0, 20, seconds=10.0))
    assert moment == expected


def test_a_short_group_stays_a_single_time_with_a_later_main_line() -> None:
    moment, _ = resolve_moments([10, 11, 12], 12, lines(0, 20, seconds=3.0))
    assert moment == Moment(31, 31, "0:31")


def test_a_gap_over_the_limit_splits() -> None:
    # A gap of 2 stays together (10, 12); a gap of 3 splits (12, 15).
    moment, others = resolve_moments([10, 12, 15], 10, lines(10, 20))
    assert moment == Moment(50, 65, "0:50–1:05")
    assert others == (Moment(75, 75, "1:15"),)


def test_a_main_line_that_is_not_cited_is_refused() -> None:
    with pytest.raises(ValueError, match="12"):
        resolve_moments([10], 12, lines(10, 20))


def test_a_window_holds_the_cited_lines_that_start_within_15_seconds() -> None:
    cited = [Line(i, start, start + 4, "") for i, start in enumerate([0.0, 14.9, 15.0, 40.0])]
    windows = start_windows(cited)
    assert [[line.idx for line in window] for window in windows] == [[0, 1], [1, 2], [2], [3]]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ([0.1, 0.2, 0.9], 30),  # the best score, however far away
        ([0.9, 0.1, 0.9], 10),  # equal: line 10 is nearer to the main line, 12, than line 30
        ([0.5, 0.5, 0.5], 12),
    ],
)
def test_the_start_line_is_the_first_line_of_the_best_window(
    scores: list[float], expected: int
) -> None:
    allowed = lines(0, 40)
    windows = start_windows([allowed[i] for i in (10, 12, 30)])
    assert pick_start_line(windows, scores, allowed[12]) == expected


def test_windows_equally_near_the_main_line_give_the_earlier_one() -> None:
    allowed = lines(0, 40)
    windows = start_windows([allowed[i] for i in (10, 20, 30)])
    assert pick_start_line(windows, [0.9, 0.1, 0.9], allowed[20]) == 10


def test_a_start_line_moves_the_moment_to_its_group() -> None:
    moment, others = resolve_moments([10, 11, 12, 30, 31, 32], 10, lines(0, 40), start_line=30)
    assert moment == Moment(145, 165, "2:25–2:45")  # line 30 starts at 150
    assert others == (Moment(50, 65, "0:50–1:05"),)


def test_a_start_line_never_gives_a_time_before_the_video() -> None:
    moment, _ = resolve_moments([0, 1, 2], 1, lines(0, 5), start_line=0)
    assert moment == Moment(0, 15, "0:00–0:15")


def test_a_start_line_that_is_not_cited_is_refused() -> None:
    with pytest.raises(ValueError, match="12"):
        resolve_moments([10], 10, lines(10, 20), start_line=12)


def test_video_longer_than_an_hour_shows_hours() -> None:
    moment, _ = resolve_moments([719, 720, 721], 720, lines(700, 730))
    assert moment == Moment(3595, 3610, "59:55–1:00:10")


# "sliding window pattern ko kaise pehchante hain?" with its real citations and chunk ranking.
# Times inside each block are approximate; its first and last lines are real.
SPANS = {56: (127, 130), 57: (130, 133), 118: (277, 279), 128: (305, 307)}
SPANS |= {i: (277 + 3 * (i - 118), 280 + 3 * (i - 118)) for i in range(119, 128)}
SPANS |= {241: (565, 567), 242: (567, 570), 243: (570, 572), 244: (572, 575)}
RANKED = [range(103, 123), range(319, 338), range(238, 257), range(120, 138), range(46, 64)]


@pytest.mark.parametrize(
    ("main_line", "label", "others"),
    [
        (56, "2:07", ["4:37–5:07", "9:25–9:35"]),
        # Without a main line, the best-ranked chunk (lines 103-122) decides.
        (None, "4:37–5:07", ["2:07", "9:25–9:35"]),
    ],
)
def test_checkpoint_hinglish_question(main_line: int | None, label: str, others: list[str]) -> None:
    allowed = {i: Line(i, float(start), float(end), "") for i, (start, end) in SPANS.items()}
    chosen = pick_main_line(list(SPANS), main_line, allowed, RANKED)
    assert chosen is not None
    moment, also_at = resolve_moments(list(SPANS), chosen, allowed)
    assert moment.label == label
    assert [other.label for other in also_at] == others
