"""Turn cited line numbers into time ranges, using only the stored transcript."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from ytrag.models import Line

MAX_GAP = 2  # cited lines at most this far apart belong to one moment
POINT_IF_UNDER_S = 10  # a shorter range is shown as a single time
LEAD_S = 5  # start this long before the chosen line, so its first words are not missed
WINDOW_S = 15  # cited lines that start this close together are judged as one place to start


@dataclass(frozen=True)
class Moment:
    start: int  # whole seconds
    end: int
    label: str


def clock(seconds: float) -> str:
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def cited_groups(cited: list[int], allowed: dict[int, Line]) -> list[list[int]]:
    """Valid cited line numbers, in order, split where the gap is over MAX_GAP."""
    groups: list[list[int]] = []
    for i in sorted({i for i in cited if i in allowed}):
        if groups and i - groups[-1][-1] <= MAX_GAP:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def start_windows(cited: Sequence[Line]) -> list[list[Line]]:
    """One window for each cited line: that line and the cited lines starting soon after it."""
    return [
        [line for line in cited if first.start <= line.start < first.start + WINDOW_S]
        for first in cited
    ]


def pick_start_line(
    windows: Sequence[Sequence[Line]], scores: Sequence[float], main_line: Line
) -> int:
    """The first line of the best window. Equal scores: nearest the main line, then the earlier."""

    def preference(scored: tuple[Sequence[Line], float]) -> tuple[float, float, float]:
        window, score = scored
        start = window[0].start
        return score, -abs(start - main_line.start), -start

    best, _ = max(zip(windows, scores, strict=True), key=preference)
    return best[0].idx


def _moment(group: list[int], allowed: dict[int, Line], start: int | None = None) -> Moment:
    """The group's time range, from its first line unless another start is given."""
    first, end = int(allowed[group[0]].start), int(allowed[group[-1]].end)
    start = first if start is None else start
    if end - first < POINT_IF_UNDER_S:
        return Moment(start, start, clock(start))
    return Moment(start, end, f"{clock(start)}–{clock(end)}")


def pick_main_line(
    cited: list[int],
    main_line: int | None,
    allowed: dict[int, Line],
    ranked_chunks: Sequence[Collection[int]],
) -> int | None:
    """The LLM's main line if it is a valid cited line, else one chosen by chunk rank.

    `allowed` holds only the lines sent to the LLM, so a made-up line number is never valid.
    `ranked_chunks` holds each chunk's line numbers, best chunk first. The fallback is the first
    line of the group that overlaps the highest-ranked chunk, then the larger group, then the
    earlier one. None means no cited line is valid.
    """
    groups = cited_groups(cited, allowed)
    if not groups:
        return None
    if any(main_line in group for group in groups):
        return main_line

    def preference(group: list[int]) -> tuple[int, int]:
        ranks = (rank for rank, chunk in enumerate(ranked_chunks) if any(i in chunk for i in group))
        return min(ranks, default=len(ranked_chunks)), -len(group)

    return min(groups, key=preference)[0]  # min() keeps the earliest of equal groups


def resolve_moments(
    cited: list[int], main_line: int, allowed: dict[int, Line], start_line: int | None = None
) -> tuple[Moment, tuple[Moment, ...]]:
    """The moment to play, and the other cited moments in video order.

    `start_line` comes from pick_start_line, and the moment starts just before it. Without one, the
    moment starts just before `main_line`, but not before its group. Needs no chunk ranking or
    scores, so a stored answer can be turned back into the same moments from line numbers alone.
    """
    chosen = main_line if start_line is None else start_line
    groups = cited_groups(cited, allowed)
    main = next((group for group in groups if chosen in group), None)
    if main is None:
        raise ValueError(f"Line {chosen} is not a valid cited line")
    earliest = int(allowed[main[0]].start) if start_line is None else 0
    start = max(earliest, int(allowed[chosen].start - LEAD_S))
    others = tuple(_moment(group, allowed) for group in groups if group is not main)
    return _moment(main, allowed, start), others
