"""Turn cited line numbers into time ranges, using only the stored transcript."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from ytrag.models import Line

MAX_GAP = 2  # cited lines at most this far apart belong to one moment
POINT_IF_UNDER_S = 10  # a shorter range is shown as a single time
LEAD_S = 5  # start this long before the main line, so its first words are not missed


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


def _moment(group: list[int], allowed: dict[int, Line], main_line: int | None = None) -> Moment:
    """The group's time range. With a main line in it, the range starts just before that line."""
    first, end = int(allowed[group[0]].start), int(allowed[group[-1]].end)
    start = first if main_line is None else max(first, int(allowed[main_line].start - LEAD_S))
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
    cited: list[int], main_line: int, allowed: dict[int, Line]
) -> tuple[Moment, tuple[Moment, ...]]:
    """The moment around `main_line`, and the other cited moments in video order.

    `main_line` comes from pick_main_line. Needs no chunk ranking, so a stored answer can be
    turned back into the same moments from its line numbers alone.
    """
    groups = cited_groups(cited, allowed)
    main = next((group for group in groups if main_line in group), None)
    if main is None:
        raise ValueError(f"Main line {main_line} is not a valid cited line")
    others = tuple(_moment(group, allowed) for group in groups if group is not main)
    return _moment(main, allowed, main_line), others
