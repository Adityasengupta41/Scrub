"""Group transcript lines into overlapping chunks of about 45 seconds."""

from collections.abc import Sequence

from ytrag.models import Chunk, Line

# 45 s beat 60 s and 90 s in evals/EXPERIMENTS.md.
TARGET_SECONDS = 45.0
OVERLAP_SECONDS = 10.0


def _last_line_within(lines: Sequence[Line], first: int) -> int:
    """Index of the last line that keeps the chunk from lines[first] within TARGET_SECONDS.

    Always at least `first`, so a single line longer than the target is a chunk of its own.
    """
    last = first
    limit = lines[first].start + TARGET_SECONDS
    while last + 1 < len(lines) and lines[last + 1].end <= limit:
        last += 1
    return last


def _next_first_line(lines: Sequence[Line], first: int, last: int) -> int:
    """Start the next chunk at the lines that began in the last OVERLAP_SECONDS of this one.

    Never returns `first` or earlier, so chunking always moves forward. Skips the overlap when
    the next new line would not fit beside it (a long pause), since that chunk would only
    repeat the end of this one.
    """
    overlap_from = lines[last].end - OVERLAP_SECONDS
    following = last + 1
    while following - 1 > first and lines[following - 1].start >= overlap_from:
        following -= 1
    if lines[last + 1].end > lines[following].start + TARGET_SECONDS:
        return last + 1
    return following


def chunk_lines(lines: Sequence[Line]) -> list[Chunk]:
    ordered = sorted(lines, key=lambda line: line.idx)
    chunks: list[Chunk] = []
    first = 0
    while first < len(ordered):
        last = _last_line_within(ordered, first)
        chunks.append(Chunk(idx=len(chunks), lines=tuple(ordered[first : last + 1])))
        if last == len(ordered) - 1:
            break
        first = _next_first_line(ordered, first, last)
    return chunks
