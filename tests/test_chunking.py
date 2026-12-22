from ytrag.chunking import OVERLAP_SECONDS, TARGET_SECONDS, chunk_lines
from ytrag.models import Line


def even_lines(count: int, seconds: float = 4.0) -> list[Line]:
    return [Line(i, i * seconds, (i + 1) * seconds, f"line {i}") for i in range(count)]


def test_no_line_is_lost_and_none_is_split() -> None:
    lines = even_lines(200)
    chunks = chunk_lines(lines)
    seen = {line.idx for chunk in chunks for line in chunk.lines}
    assert seen == set(range(200))
    for chunk in chunks:
        assert all(line in lines for line in chunk.lines)


def test_chunks_are_about_the_target_length_and_overlap_about_ten_seconds() -> None:
    chunks = chunk_lines(even_lines(200))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.end - chunk.start <= TARGET_SECONDS
    for chunk in chunks[:-1]:
        assert chunk.end - chunk.start >= TARGET_SECONDS - 4.0
    for before, after in zip(chunks, chunks[1:], strict=False):
        overlap = before.end - after.start
        assert 0 < overlap <= OVERLAP_SECONDS


def test_chunks_are_numbered_and_move_forward() -> None:
    chunks = chunk_lines(even_lines(100))
    assert [c.idx for c in chunks] == list(range(len(chunks)))
    starts = [c.lines[0].idx for c in chunks]
    assert starts == sorted(set(starts))
    assert chunks[-1].lines[-1].idx == 99


def test_line_longer_than_target_is_its_own_chunk() -> None:
    lines = [Line(0, 0, 5, "a"), Line(1, 5, 90, "long"), Line(2, 90, 95, "b")]
    chunks = chunk_lines(lines)
    assert [[line.idx for line in c.lines] for c in chunks] == [[0], [1], [2]]


def test_long_pause_does_not_make_a_chunk_of_only_repeated_lines() -> None:
    t = TARGET_SECONDS
    lines = [Line(0, 0, 5, "a"), Line(1, t - 10, t - 2, "b"), Line(2, t + 140, t + 145, "c")]
    chunks = chunk_lines(lines)
    assert [[line.idx for line in c.lines] for c in chunks] == [[0, 1], [2]]


def test_chunk_text_joins_lines_and_empty_input_gives_no_chunks() -> None:
    chunk = chunk_lines([Line(0, 0, 2, "hello"), Line(1, 2, 4, "world")])[0]
    assert chunk.text == "hello world"
    assert (chunk.start, chunk.end) == (0, 4)
    assert chunk_lines([]) == []
