import json
from pathlib import Path

import pytest

from evals.run_cache import (
    PAIR_SETS,
    Pair,
    Row,
    ScoredPair,
    best_threshold,
    cosine,
    load_pairs,
    render,
    threshold_table,
)
from evals.run_retrieval import EvalStopped
from ytrag.cache import CACHE_THRESHOLD

GOOD = {"id": "x", "a": "What is a loop?", "b": "What does loop mean?", "same": True}


def write(path: Path, *rows: dict) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def scored(same: bool, similarity: float, guard_passes: bool = True) -> ScoredPair:
    return ScoredPair(Pair("x", "a", "b", same), similarity, guard_passes)


def test_unchecked_labels_are_refused(tmp_path: Path) -> None:
    rows = [{**GOOD, "human_checked": True}, {**GOOD, "id": "y", "human_checked": False}]
    with pytest.raises(EvalStopped, match="not checked by a person yet: y"):
        load_pairs(write(tmp_path / "pairs.jsonl", *rows))


def test_checked_pairs_load(tmp_path: Path) -> None:
    path = write(tmp_path / "pairs.jsonl", {**GOOD, "human_checked": True})
    assert load_pairs(path) == [Pair("x", GOOD["a"], GOOD["b"], True)]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"same": "yes"}, "needs a, b and same"),
        ({"b": "loop kya hai"}, "two languages"),
        ({"b": "what is a LOOP"}, "exact match"),
    ],
)
def test_pairs_that_cannot_test_the_threshold_are_refused(
    tmp_path: Path, change: dict, message: str
) -> None:
    path = write(tmp_path / "pairs.jsonl", {**GOOD, "human_checked": True, **change})
    with pytest.raises(EvalStopped, match=message):
        load_pairs(path)


@pytest.mark.parametrize(("name", "counts"), [("main", (15, 15)), ("unlisted", (0, 11))])
def test_the_project_pairs_are_valid_once_checked(
    tmp_path: Path, name: str, counts: tuple[int, int]
) -> None:
    rows = [json.loads(line) for line in PAIR_SETS[name].read_text(encoding="utf-8").splitlines()]
    pairs = load_pairs(write(tmp_path / "p.jsonl", *({**r, "human_checked": True} for r in rows)))
    assert (sum(p.same for p in pairs), sum(not p.same for p in pairs)) == counts


def test_table_counts_hits_and_the_lowest_safe_threshold_wins() -> None:
    pairs = [
        scored(True, 0.95),
        scored(True, 0.85),
        scored(False, 0.90),
        scored(False, 0.97, guard_passes=False),
    ]
    rows = {row.threshold: row for row in threshold_table(pairs)}
    assert (min(rows), max(rows), len(rows)) == (0.80, 0.98, 19)
    assert rows[0.80] == Row(0.80, correct=2, wrong=1, wrong_without_guard=2)
    assert rows[0.90].wrong == 1
    assert rows[0.91] == Row(0.91, correct=1, wrong=0, wrong_without_guard=1)
    assert best_threshold(list(rows.values())) == 0.91


def test_no_safe_threshold_gives_none() -> None:
    assert best_threshold(threshold_table([scored(False, 0.99)])) is None


def test_the_report_names_wrong_hits_at_the_threshold_in_use() -> None:
    wrong = ScoredPair(Pair("bad", "a", "b", False), CACHE_THRESHOLD, True)
    pairs = [wrong, scored(True, 0.99), scored(False, CACHE_THRESHOLD - 0.01)]
    report = render(pairs, threshold_table(pairs))
    assert report.endswith(f"Wrong hits at {CACHE_THRESHOLD:.2f}: bad ({CACHE_THRESHOLD:.3f})")


def test_cosine() -> None:
    assert cosine([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
