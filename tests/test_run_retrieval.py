import json
from pathlib import Path

import httpx
import pytest

from evals.run_retrieval import (
    ROMAN_ON_HINDI,
    CachedReranker,
    EvalStopped,
    GoldQuestion,
    JsonCache,
    PacedJina,
    QuestionResult,
    TimedScores,
    TokenPacer,
    groups_of,
    load_golden,
    mean_or_none,
    parse_args,
    reorder,
    retry_rate_limits,
)
from ytrag.clients import JinaReranker, ProviderError
from ytrag.store import Hit


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_pacer_lets_calls_through_while_under_budget() -> None:
    clock = FakeClock()
    pacer = TokenPacer(100, 60.0, clock=clock, sleep=clock.sleep)
    for _ in range(3):
        pacer.wait_for_room()
        pacer.record(30)
    assert clock.sleeps == []


def test_pacer_waits_until_the_oldest_call_leaves_the_window() -> None:
    clock = FakeClock()
    pacer = TokenPacer(100, 60.0, clock=clock, sleep=clock.sleep)
    pacer.record(40)  # at t=0
    clock.now = 10.0
    pacer.record(40)  # at t=10; 80 used, next call expected to be 40
    clock.now = 20.0

    pacer.wait_for_room()

    assert clock.sleeps == [40.0]  # the t=0 call leaves the window at t=60
    assert clock.now == 60.0


def test_pacer_never_waits_forever_on_one_call_over_budget() -> None:
    clock = FakeClock()
    pacer = TokenPacer(100, 60.0, clock=clock, sleep=clock.sleep)
    pacer.record(500)

    pacer.wait_for_room()

    assert clock.now == 60.0


def jina_with(*replies: httpx.Response) -> JinaReranker:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        return queue.pop(0)

    return JinaReranker(
        "key", "jina-reranker-v3.5", httpx.Client(transport=httpx.MockTransport(handler))
    )


OK_REPLY = httpx.Response(
    200,
    json={"usage": {"total_tokens": 50}, "results": [{"index": 0, "relevance_score": 0.4}]},
)


def test_jina_waits_and_retries_a_rate_limit() -> None:
    clock = FakeClock()
    pacer = TokenPacer(100, 60.0, clock=clock, sleep=clock.sleep)
    paced = PacedJina(jina_with(httpx.Response(429), OK_REPLY), pacer, sleep=clock.sleep)

    reply = paced.rerank("q", ["x"])

    assert reply.scores == [0.4]
    assert reply.tokens == 50
    assert len(clock.sleeps) == 1


def test_jina_still_rate_limited_stops_the_run() -> None:
    waits: list[float] = []
    calls: list[int] = []

    def always_429() -> TimedScores:
        calls.append(1)
        raise ProviderError("Jina: HTTP 429", status_code=429)

    with pytest.raises(EvalStopped, match="without switching"):
        retry_rate_limits("Jina", always_429, waits=(1.0, 2.0), sleep=waits.append)
    assert len(calls) == 3
    assert waits == [1.0, 2.0]


@pytest.mark.parametrize("status", [401, 402, 500, None])
def test_jina_other_failures_stop_at_once(status: int | None) -> None:
    calls: list[int] = []

    def fails() -> TimedScores:
        calls.append(1)
        raise ProviderError("Jina: failed", status_code=status)

    with pytest.raises(EvalStopped):
        retry_rate_limits("Jina", fails, waits=(1.0,), sleep=lambda _: None)
    assert calls == [1]


def test_jina_reply_without_token_count_stops_the_run() -> None:
    no_usage = httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.4}]})
    clock = FakeClock()
    pacer = TokenPacer(100, 60.0, clock=clock, sleep=clock.sleep)

    with pytest.raises(EvalStopped, match="total_tokens"):
        PacedJina(jina_with(no_usage), pacer, sleep=clock.sleep).rerank("q", ["x"])


class CountingReranker:
    def __init__(self) -> None:
        self.calls = 0

    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        self.calls += 1
        return TimedScores([float(len(t)) for t in texts], 0.25, 10)


def test_rerank_cache_saves_the_second_call_and_keeps_the_live_time(tmp_path: Path) -> None:
    inner = CountingReranker()
    path = tmp_path / "rerank.json"
    first = CachedReranker(inner, "m", JsonCache(path))  # type: ignore[arg-type]
    first.rerank("q", ["a", "bb"])

    second = CachedReranker(inner, "m", JsonCache(path))  # type: ignore[arg-type]
    reply = second.rerank("q", ["a", "bb"])

    assert inner.calls == 1
    assert reply == TimedScores([1.0, 2.0], 0.25, 10)
    assert (first.live_calls, second.live_calls) == (1, 0)


def test_tokens_are_counted_for_cached_calls_too(tmp_path: Path) -> None:
    inner = CountingReranker()
    path = tmp_path / "rerank.json"
    CachedReranker(inner, "m", JsonCache(path)).rerank("q", ["a"])  # type: ignore[arg-type]

    cached = CachedReranker(inner, "m", JsonCache(path))  # type: ignore[arg-type]
    cached.rerank("q", ["a"])

    assert inner.calls == 1
    assert cached.tokens_per_call == [10]
    assert cached.live_tokens == 0


def test_mean_tokens_of_no_calls_is_none() -> None:
    assert mean_or_none([]) is None
    assert mean_or_none([10, 20]) == 15


def test_candidates_and_question_set_options() -> None:
    args = parse_args(["--set", "holdout", "--candidates", "30"])
    assert (args.question_set, args.candidates) == ("holdout", 30)
    assert parse_args([]).question_set == "golden"


@pytest.mark.parametrize("bad", [["--candidates", "0"], ["--set", "other"]])
def test_bad_options_are_refused(bad: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(bad)


def test_rerank_cache_key_includes_the_model(tmp_path: Path) -> None:
    inner = CountingReranker()
    cache = JsonCache(tmp_path / "rerank.json")
    CachedReranker(inner, "jina", cache).rerank("q", ["a"])  # type: ignore[arg-type]
    CachedReranker(inner, "cloudflare", cache).rerank("q", ["a"])  # type: ignore[arg-type]
    assert inner.calls == 2


def test_broken_cache_file_stops_with_a_clear_message(tmp_path: Path) -> None:
    path = tmp_path / "rerank.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvalStopped, match="Delete it"):
        JsonCache(path)


def hit(i: int) -> Hit:
    return Hit("v", i, i * 10.0, i * 10.0 + 10.0, f"c{i}", 0.0)


def test_reorder_sorts_best_first_and_keeps_ties_in_hybrid_order() -> None:
    hits = [hit(0), hit(1), hit(2), hit(3)]
    assert [h.chunk_idx for h in reorder(hits, [0.1, 0.9, 0.1, 0.5])] == [1, 3, 0, 2]


def question(lang: str) -> GoldQuestion:
    return GoldQuestion("q", "v", "text", lang, [(0.0, 10.0)], False, "model")


@pytest.mark.parametrize(
    ("lang", "captions", "roman_group"),
    [
        ("hinglish", "hi", True),
        ("banglish", "hi", True),
        ("hi", "hi", False),
        ("en", "hi", False),
        ("hinglish", "en", False),
    ],
)
def test_roman_letters_on_hindi_captions_group(lang: str, captions: str, roman_group: bool) -> None:
    pairs = groups_of(QuestionResult(question(lang), captions, {}))
    assert ("question language", lang) in pairs
    assert ("caption language", captions) in pairs
    assert (("script", ROMAN_ON_HINDI) in pairs) is roman_group


def write_golden(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


COVERED = {
    "id": "q1",
    "video_id": "v",
    "question": "what?",
    "lang": "en",
    "covered": True,
    "gold_start": 10,
    "gold_end": 20,
    "gold_extra": [[50, 60]],
    "labelled_by": "model",
    "human_checked": True,
}
UNCOVERED = {"id": "q2", "video_id": "v", "question": "x", "lang": "en", "covered": False}


def test_load_golden_keeps_covered_questions_with_extra_ranges(tmp_path: Path) -> None:
    golden = load_golden(write_golden(tmp_path / "g.jsonl", [COVERED, UNCOVERED]))
    assert golden.total == 2
    assert [q.id for q in golden.covered] == ["q1"]
    assert golden.covered[0].gold == [(10.0, 20.0), (50.0, 60.0)]
    assert golden.covered[0].human_checked


def test_load_golden_refuses_covered_question_without_times(tmp_path: Path) -> None:
    rows = [{**COVERED, "gold_end": None}]
    with pytest.raises(EvalStopped, match="q1"):
        load_golden(write_golden(tmp_path / "g.jsonl", rows))
