import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from evals import run_answers
from evals.run_answers import (
    CachedLLM,
    CacheOff,
    NeedsLiveCall,
    NoLiveCalls,
    PacedGroq,
    Pipeline,
    PipelineJina,
    Plan,
    Result,
    _rule_section,
    choose_cut,
    load_questions,
    make_plan,
    near_gold,
    render_hand_check,
    render_report,
    rule_spans,
    run_all,
    run_one,
    sample,
)
from evals.run_retrieval import (
    CachedEmbedder,
    CachedReranker,
    EvalStopped,
    GoldQuestion,
    JsonCache,
    TimedScores,
)
from tests.fakes import FakeEmbedder, World
from ytrag.answer import Answer, not_covered
from ytrag.clients import GroqReply, ProviderError
from ytrag.config import Settings
from ytrag.models import Line
from ytrag.service import STAGES, Asked, Services
from ytrag.timestamps import Moment, resolve_moments

SCHEMA: dict[str, object] = {}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class ScriptedLLM:
    """Gives or raises each item in turn, then cites lines 3 and 4 for ever."""

    def __init__(self, *items: GroqReply | ProviderError) -> None:
        self.items = list(items)
        self.calls = 0

    def complete_json_with_usage(
        self, system: str, user: str, schema: dict[str, object]
    ) -> GroqReply:
        self.calls += 1
        item = self.items.pop(0) if self.items else reply("It halves.")
        if isinstance(item, ProviderError):
            raise item
        return item


class FixedScores:
    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        return TimedScores([0.7] * len(texts), 0.2, 10)


def reply(summary: str, tokens: int | None = 3000) -> GroqReply:
    data = {"covered": True, "summary": summary, "evidence_lines": [3, 4], "main_line": 3}
    return GroqReply(json.dumps(data), tokens)


def question(id: str = "q1", lang: str = "en", covered: bool = True) -> GoldQuestion:
    gold = [(10.0, 20.0)] if covered else []
    return GoldQuestion(id, "v", f"What is it {id}?", lang, gold, False, "model")


def result(
    covered: bool = True,
    score: float | None = 0.5,
    start: int = 12,
    summary: str | None = "It halves.",
    lang: str = "en",
    id: str = "q1",
    latency_ms: float = 100.0,
) -> Result:
    """`summary` None means the pipeline refused."""
    if summary is None:
        answer = not_covered("en")
    else:
        line = Line(3, float(start), start + 4.0, "it halves")
        answer = Answer(True, summary, "en", Moment(start, start, "0:12"), (line,), 3, ())
    asked = Asked(answer, CacheOff().find_similar(None, "", []), "jina", {}, "youtube")  # type: ignore[arg-type]
    return Result(question(id, lang, covered), "en", asked, score, latency_ms)


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    made.index("v")
    yield made
    made.close()


def pipeline(
    world: World, folder: Path, llm: object, embedder: object = None, jina: object = None
) -> Pipeline:
    clock = FakeClock()
    cached_embedder = CachedEmbedder(
        embedder or FakeEmbedder(),
        "e",
        JsonCache(folder / "embeddings.json"),  # type: ignore[arg-type]
    )
    cached_jina = PipelineJina(
        CachedReranker(jina or FixedScores(), "j", JsonCache(folder / "rerank.json"))  # type: ignore[arg-type]
    )
    cached_llm = CachedLLM(
        llm if isinstance(llm, NoLiveCalls) else PacedGroq(llm, clock, clock.sleep),  # type: ignore[arg-type]
        "m",
        JsonCache(folder / "answers.json"),
    )
    services = Services(
        store=world.services.store,
        cache=CacheOff(),
        history=world.services.history,
        embedder=cached_embedder,
        jina=cached_jina,
        llm=cached_llm,
        http=world.http,
    )
    return Pipeline(services, cached_embedder, cached_jina, cached_llm)


@pytest.mark.parametrize(
    ("start", "near"), [(84, False), (85, True), (100, True), (135, True), (136, False)]
)
def test_a_start_within_15_seconds_of_the_gold_range_is_right(start: int, near: bool) -> None:
    assert near_gold(start, [(100.0, 120.0)]) is near


def test_an_extra_gold_range_counts() -> None:
    assert near_gold(500, [(100.0, 120.0), (490.0, 510.0)])


def test_paced_groq_waits_for_the_token_limit() -> None:
    clock = FakeClock()
    groq = PacedGroq(ScriptedLLM(), clock, clock.sleep)
    for _ in range(3):  # 3,000 tokens each: the third would pass 7,500 in a minute
        groq.complete("s", "u", SCHEMA)
    assert clock.sleeps == [60.0]


def test_paced_groq_waits_for_the_request_limit() -> None:
    clock = FakeClock()
    groq = PacedGroq(ScriptedLLM(*[reply("x", 1)] * 10), clock, clock.sleep)
    for _ in range(10):
        groq.complete("s", "u", SCHEMA)
    assert clock.sleeps == [60.0]


def test_paced_groq_retries_a_busy_reply() -> None:
    clock = FakeClock()
    llm = ScriptedLLM(ProviderError("Groq: HTTP 429", 429), ProviderError("Groq: HTTP 503", 503))
    text = PacedGroq(llm, clock, clock.sleep).complete("s", "u", SCHEMA)[0].text
    assert "halves" in text
    assert llm.calls == 3


@pytest.mark.parametrize(
    ("message", "status"), [("tokens per day (TPD)", 429), ("Invalid API key", 401)]
)
def test_paced_groq_stops_at_once_when_waiting_cannot_help(message: str, status: int) -> None:
    clock = FakeClock()
    llm = ScriptedLLM(ProviderError(message, status))
    with pytest.raises(EvalStopped, match="saved"):
        PacedGroq(llm, clock, clock.sleep).complete("s", "u", SCHEMA)
    assert (llm.calls, clock.sleeps) == (1, [])


def test_paced_groq_gives_up_after_the_last_wait() -> None:
    clock = FakeClock()
    llm = ScriptedLLM(*[ProviderError("Groq: HTTP 429", 429)] * 9)
    with pytest.raises(EvalStopped):
        PacedGroq(llm, clock, clock.sleep).complete("s", "u", SCHEMA)
    assert llm.calls == len(run_answers.GROQ_WAITS_S) + 1


def test_a_saved_reply_is_reused_with_its_live_time(world: World, tmp_path: Path) -> None:
    first = pipeline(world, tmp_path, ScriptedLLM())
    run_one(question(), "en", first)
    path = tmp_path / "answers.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for entry in saved.values():
        entry["seconds"] = 5.0
    path.write_text(json.dumps(saved), encoding="utf-8")

    offline = pipeline(world, tmp_path, NoLiveCalls(), NoLiveCalls(), NoLiveCalls())
    again = run_one(question(), "en", offline)

    assert again.answer is not None and again.answer.summary == "It halves."
    assert again.best_score == 0.7
    assert 5200 <= again.latency_ms < 6000  # the live LLM and Jina times, not the file reads


def test_waiting_for_a_limit_is_not_latency(world: World, tmp_path: Path) -> None:
    made = pipeline(world, tmp_path, ScriptedLLM())
    made.llm.meter.spent_s = 0.0

    class Waits:
        def complete(
            self, system: str, user: str, schema: dict[str, object]
        ) -> tuple[GroqReply, float]:
            import time

            time.sleep(0.5)
            return reply("It halves."), 0.01

    made.llm._inner = Waits()  # type: ignore[assignment]
    assert run_one(question(), "en", made).latency_ms < 450


def test_the_answer_cache_is_off(world: World, tmp_path: Path) -> None:
    made = pipeline(world, tmp_path, ScriptedLLM())
    for _ in range(2):
        asked = run_one(question(), "en", made).asked
        assert asked is not None and asked.cache.status == "miss"
        assert set(asked.timings_ms) == set(STAGES)
    assert world.services.cache.count("v") == 0


def test_the_plan_counts_what_is_missing_and_sends_nothing(world: World, tmp_path: Path) -> None:
    run_one(question("q1"), "en", pipeline(world, tmp_path, ScriptedLLM()))
    offline = pipeline(world, tmp_path, NoLiveCalls(), NoLiveCalls(), NoLiveCalls())
    assert make_plan([question("q1"), question("q2")], offline) == Plan(1, 1, 1)


def test_planning_stand_ins_never_answer() -> None:
    for call in (
        lambda: NoLiveCalls().embed(["x"]),
        lambda: NoLiveCalls().rerank("q", ["x"]),
        lambda: NoLiveCalls().complete("s", "u", SCHEMA),
    ):
        with pytest.raises(NeedsLiveCall):
            call()


def test_an_unusable_reply_is_a_failure_and_is_not_saved(world: World, tmp_path: Path) -> None:
    llm = ScriptedLLM(ProviderError("Groq: reply was cut off"))
    made = pipeline(world, tmp_path, llm)
    results = run_all([question("q1"), question("q2")], {"v": "en"}, made)
    assert [r.asked is None for r in results] == [True, False]
    assert results[0].problems() == ["no usable reply (Groq: reply was cut off)"]
    assert run_one(question("q1"), "en", made).answer is not None


def test_failures_in_a_row_stop_the_run(world: World, tmp_path: Path) -> None:
    llm = ScriptedLLM(*[ProviderError("Groq: APIConnectionError")] * 9)
    with pytest.raises(EvalStopped, match="3 failures in a row"):
        run_all([question(f"q{i}") for i in range(9)], {"v": "en"}, pipeline(world, tmp_path, llm))
    assert llm.calls == 3


def test_a_sample_has_both_kinds() -> None:
    questions = [question(f"c{i}") for i in range(30)]
    questions += [question(f"u{i}", covered=False) for i in range(10)]
    picked = sample(questions, 10)
    assert len(picked) == len({q.id for q in picked}) == 10
    assert sum(not q.gold for q in picked) == 2
    assert [bool(q.gold) for q in sample(questions, 2)] == [True, False]
    assert sample(questions, None) == sample(questions, 40) == questions
    assert len(sample(questions, 39)) == 39


def test_the_start_rules_and_d_is_what_the_app_did() -> None:
    lines = {i: Line(i, i * 10.0, (i + 1) * 10.0, "t") for i in range(10, 14)}
    moment, others = resolve_moments(list(lines), 12, lines, start_line=13)
    answer = Answer(True, "x", "en", moment, tuple(lines.values()), 12, others, start_line=13)
    spans = rule_spans(answer)
    assert spans == {"a": (100, 140), "b": (120, 140), "c": (115, 140), "d": (125, 140)}
    fallback, _ = resolve_moments(list(lines), 12, lines)
    assert spans["c"] == (fallback.start, fallback.end)


def test_the_best_score_is_the_chunk_score_not_the_start_score(
    world: World, tmp_path: Path
) -> None:
    class ChunksThenWindows:
        calls = 0

        def rerank(self, question: str, texts: list[str]) -> TimedScores:
            self.calls += 1
            return TimedScores([0.3 if self.calls == 1 else 0.9] * len(texts), 0.2, 10)

    jina = ChunksThenWindows()
    made = pipeline(world, tmp_path, ScriptedLLM(), jina=jina)
    assert run_one(question(), "en", made).best_score == 0.3
    assert jina.calls == 2


def test_a_wrong_refusal_counts_against_every_start_rule() -> None:
    right = result(start=12)
    table = "\n".join(_rule_section([right, result(id="q2", summary=None)]))
    assert table.count("| 50% (1/2) |") == 4


def test_the_cut_refuses_no_covered_question() -> None:
    cut = choose_cut(
        [
            result(score=0.6),
            result(score=0.4),
            result(covered=False, score=0.1, id="low"),
            result(covered=False, score=0.2, id="lower"),
            result(covered=False, score=0.5, id="high"),
        ]
    )
    assert cut is not None and cut.threshold == pytest.approx(0.3)
    assert [r.question.id for r in cut.refused] == ["low", "lower"]


def test_no_cut_when_every_uncovered_question_scores_as_high() -> None:
    cut = choose_cut([result(score=0.4), result(covered=False, score=0.4)])
    assert cut is not None and cut.threshold is None
    assert choose_cut([result(score=0.4)]) is None


@pytest.mark.parametrize(
    ("made", "problems"),
    [
        (result(), []),
        (result(start=200), ["wrong time"]),
        (result(summary=None), ["wrong refusal"]),
        (result(summary="It halves (line 1170)."), ["summary mentions a line number"]),
        (result(summary="It halves, see L1170."), ["summary mentions a line number"]),
        (result(covered=False, summary=None), []),
        (result(covered=False), ["answered an uncovered question"]),
        (result(summary="Yeh array ko half karta hai."), ["wrong language (looks like hinglish)"]),
        (result(lang="hinglish", summary="यह आधा करता है।"), ["wrong language (looks like hi)"]),
        (
            result(lang="banglish", summary="Eta ekta technique, array ke half kore."),
            [],
        ),
    ],
)
def test_problems(made: Result, problems: list[str]) -> None:
    assert made.problems() == problems


def test_the_report_counts_every_metric(tmp_path: Path) -> None:
    results = [
        result(id="right"),
        result(id="late", start=200, latency_ms=300.0),
        result(id="silent", summary=None),
        result(id="made-up", covered=False, score=0.1),
        result(id="honest", covered=False, score=0.1, summary=None),
        Result(question("broken"), "en", None, 0.9, 0.0, "Groq: reply was empty"),
    ]
    llm = CachedLLM(PacedGroq(ScriptedLLM()), "m", JsonCache(tmp_path / "a.json"))
    settings = Settings(_env_file=None)
    report = render_report(results, 40, settings, llm)
    assert "| Timestamp accuracy | 25% (1/4) |" in report
    assert "| Correct refusals | 50% (1/2) |" in report
    assert "| Wrong refusals | 25% (1/4) |" in report
    assert "| Language match, all | 100% (3/3) |" in report
    assert "| Language match, banglish | n/a |" in report
    assert "| No usable reply | 17% (1/6) |" in report
    assert "| p50 latency | 100 ms |" in report
    assert "tuned on the same questions" in report
    failures = report.split("## Failures")[1]
    for id in ("late", "silent", "made-up", "broken"):
        assert f"**{id}**" in failures
    assert "**right**" not in failures and "**honest**" not in failures


def test_the_hand_check_list_has_summaries_with_their_lines() -> None:
    page = render_hand_check([result(id=f"q{i}") for i in range(12)] + [result(summary=None)])
    assert page.count("**Summary:** It halves.") == 10
    assert page.count("- [L3] 0:12 it halves") == 10
    assert "https://youtu.be/v?t=12" in page


def test_load_questions_keeps_uncovered_ones(tmp_path: Path) -> None:
    base = {"video_id": "v", "question": "x", "lang": "en"}
    rows = [
        {**base, "id": "a", "covered": False, "gold_start": None, "gold_end": None},
        {**base, "id": "b", "covered": True, "gold_start": 1, "gold_end": 2},
    ]
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert [(q.id, bool(q.gold)) for q in load_questions(path)] == [("a", False), ("b", True)]


def test_nothing_is_sent_without_a_yes(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    golden = tmp_path / "g.jsonl"
    row = {"video_id": "v", "question": "x", "lang": "en", "covered": False}
    golden.write_text(
        "\n".join(json.dumps({**row, "id": f"q{i}", "question": f"x{i}"}) for i in range(12)),
        encoding="utf-8",
    )

    def no_pacing(*_: object) -> None:
        raise AssertionError("planning went through the live rate limiter")

    monkeypatch.setattr(run_answers, "PacedGroq", no_pacing)
    monkeypatch.setitem(run_answers.QUESTION_SETS, "golden", (golden, "x"))
    monkeypatch.setattr(run_answers, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(run_answers, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr("builtins.input", lambda _: "no")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("a request was sent")

    with httpx.Client(transport=httpx.MockTransport(refuse)) as http:
        code = run_answers.run(
            run_answers.parse_args([]),
            Settings(_env_file=None),
            world.services.store,
            world.services.history,
            http,
        )
    assert code == 0
    assert "about 12 requests" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_a_sample_of_one_is_refused() -> None:
    with pytest.raises(SystemExit):
        run_answers.parse_args(["--limit", "1"])


def test_without_options_the_golden_set_goes_to_the_answers_report() -> None:
    args = run_answers.parse_args([])
    assert (args.questions, args.out) == (run_answers.QUESTION_SETS["golden"][0], "answers")


@pytest.mark.parametrize(
    "argv",
    [
        ["--questions", "evals/holdout.jsonl"],  # would replace the golden report
        ["--out", "../answers"],
        ["--out", "answers.md"],
        ["--out", ""],
    ],
)
def test_unsafe_report_names_are_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        run_answers.parse_args(argv)


def test_a_missing_question_file_stops_the_run(world: World, tmp_path: Path) -> None:
    args = run_answers.parse_args(["--questions", str(tmp_path / "none.jsonl"), "--out", "x"])
    with pytest.raises(EvalStopped, match="none.jsonl"):
        run_answers.run(
            args, Settings(_env_file=None), world.services.store, world.services.history, world.http
        )


@pytest.mark.parametrize(("limit", "stem"), [([], "mine"), (["--limit", "2"], "mine_sample")])
def test_another_question_set_gets_its_own_report(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: list[str], stem: str
) -> None:
    base = {"video_id": "v", "lang": "en"}
    rows = [
        {**base, "id": "h1", "question": "x1", "covered": True, "gold_start": 5, "gold_end": 9},
        {**base, "id": "h2", "question": "x2", "covered": True, "gold_start": 90, "gold_end": 99},
        {**base, "id": "h3", "question": "x3", "covered": False},
    ]
    path = tmp_path / "other.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    results = tmp_path / "results"
    monkeypatch.setattr(run_answers, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(run_answers, "RESULTS_DIR", results)
    monkeypatch.setattr(
        run_answers, "open_pipeline", lambda *_, live: pipeline(world, tmp_path, ScriptedLLM())
    )
    args = run_answers.parse_args(["--questions", str(path), "--out", "mine", "--yes", *limit])
    code = run_answers.run(
        args, Settings(_env_file=None), world.services.store, world.services.history, world.http
    )
    assert code == 0
    assert {file.name for file in results.iterdir()} == {f"{stem}.md", f"{stem}_hand_check.md"}
    report = (results / f"{stem}.md").read_text(encoding="utf-8")
    assert f"{2 if limit else 3} of the 3 questions in `other.jsonl`" in report
    assert "| (c) main line" in report and "| (d) cited lines" in report
    for golden_only in ("golden questions, 1", "How (d) was chosen", "too low", "tuned on"):
        assert golden_only not in report
