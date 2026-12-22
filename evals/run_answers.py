"""Score the answers to a question set: right moment, right refusals, right language.

Run: uv run python -m evals.run_answers [--questions FILE --out NAME] [--limit N] [--yes]

Questions go through service.ask() with the answer cache off. Provider replies are saved in
evals/.cache/ as they arrive, so a stopped run continues where it left off and scoring again is
free. The Groq estimate is printed first, and nothing is sent until it is accepted.
"""

import argparse
import io
import random
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Protocol

import httpx

from evals.metrics import Span, overlaps, percentile
from evals.run_retrieval import (
    CACHE_DIR,
    JINA_TOKENS_PER_MINUTE,
    QUESTION_SETS,
    RATE_WINDOW_S,
    RESULTS_DIR,
    CachedEmbedder,
    CachedReranker,
    EvalStopped,
    GoldQuestion,
    JsonCache,
    Meter,
    PacedJina,
    TimedScores,
    TokenPacer,
    _count,
    _ms,
    _read_rows,
    _span,
    cache_key,
    caption_languages,
    load_golden,
)
from ytrag.answer import MAX_PROMPT_TOKENS, Answer
from ytrag.cache import AnswerCache, CacheKey, Lookup
from ytrag.clients import (
    TIMEOUT_S,
    CloudflareEmbedder,
    GroqLLM,
    GroqReply,
    JinaReranker,
    ProviderError,
)
from ytrag.config import ConfigError, Settings, load_settings
from ytrag.history import HistoryStore
from ytrag.ingest import Embedder
from ytrag.service import QDRANT_ERRORS, Asked, Services, ask
from ytrag.store import ChunkStore, StoreError, open_client
from ytrag.text import detect_language
from ytrag.timestamps import LEAD_S, POINT_IF_UNDER_S, cited_groups, clock

# The free plan allows 8,000 tokens and 10 requests a minute; stay a little under both.
GROQ_TOKENS_PER_MINUTE = 7_500
GROQ_REQUESTS_PER_MINUTE = 9
GROQ_WAITS_S = (20.0, 40.0, 60.0, 60.0)
# For the estimate only: 8,100 to rank chunks (results/retrieval.md) and 1,700 to choose the start.
JINA_TOKENS_PER_QUESTION = 9_800
JINA_CALLS_PER_QUESTION = 2
# One bad reply is a result; several in a row mean something is broken, so save the quota.
MAX_ERRORS_IN_A_ROW = 3

NEAR_S = 15.0
LANGUAGES = ("en", "hi", "bn", "hinglish", "banglish")
# Ways to choose where a moment starts, compared on the same replies.
START_RULES = {
    "a": "first cited line of the group",
    "b": "main line",
    "c": "main line minus 5 s, not before the group",
    "d": "cited lines Jina ranks best, minus 5 s (what the app did)",
}
# Wider than what the app removes, so that it also finds what the app misses.
LINE_MENTION = re.compile(r"\b[Ll]ines?\s*L?\d|\bL\d|(?:लाइन|पंक्ति|লাইন)\D{0,3}\d")
START_DECISION = (
    "**Decision, 2026-12-23: the app uses (d).** It falls back to (c) when Jina fails or only one "
    "line is cited."
)
# Measured once on the saved replies. A to C are not in the code, so they are not recalculated.
WINDOW_COMPARISON = """\
### How (d) was chosen

**(d) was chosen on the same 30 questions it is scored on, so its score is the best case. New \
questions may do worse.** Three questions fixed is also weak evidence.

Rules A to D group the cited lines into 15 s windows and start 5 s before the chosen window. \
"Current" is (c), the rule used before. These numbers were measured once, on 2026-12-23.

| Rule | Within 15 s | Range overlaps gold | Fixed | Broken |
|---|---|---|---|---|
| Current: main line | 77% (23/30) | 73% (22/30) | | |
| A. Most cited lines | 83% (25/30) | 73% (22/30) | q12, q13, q18 | q23 |
| B. Most question and summary words | 83% (25/30) | 67% (20/30) | q03, q12, q13 | q17 |
| C. A + B | 80% (24/30) | 70% (21/30) | q12, q13, q18 | q17, q23 |
| **D. Jina score, now (d)** | **87% (26/30)** | **77% (23/30)** | q03, q12, q13 | none |

- The test, fixed before scoring: gain at least 2 questions and break none. Only D passed.
- No rule could pass 28 of 30: q26 cites no line in a gold range, and q30 was refused.
- **D can start late.** It starts 41 s later than (c) on q07, 65 s on q14 (in its second gold \
range) and 64 s on q29. These count as right because the gold ranges are long, but the student may \
miss the beginning of the explanation.
- On overlap, D gains q12, q13 and q29 and loses q21 and q23, which are single times that now fall \
up to 5 s before the gold range.
- Cost: 48,448 Jina tokens for 29 questions, about 1,670 each and 14,405 at most. The median call \
took 0.36 s. Answers from the cache need no call."""
CUT_DECISION = (
    "**Decision, 2026-12-23: the app does not use this score.** The LLM already refuses all three "
    "uncovered questions it would refuse (q31, q32, q36), so it would only save three LLM calls. "
    "It does not catch q40, the one uncovered question that was answered: q40 scores higher than "
    "the covered question q20, so any score that refuses q40 also refuses q20. The margin is thin, "
    "and q20 alone sets it, so a new covered question could easily be refused."
)
HAND_CHECK_COUNT = 10
HAND_CHECK_SEED = 3


class LLM(Protocol):
    def complete_json_with_usage(
        self, system: str, user: str, schema: dict[str, object]
    ) -> GroqReply: ...


class NeedsLiveCall(Exception):
    """Planning reached a reply that is not saved yet."""

    def __init__(self, provider: str) -> None:
        super().__init__(provider)
        self.provider = provider


class NoLiveCalls:
    """Stands in for every provider while planning, so that nothing is sent."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NeedsLiveCall("cloudflare")

    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        raise NeedsLiveCall("jina")

    def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> tuple[GroqReply, float]:
        raise NeedsLiveCall("groq")


class CacheOff(AnswerCache):
    """An answer cache that is always empty."""

    def __init__(self) -> None:
        pass

    def find_exact(self, key: CacheKey, question: str) -> Lookup | None:
        return None

    def find_similar(self, key: CacheKey, question: str, question_vector: list[float]) -> Lookup:
        return Lookup("miss", None, None)

    def save(self, *_: object) -> bool:
        return False


class EmbedderOrStop:
    """A failed embedding stops the run; it says nothing about the answer."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._inner.embed(texts)
        except ProviderError as exc:
            raise EvalStopped(f"{exc}. Replies so far are saved.") from None


class PipelineJina:
    """Gives the pipeline plain scores, and keeps the best one and the time to charge."""

    def __init__(self, inner: CachedReranker) -> None:
        self._inner = inner
        self.meter = Meter()
        self.best_score: float | None = None

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        started = time.perf_counter()
        reply = self._inner.rerank(question, texts)
        self.meter.spent_s += time.perf_counter() - started
        self.meter.charged_s += reply.seconds
        if self.best_score is None:  # the first call ranks chunks; a second one chooses the start
            self.best_score = max(reply.scores, default=None)
        return reply.scores


class PacedGroq:
    """Waits for room under the per-minute limits, and retries when Groq is busy."""

    def __init__(
        self,
        inner: LLM,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._sleep = sleep
        self._tokens = TokenPacer(GROQ_TOKENS_PER_MINUTE, RATE_WINDOW_S, clock, sleep)
        self._requests = TokenPacer(GROQ_REQUESTS_PER_MINUTE, RATE_WINDOW_S, clock, sleep)

    def complete(
        self, system: str, user: str, schema: dict[str, object]
    ) -> tuple[GroqReply, float]:
        """The reply, and the seconds of the call that gave it, without any waiting."""
        for wait in (*GROQ_WAITS_S, None):
            self._tokens.wait_for_room()
            self._requests.wait_for_room()
            self._requests.record(1)
            started = time.perf_counter()
            try:
                reply = self._inner.complete_json_with_usage(system, user, schema)
            except ProviderError as exc:
                # A 400 or an unusable reply belongs to this question. Its tokens are unknown.
                if exc.status_code in (None, 400):
                    self._tokens.record(MAX_PROMPT_TOKENS)
                    raise
                if not exc.retryable or wait is None:
                    raise EvalStopped(
                        f"{exc}. Replies so far are saved; run again later."
                    ) from None
                self._sleep(wait)
                continue
            seconds = time.perf_counter() - started
            self._tokens.record(reply.total_tokens or MAX_PROMPT_TOKENS)
            return reply, seconds
        raise AssertionError("the last attempt returns or raises")


class CachedLLM:
    """Saves each raw reply as it arrives. A saved one is charged the time its live call took."""

    def __init__(self, inner: PacedGroq | NoLiveCalls, model: str, cache: JsonCache) -> None:
        self._inner = inner
        self._model = model
        self._cache = cache
        self.meter = Meter()
        self.tokens = 0  # of every reply used, saved ones included

    def complete_json(self, system: str, user: str, schema: dict[str, object]) -> str:
        started = time.perf_counter()
        key = cache_key("answer", self._model, system, user, schema)
        entry = self._cache.get(key)
        if entry is None:
            try:
                reply, seconds = self._inner.complete(system, user, schema)
            except ProviderError:
                # The pipeline may go on after a failed script retry; the wait must stay hidden.
                self.meter.spent_s += time.perf_counter() - started
                raise
            entry = {"text": reply.text, "seconds": seconds, "tokens": reply.total_tokens}
            self._cache.put(key, entry)
            self.meter.live_calls += 1
        self.meter.spent_s += time.perf_counter() - started
        self.meter.charged_s += entry["seconds"]
        self.tokens += entry["tokens"] or 0
        return entry["text"]


@dataclass(frozen=True)
class Pipeline:
    services: Services
    embedder: CachedEmbedder
    jina: PipelineJina
    llm: CachedLLM

    def hidden_s(self) -> float:
        """Seconds of waiting and cache reading so far, less the live-call time to count instead."""
        meters = (self.embedder.meter, self.jina.meter, self.llm.meter)
        return sum(meter.spent_s - meter.charged_s for meter in meters)


@dataclass(frozen=True)
class Result:
    question: GoldQuestion  # one with no gold range is not covered by its video
    caption_language: str
    asked: Asked | None  # None when Groq gave no usable reply
    best_score: float | None  # Jina's score for the best chunk
    latency_ms: float
    error: str = ""

    @property
    def should_answer(self) -> bool:
        return bool(self.question.gold)

    @property
    def answer(self) -> Answer | None:
        """The answer, if the pipeline gave one instead of refusing or failing."""
        return self.asked.answer if self.asked and self.asked.answer.covered else None

    @property
    def refused(self) -> bool:
        return self.asked is not None and not self.asked.answer.covered

    @property
    def right_time(self) -> bool:
        if self.answer is None or self.answer.moment is None:
            return False
        return near_gold(self.answer.moment.start, self.question.gold)

    @property
    def right_language(self) -> bool:
        return self.answer is not None and language_matches(self.answer.summary, self.question.lang)

    @property
    def mentions_lines(self) -> bool:
        return self.answer is not None and LINE_MENTION.search(self.answer.summary) is not None

    def problems(self) -> list[str]:
        if self.asked is None:
            return [f"no usable reply ({self.error})"]
        if self.answer is None:
            return ["wrong refusal"] if self.should_answer else []
        found = []
        if not self.should_answer:
            found.append("answered an uncovered question")
        elif not self.right_time:
            found.append("wrong time")
        if not self.right_language:
            found.append(f"wrong language (looks like {detect_language(self.answer.summary)})")
        if self.mentions_lines:
            found.append("summary mentions a line number")
        return found


def near_gold(start: float, gold: Sequence[Span]) -> bool:
    return any(low - NEAR_S <= start <= high + NEAR_S for low, high in gold)


def language_matches(summary: str, lang: str) -> bool:
    """Judged by script, and for Roman letters by the words that tell the languages apart."""
    return detect_language(summary) == lang


def load_questions(path: Path) -> list[GoldQuestion]:
    """Covered and uncovered questions in file order. An uncovered one has no gold range."""
    covered = {q.id: q for q in load_golden(path).covered}
    questions = []
    for row in _read_rows(path):
        if row.get("covered") is True:
            questions.append(covered[row["id"]])
            continue
        try:
            questions.append(
                GoldQuestion(
                    id=row["id"],
                    video_id=row["video_id"],
                    question=row["question"],
                    lang=row["lang"],
                    gold=[],
                    human_checked=row.get("human_checked") is True,
                    labelled_by=str(row.get("labelled_by", "unknown")),
                )
            )
        except KeyError as exc:
            raise EvalStopped(f"An uncovered question in {path.name} has no {exc}.") from None
    if not questions:
        raise EvalStopped(f"{path.name} has no questions.")
    return questions


def _evenly(questions: list[GoldQuestion], count: int) -> list[GoldQuestion]:
    """`count` questions spread over the list, so that a sample mixes videos and languages."""
    return [questions[i * len(questions) // count] for i in range(count)]


def sample(questions: list[GoldQuestion], limit: int | None) -> list[GoldQuestion]:
    """At most `limit` questions, with covered and uncovered ones in about the same proportion."""
    if limit is None or limit >= len(questions):
        return questions
    covered = [q for q in questions if q.gold]
    uncovered = [q for q in questions if not q.gold]
    share = round(limit * len(uncovered) / len(questions))
    least = max(limit - len(covered), min(1, len(uncovered)))
    most = min(limit - min(1, len(covered)), len(uncovered))
    count = min(max(share, least), most)
    return _evenly(covered, limit - count) + _evenly(uncovered, count)


@dataclass(frozen=True)
class Plan:
    """Questions that still need each provider, at most."""

    cloudflare: int
    jina: int
    groq: int


def run_one(question: GoldQuestion, caption_language: str, pipeline: Pipeline) -> Result:
    hidden_before = pipeline.hidden_s()
    pipeline.jina.best_score = None
    try:
        asked = ask(pipeline.services, question.video_id, question.question)
    except ProviderError as exc:
        return Result(question, caption_language, None, pipeline.jina.best_score, 0.0, str(exc))
    hidden_ms = (pipeline.hidden_s() - hidden_before) * 1000
    latency_ms = max(0.0, asked.timings_ms["total"] - hidden_ms)
    return Result(question, caption_language, asked, pipeline.jina.best_score, latency_ms)


def make_plan(questions: Sequence[GoldQuestion], offline: Pipeline) -> Plan:
    """Try every question on saved replies alone, and see where each one stops."""
    stops = []
    for question in questions:
        try:
            run_one(question, "", offline)
        except NeedsLiveCall as exc:
            stops.append(exc.provider)
    embed = stops.count("cloudflare")
    return Plan(embed, embed + stops.count("jina"), len(stops))


def render_plan(plan: Plan, total: int) -> str:
    tokens = plan.groq * MAX_PROMPT_TOKENS
    minutes = tokens / GROQ_TOKENS_PER_MINUTE
    return "\n".join(
        [
            f"{total} questions, {total - plan.groq} of them already saved.",
            f"Groq: about {plan.groq} requests and {tokens:,} tokens (free plan: 100 requests and "
            "200,000 tokens a day), plus one request for each summary in the wrong script.",
            f"Jina: up to {plan.jina * JINA_CALLS_PER_QUESTION} requests, about "
            f"{plan.jina * JINA_TOKENS_PER_QUESTION:,} tokens. "
            f"Cloudflare: up to {plan.cloudflare} embeddings.",
            f"Time: about {minutes:.0f} minutes, mostly waiting for Groq's limit.",
        ]
    )


def run_all(
    questions: Sequence[GoldQuestion], captions: dict[str, str], pipeline: Pipeline
) -> list[Result]:
    results: list[Result] = []
    errors_in_a_row = 0
    for number, question in enumerate(questions, start=1):
        print(f"  {number}/{len(questions)} {question.id}", file=sys.stderr)
        result = run_one(question, captions[question.video_id], pipeline)
        results.append(result)
        errors_in_a_row = errors_in_a_row + 1 if result.error else 0
        if errors_in_a_row == MAX_ERRORS_IN_A_ROW:
            raise EvalStopped(f"{errors_in_a_row} failures in a row; the last was: {result.error}")
    return results


@dataclass(frozen=True)
class ScoreCut:
    """What refusing every question whose best score is under `threshold` would do."""

    lowest_covered: float
    threshold: float | None  # None: no score refuses an uncovered question but no covered one
    refused: list[Result] = field(default_factory=list)


def choose_cut(results: Sequence[Result]) -> ScoreCut | None:
    """The score that refuses the most uncovered questions and no covered one.

    Every score between the highest refused question and the lowest covered one refuses the same
    questions, so the middle is taken to leave room on both sides. None: a group has no scores.
    """
    covered = [r.best_score for r in results if r.should_answer and r.best_score is not None]
    uncovered = [r for r in results if not r.should_answer and r.best_score is not None]
    if not covered or not uncovered:
        return None
    lowest = min(covered)
    refused = [r for r in uncovered if r.best_score is not None and r.best_score < lowest]
    if not refused:
        return ScoreCut(lowest, None)
    highest_refused = max(r.best_score for r in refused if r.best_score is not None)
    return ScoreCut(lowest, (highest_refused + lowest) / 2, refused)


def rule_spans(answer: Answer) -> dict[str, Span]:
    """The moment each start rule gives. (a) to (c) share the end of the main line's group."""
    lines = {line.idx: line for line in answer.evidence}
    group = next(g for g in cited_groups(list(lines), lines) if answer.main_line in g)
    first, end = int(lines[group[0]].start), int(lines[group[-1]].end)
    main = lines[answer.main_line].start if answer.main_line is not None else first
    starts = {"a": first, "b": int(main), "c": max(first, int(main - LEAD_S))}
    # A group shorter than this is shown as a single time.
    is_point = end - first < POINT_IF_UNDER_S
    spans: dict[str, Span] = {
        rule: (start, start if is_point else end) for rule, start in starts.items()
    }
    if answer.moment is not None:
        spans["d"] = (answer.moment.start, answer.moment.end)
    return spans


def _rule_section(results: Sequence[Result]) -> list[str]:
    covered = [r for r in results if r.should_answer]
    spans = {r.question.id: rule_spans(r.answer) for r in covered if r.answer is not None}
    near: dict[str, set[str]] = {}
    lines = [
        "| Start rule | Within 15 s | Range overlaps gold |",
        "|---|---|---|",
    ]
    for rule, meaning in START_RULES.items():
        near[rule] = {
            r.question.id
            for r in covered
            if r.question.id in spans and near_gold(spans[r.question.id][rule][0], r.question.gold)
        }
        overlapping = sum(
            overlaps(spans[r.question.id][rule], r.question.gold)
            for r in covered
            if r.question.id in spans
        )
        lines.append(
            f"| ({rule}) {meaning} | {_count(len(near[rule]), len(covered))} | "
            f"{_count(overlapping, len(covered))} |"
        )
    lines += [
        "",
        "Questions where the rules give different starts:",
        "",
        "| Question | Gold | (a) | (b) | (c) | (d) |",
        "|---|---|---|---|---|---|",
    ]
    for r in covered:
        by_rule = spans.get(r.question.id)
        if by_rule is None or len({start for start, _ in by_rule.values()}) == 1:
            continue
        cells = [
            f"{clock(by_rule[rule][0])} {'right' if r.question.id in near[rule] else 'wrong'}"
            for rule in START_RULES
        ]
        gold = ", ".join(_span(start, end) for start, end in r.question.gold)
        lines.append(f"| {r.question.id} | {gold} | {' | '.join(cells)} |")
    return lines


def _metric_table(results: Sequence[Result]) -> list[str]:
    covered = [r for r in results if r.should_answer]
    uncovered = [r for r in results if not r.should_answer]
    answered = [r for r in results if r.answer is not None]
    latencies = [r.latency_ms for r in results if r.asked is not None]
    rows = [
        ("Timestamp accuracy", _count(sum(r.right_time for r in covered), len(covered))),
        ("Correct refusals", _count(sum(r.refused for r in uncovered), len(uncovered))),
        ("Wrong refusals", _count(sum(r.refused for r in covered), len(covered))),
        ("Language match, all", _count(sum(r.right_language for r in answered), len(answered))),
    ]
    for lang in LANGUAGES:
        group = [r for r in answered if r.question.lang == lang]
        right = sum(r.right_language for r in group)
        rows.append((f"Language match, {lang}", _count(right, len(group)) if group else "n/a"))
    rows += [
        (
            "Summaries that mention a line number",
            _count(sum(r.mentions_lines for r in answered), len(answered)),
        ),
        ("No usable reply", _count(sum(r.asked is None for r in results), len(results))),
        ("p50 latency", f"{_ms(percentile(latencies, 50))} ms"),
        ("p95 latency", f"{_ms(percentile(latencies, 95))} ms"),
    ]
    return ["| Metric | Result |", "|---|---|", *(f"| {name} | {value} |" for name, value in rows)]


def _score_text(score: float | None) -> str:
    return "n/a" if score is None else f"{score:.4f}"


def _cut_section(results: Sequence[Result]) -> list[str]:
    cut = choose_cut(results)
    if cut is None:
        return ["Not enough scored questions of both kinds to choose one."]
    uncovered = [r for r in results if not r.should_answer]
    lines = [
        "A question whose best chunk scores under the threshold can be refused without the LLM.",
        "",
        "**This threshold was tuned on the same questions it is scored on, so the numbers here are "
        "the best case. New questions will do worse.**",
        "",
        f"- Lowest best score of a covered question: {cut.lowest_covered:.4f}",
    ]
    if cut.threshold is None:
        lines.append("- No threshold: every uncovered question scores as high as a covered one.")
    else:
        lines += [
            f"- Suggested threshold: **{cut.threshold:.4f}**, halfway between that and the highest "
            "refused question",
            f"- Uncovered questions it refuses: {_count(len(cut.refused), len(uncovered))}; "
            "covered questions it refuses: 0",
        ]
    lines += [
        "",
        "| Question | Kind | Best score | Pipeline |",
        "|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: r.best_score if r.best_score is not None else -1.0):
        kind = "covered" if r.should_answer else "**uncovered**"
        outcome = "failed" if r.asked is None else "refused" if r.refused else "answered"
        lines.append(f"| {r.question.id} | {kind} | {_score_text(r.best_score)} | {outcome} |")
    return lines


def _failures(results: Sequence[Result]) -> list[str]:
    lines: list[str] = []
    for r in results:
        problems = r.problems()
        if not problems:
            continue
        q = r.question
        gold = ", ".join(_span(start, end) for start, end in q.gold) or "not covered"
        lines += [
            f"- **{q.id}** ({q.lang} on {r.caption_language} captions): {'; '.join(problems)}  ",
            f"  Question: {q.question}  ",
            f"  Gold: {gold}. Best score: {_score_text(r.best_score)}.  ",
        ]
        if r.answer is not None and r.answer.moment is not None:
            lines += [f"  Got: {r.answer.moment.label}  ", f"  Summary: {r.answer.summary}"]
    return lines or ["None."]


def _golden_sections(results: Sequence[Result]) -> list[str]:
    return [
        WINDOW_COMPARISON,
        "",
        '## Reranker "too low" score',
        "",
        CUT_DECISION,
        "",
        *_cut_section(results),
        "",
    ]


def render_report(
    results: Sequence[Result], in_set: int, settings: Settings, llm: CachedLLM, other_set: str = ""
) -> str:
    """`other_set` names a question file other than the golden one.

    Its report leaves out what was measured or tuned on the golden questions.
    """
    covered = [r for r in results if r.should_answer]
    checked = sum(r.question.human_checked for r in results)
    asked_from = f"questions in `{other_set}`" if other_set else "golden questions"
    lines = [
        "# Answer evaluation",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Questions: {len(results)} of the {in_set} {asked_from}, "
        f"{len(covered)} covered and {len(results) - len(covered)} not.",
        f"- Labels: set by a model reading the captions. {checked} of {len(results)} have "
        "`human_checked: true`, so this is not a human-labelled set.",
        f"- LLM: `{settings.llm_model}`. Reranker: `{settings.rerank_model}`. Embedding: "
        f"`{settings.embed_model}`. Vector store: qdrant {settings.qdrant_mode}.",
        "- The answer cache is off. "
        + (
            "The start rule was chosen on the golden questions, not on these."
            if other_set
            else "Retrieval was tuned on these same covered questions."
        ),
        "- Timestamp accuracy: the moment starts inside a gold range or within "
        f"{NEAR_S:.0f} s of one. A wrong refusal counts as a miss.",
        "- Language match covers every summary the LLM wrote. Script and word lists decide it, "
        "so it can misjudge a short Roman-letter summary, and it does not judge how natural the "
        "language is.",
        "- Latency is the full pipeline without waits for rate limits. A saved reply counts the "
        "time its live call took.",
        f"- Groq tokens for all replies used: {llm.tokens:,}. New Groq calls this run: "
        f"{llm.meter.live_calls}; the rest were saved replies.",
        "",
        *_metric_table(results),
        "",
        "## Where the moment starts",
        "",
        START_DECISION,
        "",
        *_rule_section(results),
        "",
        *([] if other_set else _golden_sections(results)),
        "## Failures",
        "",
        *_failures(results),
        "",
    ]
    return "\n".join(lines)


def render_hand_check(results: Sequence[Result]) -> str:
    answered = [(r.question, r.answer) for r in results if r.answer is not None]
    count = min(HAND_CHECK_COUNT, len(answered))
    chosen = random.Random(HAND_CHECK_SEED).sample(answered, count)
    lines = [
        "# Summaries to check by hand",
        "",
        f"{count} random summaries. For each: is every fact in the summary stated in the evidence "
        "lines, and does the link start where the answer starts?",
    ]
    for question, answer in chosen:
        if answer.moment is None:
            continue
        lines += [
            "",
            f"## {question.id} ({question.lang})",
            "",
            f"**Question:** {question.question}  ",
            f"**Summary:** {answer.summary}  ",
            f"**Moment:** [{answer.moment.label}]"
            f"(https://youtu.be/{question.video_id}?t={answer.moment.start})",
            "",
            "Evidence:",
            "",
            *(f"- [L{line.idx}] {clock(line.start)} {line.text}" for line in answer.evidence),
            "",
            "- [ ] Every fact is in the evidence",
            "- [ ] The moment is right",
        ]
    return "\n".join([*lines, ""])


def open_pipeline(
    settings: Settings,
    store: ChunkStore,
    history: HistoryStore,
    http: httpx.Client,
    caches: dict[str, JsonCache],
    *,
    live: bool,
) -> Pipeline:
    """The real pipeline over saved replies. If `live` is false, a missing reply raises."""
    offline = NoLiveCalls()
    if live:
        account = settings.require("cloudflare_account_id")
        token = settings.require("cloudflare_api_token")
        embedder: Embedder = EmbedderOrStop(
            CloudflareEmbedder(account, token, settings.embed_model, http)
        )
        jina = JinaReranker(settings.require("jina_api_key"), settings.rerank_model, http)
        reranker = PacedJina(jina, TokenPacer(JINA_TOKENS_PER_MINUTE, RATE_WINDOW_S))
        # Only live calls are paced: planning must not wait for a limit it does not use.
        llm: PacedGroq | NoLiveCalls = PacedGroq(
            GroqLLM(settings.require("groq_api_key"), settings.llm_model, http)
        )
    else:
        embedder, reranker, llm = offline, offline, offline
    cached_embedder = CachedEmbedder(embedder, settings.embed_model, caches["embeddings"])
    cached_jina = PipelineJina(CachedReranker(reranker, settings.rerank_model, caches["rerank"]))
    cached_llm = CachedLLM(llm, settings.llm_model, caches["answers"])
    services = Services(
        store=store,
        cache=CacheOff(),
        history=history,
        embedder=cached_embedder,
        jina=cached_jina,
        llm=cached_llm,
        http=http,
    )
    return Pipeline(services, cached_embedder, cached_jina, cached_llm)


def confirmed() -> bool:
    try:
        return input("Start? (yes / no) ").strip().lower() in ("yes", "y")
    except EOFError:
        return False


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run_answers")
    parser.add_argument(
        "--limit", type=sample_size, help="run a sample with covered and uncovered questions"
    )
    parser.add_argument("--yes", action="store_true", help="start without asking")
    golden = QUESTION_SETS["golden"][0]
    parser.add_argument(
        "--questions", type=Path, default=golden, help="question file (default: the golden set)"
    )
    parser.add_argument(
        "--out",
        type=report_name,
        help="report name in evals/results, without .md (default: answers)",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        if not is_golden(args.questions):
            parser.error("--questions needs --out, so that it does not replace the golden report")
        args.out = "answers"
    return args


def is_golden(path: Path) -> bool:
    return path.resolve() == QUESTION_SETS["golden"][0].resolve()


def report_name(text: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", text):
        raise argparse.ArgumentTypeError("use only letters, digits, _ and -")
    return text


def sample_size(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError("must be 2 or more, for one question of each kind")
    return value


def run(
    args: argparse.Namespace,
    settings: Settings,
    store: ChunkStore,
    history: HistoryStore,
    http: httpx.Client,
) -> int:
    if not args.questions.is_file():
        raise EvalStopped(f"There is no question file {args.questions}.")
    everything = load_questions(args.questions)
    questions = sample(everything, args.limit)
    captions = caption_languages(store, {q.video_id for q in questions})
    caches = {
        name: JsonCache(CACHE_DIR / f"{name}.json") for name in ("embeddings", "rerank", "answers")
    }
    plan = make_plan(questions, open_pipeline(settings, store, history, http, caches, live=False))
    print(render_plan(plan, len(questions)), flush=True)
    if plan.groq and not args.yes and not confirmed():
        print("Not started. Nothing was sent.")
        return 0

    pipeline = open_pipeline(settings, store, history, http, caches, live=True)
    results = run_all(questions, captions, pipeline)
    other_set = "" if is_golden(args.questions) else args.questions.name
    report = render_report(results, len(everything), settings, pipeline.llm, other_set)
    # A sample must not replace the report on the full set.
    stem = args.out if len(questions) == len(everything) else f"{args.out}_sample"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{stem}.md").write_text(report, encoding="utf-8")
    (RESULTS_DIR / f"{stem}_hand_check.md").write_text(render_hand_check(results), encoding="utf-8")
    print(report)
    return 0


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    try:
        settings = load_settings()
        client = open_client(settings)
    except (ConfigError, StoreError) as exc:
        print(f"Error: {exc}")
        return 1
    try:
        with httpx.Client(timeout=TIMEOUT_S) as http:
            return run(args, settings, ChunkStore(client), HistoryStore(client), http)
    except (EvalStopped, ConfigError) as exc:
        print(f"Stopped: {exc}")
        return 1
    except QDRANT_ERRORS as exc:
        print(f"Stopped: Qdrant {type(exc).__name__}")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
