"""Score retrieval on the covered questions of a question set.

Run: uv run python -m evals.run_retrieval [--set golden|holdout] [--candidates N]

Five setups: dense, sparse, hybrid, hybrid + rerank (Jina), hybrid + Cloudflare rerank.
Provider replies are cached in evals/.cache/, so a second run costs no quota.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from evals.metrics import (
    HIT_CUTOFFS,
    MRR_CUTOFF,
    Span,
    Summary,
    first_correct_rank,
    percentile,
    summarize,
)
from ytrag.cli import clock
from ytrag.clients import (
    TIMEOUT_S,
    CloudflareEmbedder,
    CloudflareReranker,
    JinaReranker,
    ProviderError,
)
from ytrag.config import ConfigError, Settings, load_settings
from ytrag.ingest import Embedder
from ytrag.retrieval import CANDIDATES, KEEP, SearchMode, search
from ytrag.store import ChunkStore, Hit, StoreError, open_client
from ytrag.transcript import base_language

EVALS_DIR = Path(__file__).parent
# Question set name -> (file, results file stem). The held-out set is only for the final check.
QUESTION_SETS = {
    "golden": (EVALS_DIR / "golden.jsonl", "retrieval"),
    "holdout": (EVALS_DIR / "holdout.jsonl", "retrieval_holdout"),
}
CACHE_DIR = EVALS_DIR / ".cache"
RESULTS_DIR = EVALS_DIR / "results"

# Jina's free key allows 100K tokens a minute; stay well under it.
JINA_TOKENS_PER_MINUTE = 80_000
RATE_WINDOW_S = 60.0
RATE_LIMIT_WAITS_S = (15.0, 30.0, 60.0, 60.0)

SEARCH_SETUPS: tuple[tuple[str, SearchMode], ...] = (
    ("dense", "dense"),
    ("sparse", "sparse"),
    ("hybrid", "hybrid"),
)
JINA_SETUP = "hybrid + rerank"
CLOUDFLARE_SETUP = "hybrid + Cloudflare rerank"
SETUPS = (*(name for name, _ in SEARCH_SETUPS), JINA_SETUP, CLOUDFLARE_SETUP)
ROMAN_LANGS = ("hinglish", "banglish")
ROMAN_ON_HINDI = "Hinglish or Banglish (Roman letters) on Hindi captions"


class EvalStopped(Exception):
    """The run cannot go on. The message says why and is safe to print."""


@dataclass(frozen=True)
class GoldQuestion:
    id: str
    video_id: str
    question: str
    lang: str
    gold: list[Span]
    human_checked: bool
    labelled_by: str


@dataclass(frozen=True)
class GoldenSet:
    total: int
    covered: list[GoldQuestion]


def _gold_ranges(row: dict) -> list[Span]:
    extra = row.get("gold_extra") or []
    return [(float(row["gold_start"]), float(row["gold_end"]))] + [
        (float(start), float(end)) for start, end in extra
    ]


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise EvalStopped(f"{path.name} line {number} is not valid JSON.") from None
    return rows


def _question(row: dict) -> GoldQuestion:
    return GoldQuestion(
        id=row["id"],
        video_id=row["video_id"],
        question=row["question"],
        lang=row["lang"],
        gold=_gold_ranges(row),
        human_checked=row.get("human_checked") is True,
        labelled_by=str(row.get("labelled_by", "unknown")),
    )


def load_golden(path: Path) -> GoldenSet:
    rows = _read_rows(path)
    covered = [row for row in rows if row.get("covered") is True]
    missing = [
        str(row.get("id", "?"))
        for row in covered
        if row.get("gold_start") is None or row.get("gold_end") is None
    ]
    if missing:
        raise EvalStopped(f"Covered questions without gold_start or gold_end: {', '.join(missing)}")
    try:
        questions = [_question(row) for row in covered]
    except (KeyError, TypeError, ValueError) as exc:
        raise EvalStopped(f"A covered question in {path.name} is malformed: {exc!r}") from None
    return GoldenSet(len(rows), questions)


def cache_key(*parts: object) -> str:
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class JsonCache:
    """A dict saved to one JSON file after every new entry, so paid calls survive a crash."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._data: dict[str, dict] = {}
        if path.exists():
            try:
                self._data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                raise EvalStopped(f"{path} is not valid JSON. Delete it and run again.") from None

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        self._data[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self._path)


@dataclass
class Meter:
    """Time spent inside a cached wrapper, and the live-call time to count instead."""

    spent_s: float = 0.0
    charged_s: float = 0.0
    live_calls: int = 0


class CachedEmbedder:
    """Embeds through the cache. A cached vector is charged the time its live call took."""

    def __init__(self, inner: Embedder, model: str, cache: JsonCache) -> None:
        self._inner = inner
        self._model = model
        self._cache = cache
        self.meter = Meter()

    def embed(self, texts: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        vectors = [self._embed_one(text) for text in texts]
        self.meter.spent_s += time.perf_counter() - started
        return vectors

    def _embed_one(self, text: str) -> list[float]:
        key = cache_key("embed", self._model, text)
        entry = self._cache.get(key)
        if entry is None:
            started = time.perf_counter()
            vector = self._inner.embed([text])[0]
            entry = {"vector": vector, "seconds": time.perf_counter() - started}
            self._cache.put(key, entry)
            self.meter.live_calls += 1
        self.meter.charged_s += entry["seconds"]
        return entry["vector"]


class TokenPacer:
    """Keeps the tokens of the last minute's calls under a budget, from each reply's count."""

    def __init__(
        self,
        budget: int,
        window_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._budget = budget
        self._window_s = window_s
        self._clock = clock
        self._sleep = sleep
        self._spent: deque[tuple[float, int]] = deque()
        # The next call's size is unknown until it replies, so expect the largest one seen.
        self._largest = 0

    def wait_for_room(self) -> None:
        while True:
            now = self._clock()
            while self._spent and self._spent[0][0] <= now - self._window_s:
                self._spent.popleft()
            used = sum(tokens for _, tokens in self._spent)
            if not self._spent or used + self._largest <= self._budget:
                return
            self._sleep(self._spent[0][0] + self._window_s - now)

    def record(self, tokens: int) -> None:
        self._spent.append((self._clock(), tokens))
        self._largest = max(self._largest, tokens)


def retry_rate_limits[T](
    provider: str,
    call: Callable[[], T],
    waits: Sequence[float] = RATE_LIMIT_WAITS_S,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Wait and retry on HTTP 429. Any other failure, or a 429 after the last wait, stops."""
    for wait in waits:
        try:
            return call()
        except ProviderError as exc:
            if exc.status_code != 429:
                raise _stopped(provider, exc) from None
        sleep(wait)
    try:
        return call()
    except ProviderError as exc:
        raise _stopped(provider, exc) from None


def _stopped(provider: str, exc: ProviderError) -> EvalStopped:
    return EvalStopped(f"{provider} failed: {exc}. Stopped without switching to another reranker.")


@dataclass(frozen=True)
class TimedScores:
    scores: list[float]
    seconds: float
    tokens: int | None


class PacedJina:
    def __init__(
        self,
        jina: JinaReranker,
        pacer: TokenPacer,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._jina = jina
        self._pacer = pacer
        self._sleep = sleep

    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        return retry_rate_limits("Jina", lambda: self._once(question, texts), sleep=self._sleep)

    def _once(self, question: str, texts: list[str]) -> TimedScores:
        self._pacer.wait_for_room()
        started = time.perf_counter()
        reply = self._jina.rerank_with_usage(question, texts)
        seconds = time.perf_counter() - started
        if reply.total_tokens is None:
            raise EvalStopped("Jina's reply had no usage.total_tokens, so calls cannot be paced.")
        self._pacer.record(reply.total_tokens)
        return TimedScores(reply.scores, seconds, reply.total_tokens)


class PlainCloudflare:
    def __init__(
        self, reranker: CloudflareReranker, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self._reranker = reranker
        self._sleep = sleep

    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        return retry_rate_limits(
            "Cloudflare", lambda: self._once(question, texts), sleep=self._sleep
        )

    def _once(self, question: str, texts: list[str]) -> TimedScores:
        started = time.perf_counter()
        scores = self._reranker.rerank(question, texts)
        return TimedScores(scores, time.perf_counter() - started, None)


@dataclass
class CachedReranker:
    inner: PacedJina | PlainCloudflare
    model: str
    cache: JsonCache
    live_calls: int = 0
    live_tokens: int = 0
    # Tokens of every call, cached or live, so cost per question is known without spending quota.
    tokens_per_call: list[int] = field(default_factory=list)

    def rerank(self, question: str, texts: list[str]) -> TimedScores:
        """Scores in input order, and the seconds the live call took (cached or not)."""
        key = cache_key("rerank", self.model, question, texts)
        entry = self.cache.get(key)
        if entry is None:
            reply = self.inner.rerank(question, texts)
            entry = {"scores": reply.scores, "seconds": reply.seconds, "tokens": reply.tokens}
            self.cache.put(key, entry)
            self.live_calls += 1
            self.live_tokens += reply.tokens or 0
        if entry["tokens"] is not None:
            self.tokens_per_call.append(entry["tokens"])
        return TimedScores(entry["scores"], entry["seconds"], entry["tokens"])


@dataclass(frozen=True)
class Outcome:
    hits: list[Hit]
    rank: int | None  # 1-based rank of the first correct chunk among all candidates
    latency_ms: float


def score_hits(hits: list[Hit], gold: list[Span], latency_s: float) -> Outcome:
    rank = first_correct_rank([(hit.start, hit.end) for hit in hits], gold)
    return Outcome(hits, rank, latency_s * 1000)


def timed_search(
    question: GoldQuestion,
    mode: SearchMode,
    candidates: int,
    store: ChunkStore,
    embedder: CachedEmbedder,
) -> tuple[list[Hit], float]:
    """Hits and seconds, counting the live embedding time instead of the cache read."""
    spent_before, charged_before = embedder.meter.spent_s, embedder.meter.charged_s
    started = time.perf_counter()
    found = search(
        question.video_id, question.question, mode, candidates, store=store, embedder=embedder
    )
    wall = time.perf_counter() - started
    spent = embedder.meter.spent_s - spent_before
    charged = embedder.meter.charged_s - charged_before
    return found.hits, wall - spent + charged


def reorder(hits: list[Hit], scores: list[float]) -> list[Hit]:
    """Best score first; sorted() is stable, so equal scores keep the hybrid order."""
    paired = sorted(zip(hits, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [hit for hit, _ in paired]


def reranked_outcome(
    question: GoldQuestion, hybrid_hits: list[Hit], hybrid_s: float, reranker: CachedReranker
) -> Outcome:
    if not hybrid_hits:
        return score_hits([], question.gold, hybrid_s)
    reply = reranker.rerank(question.question, [hit.text for hit in hybrid_hits])
    return score_hits(reorder(hybrid_hits, reply.scores), question.gold, hybrid_s + reply.seconds)


def run_question(
    question: GoldQuestion,
    candidates: int,
    store: ChunkStore,
    embedder: CachedEmbedder,
    jina: CachedReranker,
    cloudflare: CachedReranker,
) -> dict[str, Outcome]:
    outcomes: dict[str, Outcome] = {}
    for name, mode in SEARCH_SETUPS:
        hits, seconds = timed_search(question, mode, candidates, store, embedder)
        outcomes[name] = score_hits(hits, question.gold, seconds)
    hybrid = outcomes["hybrid"]
    hybrid_s = hybrid.latency_ms / 1000
    outcomes[JINA_SETUP] = reranked_outcome(question, hybrid.hits, hybrid_s, jina)
    outcomes[CLOUDFLARE_SETUP] = reranked_outcome(question, hybrid.hits, hybrid_s, cloudflare)
    return outcomes


@dataclass(frozen=True)
class QuestionResult:
    question: GoldQuestion
    caption_language: str
    outcomes: dict[str, Outcome]


def groups_of(result: QuestionResult) -> list[tuple[str, str]]:
    """(grouping, group) pairs this question counts in."""
    pairs = [
        ("question language", result.question.lang),
        ("caption language", result.caption_language),
    ]
    if result.question.lang in ROMAN_LANGS and result.caption_language == "hi":
        pairs.append(("script", ROMAN_ON_HINDI))
    return pairs


def summary_json(summary: Summary, latencies: list[float] | None = None) -> dict:
    data: dict[str, object] = {"count": summary.count}
    for k in HIT_CUTOFFS:
        data[f"hit@{k}"] = summary.hits[k]
    data[f"mrr@{MRR_CUTOFF}"] = round(summary.mrr, 4)
    if latencies is not None:
        p50, p95 = percentile(latencies, 50), percentile(latencies, 95)
        data["p50_ms"] = round(p50, 1) if p50 is not None else None
        data["p95_ms"] = round(p95, 1) if p95 is not None else None
    return data


def hit_json(hit: Hit) -> dict:
    return {"start": hit.start, "end": hit.end, "text": hit.text[:200]}


def build_report(
    question_set: str,
    golden: GoldenSet,
    results: list[QuestionResult],
    settings: Settings,
    run: dict,
) -> dict:
    covered = golden.covered
    setups = {}
    for setup in SETUPS:
        ranks = [r.outcomes[setup].rank for r in results]
        latencies = [r.outcomes[setup].latency_ms for r in results]
        setups[setup] = summary_json(summarize(ranks), latencies)
    groups: dict[str, dict[str, dict]] = {}
    members: dict[tuple[str, str], list[QuestionResult]] = {}
    for result in results:
        for pair in groups_of(result):
            members.setdefault(pair, []).append(result)
    for (grouping, group), group_results in sorted(members.items()):
        groups.setdefault(grouping, {})[group] = {
            setup: summary_json(summarize([r.outcomes[setup].rank for r in group_results]))
            for setup in SETUPS
        }
    return {
        "date": date.today().isoformat(),
        "models": {
            "embedding": settings.embed_model,
            JINA_SETUP: settings.rerank_model,
            CLOUDFLARE_SETUP: settings.rerank_fallback_model,
        },
        "vector_store": f"qdrant {settings.qdrant_mode}",
        "question_set": question_set,
        "candidates": run["candidates"],
        "kept_after_rerank": KEEP,
        "questions": {
            "in_question_set": golden.total,
            "evaluated_covered": len(covered),
            "human_checked": sum(q.human_checked for q in covered),
            "labelled_by": sorted({q.labelled_by for q in covered}),
        },
        "live_calls_this_run": run["live"],
        "jina_tokens_per_question": run["jina_tokens_per_question"],
        "setups": setups,
        "groups": groups,
        "questions_detail": [
            {
                "id": r.question.id,
                "video_id": r.question.video_id,
                "lang": r.question.lang,
                "caption_language": r.caption_language,
                "question": r.question.question,
                "gold": r.question.gold,
                "setups": {
                    setup: {
                        "rank": outcome.rank,
                        "latency_ms": round(outcome.latency_ms, 1),
                        "top5": [hit_json(hit) for hit in outcome.hits[:KEEP]],
                    }
                    for setup, outcome in r.outcomes.items()
                },
            }
            for r in results
        ],
    }


def _count(hits: int, total: int) -> str:
    share = 100 * hits / total if total else 0.0
    return f"{share:.0f}% ({hits}/{total})"


def _ms(value: float | None) -> str:
    return f"{value:.0f}" if value is not None else "n/a"


def _span(start: float, end: float) -> str:
    return f"{clock(start)}–{clock(end)}"


def _main_table(report: dict) -> list[str]:
    lines = [
        "| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for setup, s in report["setups"].items():
        hits = " | ".join(_count(s[f"hit@{k}"], s["count"]) for k in HIT_CUTOFFS)
        mrr = s[f"mrr@{MRR_CUTOFF}"]
        lines.append(f"| {setup} | {hits} | {mrr:.2f} | {_ms(s['p50_ms'])} | {_ms(s['p95_ms'])} |")
    return lines


def _group_table(groups: dict[str, dict]) -> list[str]:
    header = "| Group | n | " + " | ".join(SETUPS) + " |"
    lines = [header, "|---|---|" + "---|" * len(SETUPS)]
    for group, by_setup in groups.items():
        n = by_setup[SETUPS[0]]["count"]
        cells = [
            f"{s['hit@5']}/{n} · {s[f'mrr@{MRR_CUTOFF}']:.2f}"
            for s in (by_setup[setup] for setup in SETUPS)
        ]
        lines.append(f"| {group} | {n} | " + " | ".join(cells) + " |")
    return lines


def _misses(report: dict) -> list[str]:
    lines: list[str] = []
    for q in report["questions_detail"]:
        outcome = q["setups"][JINA_SETUP]
        if outcome["rank"] is not None and outcome["rank"] <= KEEP:
            continue
        gold = ", ".join(_span(start, end) for start, end in q["gold"])
        rank = outcome["rank"] or f"none in top {report['candidates']}"
        lines.append(
            f"- **{q['id']}** ({q['lang']} on {q['caption_language']} captions) "
            f"{q['question']}  \n  Gold: {gold}. First correct rank: {rank}. Returned:"
        )
        for i, hit in enumerate(outcome["top5"], start=1):
            text = " ".join(hit["text"][:80].split())
            lines.append(f"  {i}. {_span(hit['start'], hit['end'])} {text}")
    return lines or ["None."]


def render_markdown(report: dict) -> str:
    q = report["questions"]
    models = report["models"]
    checked = q["human_checked"]
    total = q["evaluated_covered"]
    labelled = ", ".join(q["labelled_by"])
    if checked == total:
        labels = f"All {total} were checked by a person."
    else:
        labels = (
            f"Gold times were set by a model reading the captions ({labelled}). "
            f"{checked} of {total} have `human_checked: true`; the rest are unchecked, "
            "so this is not a human-labelled set."
        )
    live = report["live_calls_this_run"]
    tokens = report["jina_tokens_per_question"]
    tokens_text = f"{tokens:,.0f}" if tokens is not None else "n/a"
    lines = [
        "# Retrieval evaluation",
        "",
        f"- Date: {report['date']}",
        f"- Questions: {total} covered questions (of {q['in_question_set']} in the "
        f"{report['question_set']} set).",
        f"- Labels: {labels}",
        f"- Embedding: `{models['embedding']}`. Vector store: {report['vector_store']}.",
        f"- `{JINA_SETUP}`: Jina `{models[JINA_SETUP]}`. "
        f"`{CLOUDFLARE_SETUP}`: `{models[CLOUDFLARE_SETUP]}`. "
        "The two never stand in for each other here. The app does not use Cloudflare "
        "reranking, which measured worse than no reranking; its row keeps that visible.",
        f"- Rerank setups score the hybrid top {report['candidates']}; the app keeps the top "
        f"{report['kept_after_rerank']}, so Hit@5 is what the app sees.",
        "- A chunk is correct if it overlaps `gold_start`–`gold_end` or a `gold_extra` range.",
        "- Latency is per question: embedding + Qdrant (+ rerank). A cached call counts the time "
        "its live call took, not the cache read. Waits for rate limits are not counted.",
        f"- Live calls this run: {live['embedding']} embedding, {live['jina']} Jina "
        f"({live['jina_tokens']} tokens), {live['cloudflare']} Cloudflare rerank.",
        f"- Jina tokens per question (mean, cached calls included): {tokens_text}.",
        f"- With {total} questions, one question is about {100 / total:.1f} points. "
        "A gap of one or two questions is noise, not an improvement.",
        "",
        "## All covered questions",
        "",
        *_main_table(report),
        "",
        "## By group",
        "",
        "Each cell: Hit@5 count / group size · MRR@10.",
    ]
    for grouping, groups in report["groups"].items():
        lines += ["", f"### By {grouping}", "", *_group_table(groups)]
    lines += [
        "",
        f"## Missed by `{JINA_SETUP}` at Hit@5",
        "",
        *_misses(report),
        "",
    ]
    return "\n".join(lines)


def caption_languages(store: ChunkStore, video_ids: set[str]) -> dict[str, str]:
    languages: dict[str, str] = {}
    for video_id in sorted(video_ids):
        stored = store.stored_video(video_id)
        if stored is None:
            raise EvalStopped(f"{video_id} is not indexed. Run: uv run ytrag add {video_id}")
        languages[video_id] = base_language(stored.language) if stored.language else "unknown"
    return languages


def evaluate(
    settings: Settings,
    question_set: str,
    golden: GoldenSet,
    candidates: int,
    store: ChunkStore,
    http: httpx.Client,
) -> dict:
    account = settings.require("cloudflare_account_id")
    token = settings.require("cloudflare_api_token")
    jina_key = settings.require("jina_api_key")
    languages = caption_languages(store, {q.video_id for q in golden.covered})

    embedder = CachedEmbedder(
        CloudflareEmbedder(account, token, settings.embed_model, http),
        settings.embed_model,
        JsonCache(CACHE_DIR / "embeddings.json"),
    )
    rerank_cache = JsonCache(CACHE_DIR / "rerank.json")
    pacer = TokenPacer(JINA_TOKENS_PER_MINUTE, RATE_WINDOW_S)
    jina = CachedReranker(
        PacedJina(JinaReranker(jina_key, settings.rerank_model, http), pacer),
        settings.rerank_model,
        rerank_cache,
    )
    cloudflare = CachedReranker(
        PlainCloudflare(CloudflareReranker(account, token, settings.rerank_fallback_model, http)),
        settings.rerank_fallback_model,
        rerank_cache,
    )

    results = []
    for number, question in enumerate(golden.covered, start=1):
        print(f"  {number}/{len(golden.covered)} {question.id}", file=sys.stderr)
        outcomes = run_question(question, candidates, store, embedder, jina, cloudflare)
        results.append(QuestionResult(question, languages[question.video_id], outcomes))
    run = {
        "candidates": candidates,
        "live": {
            "embedding": embedder.meter.live_calls,
            "jina": jina.live_calls,
            "jina_tokens": jina.live_tokens,
            "cloudflare": cloudflare.live_calls,
        },
        "jina_tokens_per_question": mean_or_none(jina.tokens_per_call),
    }
    return build_report(question_set, golden, results, settings, run)


def mean_or_none(values: Sequence[int]) -> float | None:
    return sum(values) / len(values) if values else None


def write_results(report: dict, stem: str) -> str:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(report)
    (RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / f"{stem}.md").write_text(markdown, encoding="utf-8")
    return markdown


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run_retrieval")
    parser.add_argument("--set", dest="question_set", choices=QUESTION_SETS, default="golden")
    parser.add_argument(
        "--candidates",
        type=positive_int,
        default=CANDIDATES,
        help=f"hybrid results the rerankers score (default: {CANDIDATES})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    path, stem = QUESTION_SETS[args.question_set]
    if not path.exists():
        print(f"Error: {path.name} does not exist.")
        return 1
    try:
        golden = load_golden(path)
        settings = load_settings()
        client = open_client(settings)
    except (EvalStopped, ConfigError, StoreError) as exc:
        print(f"Error: {exc}")
        return 1
    try:
        with httpx.Client(timeout=TIMEOUT_S) as http:
            report = evaluate(
                settings, args.question_set, golden, args.candidates, ChunkStore(client), http
            )
    except (EvalStopped, ConfigError, ProviderError) as exc:
        print(f"Stopped: {exc}")
        return 1
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        print(f"Stopped: Qdrant {type(exc).__name__}: {exc}")
        return 1
    finally:
        client.close()
    print(write_results(report, stem))
    return 0


if __name__ == "__main__":
    sys.exit(main())
