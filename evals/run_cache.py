"""Find the cache's similarity threshold from question pairs labelled same or different.

Run: uv run python -m evals.run_cache [--set main|unlisted]

A pair hits when its similarity reaches the threshold and the guard lets it through. Embeddings
are cached in evals/.cache/, so a second run costs no quota.
"""

import argparse
import io
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

from evals.run_retrieval import CACHE_DIR, CachedEmbedder, EvalStopped, JsonCache, _read_rows
from ytrag.cache import CACHE_THRESHOLD
from ytrag.clients import TIMEOUT_S, CloudflareEmbedder, ProviderError
from ytrag.config import ConfigError, load_settings
from ytrag.guard import may_share_answer, normalize_question
from ytrag.ingest import Embedder
from ytrag.text import detect_language

PAIRS_PATH = Path(__file__).parent / "cache_pairs.jsonl"
# The unlisted set has contrasts that are not in the guard's word lists. It measures what the
# guard misses, so never add its words to the guard. It is no longer unseen data: the 0.93
# threshold and the general word-order rule were both chosen after seeing its results.
PAIR_SETS = {"main": PAIRS_PATH, "unlisted": PAIRS_PATH.with_name("cache_pairs_unlisted.jsonl")}
THRESHOLDS = tuple(percent / 100 for percent in range(80, 99))


@dataclass(frozen=True)
class Pair:
    id: str
    a: str
    b: str
    same: bool


@dataclass(frozen=True)
class ScoredPair:
    pair: Pair
    similarity: float
    guard_passes: bool

    def hits(self, threshold: float) -> bool:
        return self.guard_passes and self.similarity >= threshold


@dataclass(frozen=True)
class Row:
    threshold: float
    correct: int
    wrong: int
    wrong_without_guard: int


def load_pairs(path: Path) -> list[Pair]:
    """The pairs, refused unless a person has checked every label."""
    rows = _read_rows(path)
    if not rows:
        raise EvalStopped(f"{path.name} has no pairs.")
    unchecked = [str(row.get("id", "?")) for row in rows if row.get("human_checked") is not True]
    if unchecked:
        raise EvalStopped(f"Labels not checked by a person yet: {', '.join(unchecked)}")
    pairs = []
    for row in rows:
        if not isinstance(row.get("same"), bool) or not row.get("a") or not row.get("b"):
            raise EvalStopped(f"Pair {row.get('id', '?')} needs a, b and same (true or false).")
        pairs.append(Pair(str(row.get("id", "?")), row["a"], row["b"], row["same"]))
    for pair in pairs:
        # Such pairs never reach the similarity check, so they would say nothing about it.
        if detect_language(pair.a) != detect_language(pair.b):
            raise EvalStopped(f"Pair {pair.id}: the two questions are detected as two languages.")
        if normalize_question(pair.a) == normalize_question(pair.b):
            raise EvalStopped(f"Pair {pair.id}: the two questions are an exact match.")
    return pairs


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    size = (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    return dot / size if size else 0.0


def score_pairs(pairs: Sequence[Pair], embedder: Embedder) -> list[ScoredPair]:
    scored = []
    for pair in pairs:
        a, b = embedder.embed([pair.a, pair.b])
        scored.append(ScoredPair(pair, cosine(a, b), may_share_answer(pair.a, pair.b)))
    return scored


def threshold_table(scored: Sequence[ScoredPair]) -> list[Row]:
    return [
        Row(
            threshold,
            correct=sum(s.pair.same and s.hits(threshold) for s in scored),
            wrong=sum(not s.pair.same and s.hits(threshold) for s in scored),
            wrong_without_guard=sum(not s.pair.same and s.similarity >= threshold for s in scored),
        )
        for threshold in THRESHOLDS
    ]


def best_threshold(rows: Sequence[Row]) -> float | None:
    """The lowest threshold with no wrong hit, or None if every one has some."""
    return min((row.threshold for row in rows if row.wrong == 0), default=None)


def render(scored: Sequence[ScoredPair], rows: Sequence[Row]) -> str:
    same = sum(s.pair.same for s in scored)
    lines = [
        f"{same} pairs that mean the same, {len(scored) - same} that differ.",
        "",
        "| Threshold | Correct hits | Wrong hits | Wrong hits without the guard |",
        "|---|---|---|---|",
        *(
            f"| {r.threshold:.2f} | {r.correct} | {r.wrong} | {r.wrong_without_guard} |"
            for r in rows
        ),
        "",
        "| Pair | Label | Similarity | Guard |",
        "|---|---|---|---|",
    ]
    for s in sorted(scored, key=lambda s: s.similarity, reverse=True):
        label = "same" if s.pair.same else "different"
        guard = "passes" if s.guard_passes else "rejects"
        lines.append(f"| {s.pair.id} | {label} | {s.similarity:.3f} | {guard} |")
    best = best_threshold(rows)
    chosen = "none" if best is None else f"{best:.2f}"
    lines += ["", f"Lowest threshold with zero wrong hits: {chosen} (now {CACHE_THRESHOLD:.2f})"]
    wrong = [
        f"{s.pair.id} ({s.similarity:.3f})"
        for s in scored
        if not s.pair.same and s.hits(CACHE_THRESHOLD)
    ]
    lines.append(f"Wrong hits at {CACHE_THRESHOLD:.2f}: {', '.join(wrong) or 'none'}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m evals.run_cache")
    parser.add_argument("--set", dest="pair_set", choices=PAIR_SETS, default="main")
    path = PAIR_SETS[parser.parse_args(argv).pair_set]
    try:
        pairs = load_pairs(path)
        settings = load_settings()
        account = settings.require("cloudflare_account_id")
        token = settings.require("cloudflare_api_token")
        with httpx.Client(timeout=TIMEOUT_S) as http:
            embedder = CachedEmbedder(
                CloudflareEmbedder(account, token, settings.embed_model, http),
                settings.embed_model,
                JsonCache(CACHE_DIR / "embeddings.json"),
            )
            scored = score_pairs(pairs, embedder)
    except (EvalStopped, ConfigError, ProviderError, OSError) as exc:
        print(f"Stopped: {exc}")
        return 1
    print(render(scored, threshold_table(scored)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
