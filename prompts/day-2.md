# Day 2: hybrid search, reranker, retrieval evaluation

Follow `CLAUDE.md`. Do only the step I name, then stop at its checkpoint. After writing each file, review your own code as described under "Self-review" in `CLAUDE.md`, and fix what you find before moving on.

Result of the day: a table that shows how much each part of retrieval helps, measured on my golden set. No step today calls Groq, so you can run the evaluation as often as needed.

Before Step 2.1, check that `evals/golden.jsonl` exists, that every `video_id` in it is indexed, and that every question with `"covered": true` has a `gold_start` and `gold_end`. If not, stop and tell me which are missing. Never fill in times yourself.

---

## Step 2.1: Hybrid search

`retrieval.py`, `search(video_id, question, mode, limit=20)` with mode `dense`, `sparse` or `hybrid`.

Hybrid runs both searches inside one Qdrant call and merges them with reciprocal rank fusion:

```python
client.query_points(
    "ytrag_chunks",
    prefetch=[
        Prefetch(query=dense, using="dense", filter=only_this_video, limit=20),
        Prefetch(query=SparseVector(indices=idx, values=[1.0] * len(idx)),
                 using="sparse", filter=only_this_video, limit=20),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=limit,
    with_payload=True,
)
```

- The `video_id` filter goes inside **both** prefetches. An answer must never come from another video.
- If the question has no usable tokens, run dense only.
- Return the question's dense vector too. The semantic cache reuses it on Day 3, which saves an embedding call.

**Tests:** results never leave the chosen video, an exact rare word is found by `sparse`, a Hindi query matches a Hindi chunk, an empty question is rejected.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** `uv run ytrag search <video-id> "<question>" --mode hybrid` prints rank, score, time range and the first 80 characters. Show me three real questions. Commit message `feat: add hybrid search`.

---

## Step 2.2: Reranker

In `clients.py`, a `Reranker` with `rerank(question, texts) -> list[float]`, one score per text in the original order.

- `JinaReranker` (main): `jina-reranker-v3.5`. The reply returns results with an `index` and a relevance score. Map scores back by `index`, because the order changes.
- `CloudflareReranker` (fallback): `@cf/baai/bge-reranker-base`, body `{"query": ..., "contexts": [{"text": ...}]}`. Check the reply shape with one real call.
- If Jina fails twice or its quota is finished, use the fallback. If both fail, keep the hybrid order. Every result records `reranked_by` as `jina`, `cloudflare` or `none`.
- The two models score on different scales, so any score threshold must be stored per model.

`retrieve(video_id, question)`: hybrid top 20, rerank, keep the top 5.

**Tests** with fakes: scores map back correctly when the reply is shuffled, and each failure path.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the top 5 before and after reranking for three questions, side by side. Commit message `feat: add reranker with fallback`.

---

## Step 2.3: Retrieval evaluation

`evals/run_retrieval.py` runs the covered golden questions through four setups: `dense`, `sparse`, `hybrid`, `hybrid + rerank`.

A chunk is correct if it overlaps `gold_start`–`gold_end`, or any extra range in `gold_extra` (a list of `[start, end]` pairs, for topics the lecturer explains more than once).

| Metric | Meaning |
|---|---|
| Hit@1, Hit@3, Hit@5 | Is a correct chunk in the top 1, 3, 5? |
| MRR@10 | How high does the first correct chunk rank? |
| p50 and p95 latency | Typical and slow response time |

- Also break results down by language.
- Cache embedding and reranker replies in `evals/.cache/`, so a second run costs no quota. Leave cached calls out of the latency numbers.
- Write `evals/results/retrieval.json` and `retrieval.md`, with the date, model names and question count.
- List every question that `hybrid + rerank` misses at Hit@5, with what it returned instead.
- The times were set by a model reading the captions (`labelled_by`). State in the report how many questions have `"human_checked": true`, and never describe the set as human-labelled unless they all do.
- Put the metric functions in `evals/metrics.py` and unit-test them on small hand-worked cases.

Report the numbers as they are. If reranking makes something worse, say so. With 30 questions, one question is about 3 points, so do not describe a gap of one or two questions as an improvement.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the table and the missed questions. Commit message `feat: add retrieval evaluation`.

---

## Step 2.4: Fix what the evaluation shows

Read the missed questions and put each in a group: wrong language or script, chunk too long or short, captions misheard a word, or a mistake in my golden set. **Never edit the golden set yourself.** Tell me which lines look wrong.

Then try at most three changes, one at a time, re-running the evaluation each time. Likely ones:

1. Chunk length: 45, 60 or 90 seconds.
2. Candidates sent to the reranker: 10, 20 or 30.
3. Hinglish questions against Hindi captions, if that group scores clearly lower: add a small dictionary in `text.py` that maps common terms between scripts (`सर्च` and `search`) for keyword search only.

Keep a change only if it helps by three or more questions overall without hurting a language group. Otherwise undo it. Record every attempt, including failures, in `evals/EXPERIMENTS.md`. This file is strong interview material.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the before and after table. Commit message `perf: tune retrieval from evaluation results`.

Last, ask before running `git tag day-2` and pushing.
