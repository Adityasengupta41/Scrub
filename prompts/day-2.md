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

Step 2.3 found two problems, both on Hindi captions:

- Questions typed in Roman letters (Hinglish, Banglish) find nothing by keyword, because the captions write the same words in Devanagari ("window" against "विंडो"). Both misses at Hit@5, q26 and q30, are in this group.
- Cloudflare reranking scored worse than no reranking (24 against 27 at Hit@5).

First, read the two missed questions and put each in a group: wrong language or script, chunk too long or short, captions misheard a word, or a mistake in my golden set. **Never edit the golden set yourself.** Tell me which lines look wrong.

### How to judge a change

Hit@5 is already 28 of 30, so it has no room left to show a gain. Judge each change by:

- Hit@1, Hit@3 and MRR@10 overall,
- the "Roman letters on Hindi captions" group,
- whether q26 and q30 move into the top 5.

Keep a change only if it helps on these **and** no question that is in the top 5 today drops out of it. Otherwise undo it.

### Experiments, one at a time, in this order

Re-run the retrieval evaluation after each one.

1. **Cross-script keywords.** In `text.py`, add a small dictionary that maps common programming and DSA terms between Roman letters and Devanagari: window/विंडो, array/एरे, sum/सम, pointer/पॉइंटर, length/लेंथ, high/हाई, low/लो and similar. Use it for keyword search only, on both the question and the chunk side, so a Roman word and its Devanagari spelling become the same token. **Build the list from a general set of terms, not from the words in the golden questions,** so the result is not tuned to the test. Raise `INDEX_VERSION` and index the three videos again, since chunk tokens change.
2. **Reranker candidates: 10, 20 and 30.** Report Jina tokens per question for each. The free key has 10M tokens in total, and each question used about 10,800 at 20 candidates.
3. **Chunk length: 45, 60 and 90 seconds.** Only if 1 and 2 leave misses. This means indexing all three videos again.

### Reranker fallback

Change the live fallback: when Jina fails, keep the hybrid order and record `reranked_by` as `none`. Do not use Cloudflare reranking in the live path, because it measured worse than no reranking. Keep the `CloudflareReranker` class and its row in the evaluation, so the decision stays visible.

### Held-out questions

`evals/holdout.jsonl` holds questions I wrote without reading the captions. **Do not open it, use it or look at its results while tuning.** After the final choice is made, run the retrieval evaluation on it once and report those numbers separately, next to the golden-set numbers. If the file does not exist yet, skip this and tell me.

### Record everything

Write every attempt to `evals/EXPERIMENTS.md`, including the ones you undo, with their numbers and Jina tokens. State plainly that the experiments were tuned and measured on the same 30 golden questions, of which 10 were checked by a person, and that only the held-out set was not used for tuning. This file is strong interview material.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the before and after table, the held-out numbers if the file exists, and the Jina tokens per question for the final setup. Commit message `perf: tune retrieval from evaluation results`.

Last, ask before running `git tag day-2` and pushing.
