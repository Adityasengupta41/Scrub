# Retrieval experiments (Day 2, Step 2.4)

Every attempt is listed here, including the ones that were undone.

## Read this first: what these numbers can and cannot show

- All experiments were tuned and measured on the **same 30 covered golden questions**. A change
  that wins here may partly fit these 30 questions rather than retrieval in general.
- The gold times were set by a model reading the captions (`claude_from_captions`). **10 of the
  30** have been checked by a person. This is not a human-labelled set.
- Only `evals/holdout.jsonl` was kept out of tuning. It was not opened, run or looked at until
  the final setup was chosen (see the end of this file).
- With 30 questions, one question is 3.3 points. A gap of one or two questions is noise. The
  "Roman letters on Hindi captions" group has only 8 questions, so its numbers move a lot for
  one question.
- Re-indexing with no change at all moved one question (q29, rank 3 → 2 after Jina) because
  the chunk embeddings came back very slightly different. That is the noise floor of a re-index.

## How a change was judged

Hit@5 was already 28 of 30, so it has no room to show a gain. A change was kept only if it
helped on Hit@1, Hit@3 and MRR@10 overall, on the "Roman letters on Hindi captions" group, and
on whether q26 and q30 moved into the top 5, **and** no question in today's top 5 dropped out.

Setup columns below are `hybrid + rerank` (Jina), the path the app uses, unless marked.
"Roman" is the group of 8 Hinglish or Banglish questions on Hindi captions.

## The two misses before tuning

| Id | Question | Group | Why |
|---|---|---|---|
| q26 | window slide korar por notun sum kivabe ber kore? (Banglish) | Wrong language or script | The gold chunks say "विंडो स्लाइड", "सम" in Devanagari; the question's Roman words share no keyword with them, and dense ranks other window chunks higher. Gold times look right. |
| q30 | window ki length high minus low plus one kyun hoti hai? (Hinglish) | Wrong language or script | The gold span says "लेंथ निकलेगा एंड माइनस स्टार्ट + 1". Same script gap. Gold times look right. |

Two notes for the owner of the golden set (not edited):

- **q30:** the literal phrase "हाई माइनस लो प्लस वन" is spoken at 3843–3850 s, just after
  `gold_end` 3838. It does not change any score today (the chunk that covers it also overlaps the
  gold span), but `gold_end` of about 3850 would match the question's wording more closely.
- **q26:** at 33:26–34:23 (2006–2063 s) the lecturer also explains the window sliding with
  "स्लाइड हो गया। विंडो आपका स्लाइड हो गया"; Jina ranked it 3rd. Whether that span answers "how is
  the new sum found" is your call; it is not in `gold_extra` today.

## Baseline (start of Step 2.4)

60 s chunks, 20 candidates, no cross-script keywords.

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Roman H@1 / H@3 / H@5 · MRR | q26 | q30 | Jina tokens / question |
|---|---|---|---|---|---|---|---|---|
| hybrid | 18 | 24 | 27 | 0.73 | 0 / 3 / 5 · 0.26 | — | — | |
| hybrid + rerank | 19 | 28 | 28 | 0.77 | 3 / 6 / 6 · 0.54 | — | — | 10,776 |
| hybrid + Cloudflare rerank | 16 | 21 | 24 | 0.65 | 1 / 2 / 3 · 0.24 | — | — | |

"—" means not in the top 20 candidates.

## Experiment 1: cross-script keywords — undone

A dictionary of about 110 general programming and DSA terms in `text.py` mapping each
Devanagari spelling to its Roman one (window/विंडो, array/एरे, sum/सम, pointer/पॉइंटर, ...),
used for keyword search only, on both the question and the chunk side. Words whose Devanagari
spelling is also everyday Hindi (key/की, in/इन, end/एंड, row/रो, one/वन, to/टू) were left out.
The list was written from a general vocabulary, not from the golden questions, but the example
terms in the task (window, sum, length, high, low) themselves come from q26 and q30, so the list
is not fully independent of the test. INDEX_VERSION was raised and all videos re-indexed.

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Roman | q26 | q30 | Jina tokens / q |
|---|---|---|---|---|---|---|---|---|
| sparse, before | 11 | 14 | 15 | 0.41 | 0 / 0 / 0 · 0.00 | — | — | |
| sparse, after | 12 | 17 | 21 | 0.51 | 0 / 3 / 3 · 0.20 | 8 | 2 | |
| hybrid + rerank, before | 19 | 28 | 28 | 0.77 | 3 / 6 / 6 · 0.54 | — | — | 10,776 |
| hybrid + rerank, after | 17 | 27 | 28 | 0.75 | 1 / 5 / 6 · 0.42 | 8 | **3** | 10,741 |

Keyword search alone improved a lot, and q30 moved into the top 5. But the app's path got worse
on Hit@1, MRR and the Roman group, and **q22 dropped out of the top 5** (rank 1 → 6). Probable
cause: in a DSA video "array" (एरे) is in almost every chunk, but Qdrant computes IDF over the
whole collection, where the Devanagari spelling is rare (only the Hindi videos have it), so it
gets a high weight. Questions that mention "array" then pull in general array chunks, and these
push better candidates out of the 20 the reranker sees.

**Decision: undone** (code reverted, videos re-indexed with the old tokens). Jina tokens spent:
270,611.

## Experiment 2: reranker candidates 10, 20, 30 — kept at 20

60 s chunks, no cross-script keywords.

| Candidates | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Roman | q26 | q30 | Dropped out of top 5 | Jina tokens / q |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 19 | 26 | 28 | 0.75 | 2 / 4 / 6 · 0.41 | — | — | none | 5,496 |
| **20** | 19 | 28 | 28 | 0.77 | 3 / 6 / 6 · 0.54 | — | — | | 10,775 |
| 30 | 19 | 28 | 28 | 0.77 | 2 / 6 / 6 · 0.48 | 14 | — | none | 16,091 |

10 halves the tokens but loses two questions at Hit@3 and drops the Roman group's MRR. 30 is
the same overall, slightly worse on the Roman group, and costs 50% more. **Decision: keep 20.**

Side note: Cloudflare reranking did much better with 10 candidates (Hit@1 20, Hit@5 27,
MRR 0.75) than with 20 (16, 24, 0.65). It still is not used in the live path.

Jina tokens spent: 164,876 (10) + 482,734 (30).

## Experiment 3: chunk length 45, 60, 90 seconds — 45 s chosen, see the caveat

Run because q26 and q30 were still missed after experiments 1 and 2. 20 candidates, 10 s
overlap, all videos re-indexed for each length.

| Chunk | Chunks (3 golden videos) | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Roman | q26 | q30 | Dropped out of top 5 | Jina tokens / q |
|---|---|---|---|---|---|---|---|---|---|---|
| **45 s** | 418 | **24** | 27 | 28 | **0.85** | 3 / 5 / 6 · 0.52 | 7 | — | none | 8,140 |
| 60 s | 293 | 19 | 28 | 28 | 0.77 | 3 / 6 / 6 · 0.54 | — | — | | 10,775 |
| 90 s | 184 | 22 | 26 | 27 | 0.80 | 2 / 5 / 5 · 0.41 | 10 | — | q20 | 15,917 |

- **90 s:** q20 dropped out of the top 5 and the Roman group got worse. Undone.
- **45 s:** Hit@1 rose by 5 questions (17 points), which is more than noise. MRR@10 rose from
  0.77 to 0.85, nothing dropped out of the top 5 after Jina, and tokens fell by a quarter.
  The Roman group is flat (one question at Hit@3, 0.02 MRR), and q26 and q30 are still outside
  the top 5 (q26 is now 7th).
- **Caveat:** without reranking, 45 s is worse. Plain hybrid goes from 18 / 24 / 27 · 0.73 to
  16 / 25 / 26 · 0.69, and **q20 and q27 drop out of the hybrid top 5**. The app shows plain
  hybrid order whenever Jina fails, so on that path 45 s chunks would fail the "nothing drops
  out" rule.

Jina tokens spent: 244,186 (45 s) + 477,523 (90 s).

## Live reranker fallback

The live path no longer falls back to Cloudflare. When Jina fails twice (or once with a
non-retryable error such as a finished quota), the app keeps the hybrid order and records
`reranked_by: none`. Reason: Cloudflare reranking measured worse than no reranking at the
candidate count the app uses (Hit@5 24 against 27 at 60 s; 26 against 26 at 45 s, with lower
Hit@1 and MRR than Jina). `CloudflareReranker` and its evaluation row stay, so the decision
stays visible.

## Final setup

45 s chunks (10 s overlap), hybrid top 20, Jina rerank, keep 5. No cross-script keywords.
INDEX_VERSION 3.

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Before: hybrid + rerank, 60 s | 63% (19/30) | 93% (28/30) | 93% (28/30) | 0.77 | 1491 | 3576 |
| After: hybrid + rerank, 45 s | 80% (24/30) | 90% (27/30) | 93% (28/30) | 0.85 | 1143 | 2391 |

Jina tokens per question: **8,141** (was 10,776). At that rate the 10M-token free key covers about
1,200 questions; this step's experiments used about 1.7M of it.

**Known trade-off, accepted by the project owner:** on plain hybrid order, 45 s chunks drop q20
and q27 out of the top 5 (hybrid alone: Hit@5 27 → 26, MRR 0.73 → 0.69). The app shows plain
hybrid order whenever Jina fails, for example when the free key's tokens run out, so in that
state retrieval is somewhat worse than it would be with 60 s chunks. 45 s was chosen because it
is clearly better on the normal path with Jina.

Still missed at Hit@5: q26 (rank 7) and q30 (not in the top 20). Both are the script gap; the
one change aimed at it (experiment 1) was undone because it hurt other questions.

## Held-out questions

Run once, on the final setup, after it was chosen. Full report: `results/retrieval_holdout.md`.

The held-out set is 11 covered questions (of 13), **all Hinglish or Banglish on Hindi captions**,
so it tests only the hardest group. **0 of 11** have `human_checked: true`. With 11 questions, one
question is 9 points.

| Setup | Held-out (11) Hit@1 / H@3 / H@5 · MRR | Golden Roman group (8) | Golden all (30) |
|---|---|---|---|
| hybrid | 4 / 6 / 7 · 0.50 | 0 / 3 / 4 · 0.24 | 16 / 25 / 26 · 0.69 |
| hybrid + rerank (app) | 2 / 6 / 7 · 0.36 | 3 / 5 / 6 · 0.52 | 24 / 27 / 28 · 0.85 |
| hybrid + Cloudflare rerank | 2 / 3 / 7 · 0.31 | 1 / 2 / 4 · 0.28 | 19 / 23 / 26 · 0.72 |

Jina tokens per question: 12,776 (higher than golden; Hindi caption chunks are longer in tokens).

What it shows, plainly:

- On held-out Roman-letter questions the app finds a correct chunk in the top 5 for 7 of 11
  (64%), against 6 of 8 (75%) for the same group in the golden set.
- **On the held-out set, Jina reranking made the top of the list worse than plain hybrid**
  (Hit@1 2 against 4, MRR 0.36 against 0.50; Hit@5 equal). In the golden set it helped this
  group. The gap is two questions, so it is within noise, but it does not confirm the golden
  set's gain either.
- Keyword search is almost useless on this group (1 of 11 at Hit@5), which is the script gap
  from q26 and q30 again. It is the main open problem for Hindi videos.
- Results were looked at only after the final choice; nothing was changed because of them.
