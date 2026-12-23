# Scrub (ytrag)

Paste a YouTube tutorial, ask in English, Hindi, Bengali, Hinglish or Banglish, and jump to the exact
moment that answers it.

**Try it: <https://ytrag-9x46.onrender.com>** (the first visit can take about a minute to wake the server)

![An answer in Scrub: a short summary, the moment it comes from, and the video playing from there](docs/screenshot.png)

## How an answer is made

1. **Hybrid search.** The transcript is cut into chunks of about 45 seconds. Keywords and meaning
   (`bge-m3` embeddings) are searched together, and the best 20 chunks go on.
2. **Reranking.** Jina's reranker reads the question next to each chunk and keeps the best 5. If Jina is
   down, the search order is kept.
3. **One LLM call.** `gpt-oss-120b` on Groq sees the chunks as numbered lines, without times. It writes
   2 to 4 sentences and names the lines they come from.
4. **Timestamps.** Code looks up those lines in the stored transcript and turns them into the moment to
   play.

If the video does not cover the question, the answer is "Not covered in this video".

Answers are kept in a semantic cache: the same question, or one that means the same, is answered again
without the LLM.

## What makes it different

- **Code makes the timestamps, never the model.** The model cannot invent a time: it never sees the
  transcript's times and cannot return one, only line numbers that are checked against the transcript.
- **Honest refusals.** An answer that cites no real line of the transcript is not shown.
- **Five language styles, each in its own script.** "Binary search ka matlab kya hai?" is answered in
  Roman-letter Hinglish, not in Devanagari, and "Binary search mane ki?" in Roman-letter Banglish.

## The flow

```mermaid
flowchart TD
    subgraph add["Adding a video"]
        link["YouTube link"] --> yt["Captions from YouTube"]
        yt -- "YouTube blocks the server" --> supadata["Captions from Supadata"]
        supadata -- "that fails too" --> paste["The visitor pastes the transcript"]
        yt --> chunks["Chunks of about 45 s"]
        supadata --> chunks
        paste --> chunks
        chunks --> qdrant[("Qdrant: keywords and embeddings")]
    end
    subgraph ask["Asking a question"]
        question["Question"] --> cache{"Asked before?"}
        cache -- "yes" --> answer["Summary, timestamp, video"]
        cache -- "no" --> search["Hybrid search: 20 chunks"]
        search --> rerank["Jina reranking: top 5"]
        rerank --> llm["One LLM call: summary and line numbers"]
        llm --> covered{"Real lines cited?"}
        covered -- "no" --> refusal["Not covered in this video"]
        covered -- "yes" --> times["Code turns the lines into times"]
        times --> answer
    end
    qdrant --> search
```

## Evaluation

Two sets of questions with known answers. The **golden** set has 40 questions in all five language styles,
on two Hindi videos and one English one; the video covers 30 of them. The **held-out** set has 13
questions, 11 of them covered, and was kept away from all tuning.

**Search:** is a chunk with the right moment among the first 1, 3 or 5? Covered questions only.

| Set | Questions | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| Golden | 30 | 77% (23/30) | 90% (27/30) | 93% (28/30) | 0.83 |
| Held-out | 11 | 18% (2/11) | 55% (6/11) | 64% (7/11) | 0.36 |

**Answers:** the whole path, without the cache.

| Set | Questions | Timestamp within 15 s | Correct refusals | Wrong refusals | Language match | p50 time | p95 time |
|---|---|---|---|---|---|---|---|
| Golden | 40 | 87% (26/30) | 90% (9/10) | 3% (1/30) | 100% (30/30) | 2.4 s | 4.1 s |
| Held-out | 13 | 55% (6/11) | 100% (2/2) | 9% (1/11) | 100% (10/10) | 2.8 s | 3.5 s |

What these numbers can and cannot show:

- **The labels are mostly not human.** A model set the golden labels from the captions, and a person checked
  10 of the 40 by ear.
- **The golden scores are optimistic.** The chunk length and the rule for where a moment starts were tuned on
  the golden set. So was most of the cache's similarity threshold: 18 of its 30 question pairs use golden
  questions.
- **The held-out set is the hard case:** only Hinglish and Banglish questions, all on Hindi captions. One of
  its labels (h03) was corrected after the run, as
  [its report](evals/results/answers_holdout.md#label-corrected-after-the-run) describes.
- **The gap between the two sets is mostly search,** which is the next thing to fix: in 4 of the 5 held-out
  questions that went wrong, no right chunk was among the 5 that the LLM saw.
- **The sets are small.** One question is about 3 points in the golden set and 9 in the held-out set.
- **The times** were measured on a laptop with a local database. The live site is slower.

The full reports are in [`evals/results/`](evals/results), and every tuning attempt, with the ones that were
undone, is in [`evals/EXPERIMENTS.md`](evals/EXPERIMENTS.md).

## Run it locally

You need [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv gets the right Python by itself.

1. Get the code:

   ```
   git clone https://github.com/Adityasengupta41/Scrub.git
   cd Scrub
   uv sync
   ```

2. Copy the settings file. On Windows:

   ```
   copy .env.example .env
   ```

   On macOS or Linux:

   ```
   cp .env.example .env
   ```

3. Open `.env` in an editor and fill in the keys. All of these have a free plan:

   | Name | Where to get it |
   |---|---|
   | `GROQ_API_KEY` | [console.groq.com/keys](https://console.groq.com/keys) |
   | `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` | [dash.cloudflare.com](https://dash.cloudflare.com): the account ID, and an API token that may use Workers AI |
   | `JINA_API_KEY` | [jina.ai/reranker](https://jina.ai/reranker) |
   | `SUPADATA_API_KEY` (optional) | [supadata.ai](https://supadata.ai), for when YouTube blocks your computer |

   Leave the `QDRANT` lines as they are. Videos are then stored in the folder `qdrant_data`.

4. Check the keys. Cloudflare, Jina and Groq should say `OK`, and Qdrant Cloud `SKIPPED`:

   ```
   uv run ytrag doctor
   ```

5. Start the site, then open <http://localhost:8000>:

   ```
   uv run uvicorn ytrag.api:app
   ```

   No videos are ready at first. Paste the link of a video that has captions, and ask.

To run the tests, which need no keys: `uv run pytest -q`. With Node 22 or newer, the page's own tests:
`node --test "frontend/tests/*.test.js"`.

## API

Every route, with example replies: [docs/API.md](docs/API.md).

## Known limits

- **New videos:** YouTube blocks most cloud servers, so the live site gets the captions of new videos
  from [Supadata](https://supadata.ai): 100 new videos a month on Supadata's free plan; after that, new
  videos need a pasted transcript until the next month. Videos that are already added keep working.
  If Supadata fails for a video, it is not asked for that video again for 24 hours. Until then, the
  video needs a pasted transcript.
- **Dubbed videos:** when YouTube blocks the server before it lists the caption languages, Supadata
  picks one. For a dubbed video that can be a dub: the English one of a Hindi tutorial, for example.
  Questions still work in every language, but the lines shown under an answer are then the dub's.
- **Videos without captions** work if you paste the text of an `.srt` or `.vtt` file.
- **Waking up:** after 15 quiet minutes the free server sleeps, and the next visit takes about a minute.
- **New answers:** about 90 a day for the whole site. Questions that were already answered still work.
- **History** belongs to one browser. It does not follow you to another one.
- **The timeline** marks only the parts that search found, not how well every moment fits the question.

## Next

Index an English translation of Hindi captions next to the original, to fix the search misses on Hinglish
and Banglish questions.
