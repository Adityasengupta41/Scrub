# ytrag

Paste a YouTube tutorial URL, ask a question in English, Hindi, Bengali, Hinglish or Banglish (Bengali in Roman letters), and get a 2–4 sentence summary, a timestamp, and the video playing from that moment. If the video does not cover the question, say so. The summary always uses the language and script of the question: "Binary search ka matlab kya hai?" gets an answer in the same Roman-letter Hinglish, never in Devanagari. "Binary search mane ki?" gets Roman-letter Banglish.

## Rules that never bend

1. **Code makes timestamps, models never do.** The LLM sees transcript lines as `[L123] text` with no times, and returns line numbers only. `timestamps.py` turns line numbers into seconds using the stored transcript. Never add a time from the stored transcript (a line's start or end, or a clock label made from them) to an LLM prompt, and never put a time field in an LLM output schema. Times that are spoken in the captions or typed by the user are ordinary text and may reach the model.
2. **No evidence, no answer.** An answer with no valid cited line becomes "Not covered in this video".
3. **Never commit, tag or push without my yes.** Follow the commit protocol below every time.
4. **Never open, print or edit `.env`.** Read settings through `config.py`. If a key is missing, tell me its name and I will add it.
5. **Only use the virtual environment.** Run Python through `uv run ...`. Add packages with `uv add ...`. Never use bare `pip install` or the Anaconda Python.
6. **Do only the step I named,** then stop at its checkpoint. Do not start the next step or build the frontend unless I ask.

## Self-review: every time you write code

This is a safety net for your own mistakes. Do it yourself, in this session. It is **not** the code-improver agent.

**After each file you create or change,** read it again from disk, top to bottom, and check:

1. It does what the step asked, with nothing missing and nothing extra.
2. Every import, function and argument I use really exists, with that name. If unsure about a library call, check the installed package instead of guessing.
3. Empty input, missing values and failed network calls are handled.
4. The callers of anything I changed still work.
5. No rule in "Rules that never bend" is broken.
6. No leftover TODO, debug print, fake value or hard-coded key.

**Before the checkpoint,** read all the step's changes once more as a set, then run ruff and the tests. Check that the tests would really fail if the code were wrong.

Fix what you find straight away, then check the fix. Stay inside the code from this step. If you notice a problem elsewhere, tell me and leave it alone. Do not weaken or delete a test to make it pass.

Report it in one to three lines at the checkpoint, for example: `Self-review: 4 files. Fixed: missing timeout in clients.py. Unsure about: nothing.` Always say what you are unsure about.

## Commit protocol

1. Finish the self-review. Run `uv run ruff check .` and `uv run pytest -q`. If either fails, fix it first.
2. Run `git status --short` and `git diff --stat`.
3. Show me the exact files to be committed, the commit message, and one plain sentence on what each git command does (I am new to git).
4. Ask: **"Commit these files? (yes / no)"** and end your turn. Do not run `git add` yet.
5. After my yes: `git add <each file by name>`, then `git commit -m "<message>"`. Never `git add .`, `git add -A` or `git commit -a`.
6. Pushing is a separate question: **"Push to GitHub? (yes / no)"**

A yes covers that one commit only. Type git commands plainly (`git commit ...`, not `git -C ... commit`).

## Environment

Windows, Command Prompt, uv, Python 3.13, `.venv` in the project root. Package code is in `src/ytrag/`, tests in `tests/`, evaluation in `evals/`.

## Stack (do not swap without asking)

| Job | Choice |
|---|---|
| Transcripts | `youtube-transcript-api` |
| Dense embeddings | Cloudflare Workers AI `@cf/baai/bge-m3`, 1024 dimensions |
| Keyword vectors | Own tokenizer in `text.py`, Qdrant sparse vectors with IDF |
| Vector store | Qdrant: `:memory:` in tests, local folder for Days 1–3, Cloud from Day 4 |
| Reranker | Jina API `jina-reranker-v3.5`. No fallback reranker: if Jina fails, keep the hybrid order and set `reranked_by` to `none` (Cloudflare reranking measured worse than none) |
| LLM | Groq `openai/gpt-oss-120b`, strict JSON schema |
| API | FastAPI |

No torch, transformers or sentence-transformers: the live server has 512 MB of RAM.

## Limits to design around

Groq free plan: 10 requests/minute, 100 requests/day, 8,000 tokens/minute, 200,000 tokens/day. One question uses at most one LLM call, with under 3,500 input tokens. The only exception is one retry when the summary comes back in the wrong script. Tests never call a real API.

## Code style

Type hints on every function. Small functions, one job each. Network clients sit behind a small class so tests can pass a fake. Catch specific exceptions, never bare `except`. Comments only for a reason the code cannot show. No unused options or speculative abstractions.

## The code-improver agent

Only I start it. Never run it on your own, and never use it in place of the self-review. If you think a run is worthwhile, say so in one sentence and carry on.

When I do run it: show me its full report, unshortened. Ask which IDs to apply and end your turn. Only after I answer, call it again with `APPLY: <those IDs>` and paste those suggestions in full, since it does not remember its first run.
