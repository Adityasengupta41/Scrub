# Start here

This kit has four day prompts, a code-improver agent, and two files that enforce your rules.

| File | What it does |
|---|---|
| `CLAUDE.md` | Project rules. Claude Code reads it at the start of every session. |
| `.claude/settings.json` | Makes Claude Code itself ask you before `git add`, `commit`, `push` and `tag`, and blocks it from reading `.env`. |
| `.claude/agents/code-improver.md` | The deep pipeline reviewer. It runs only when you start it. |
| `prompts/day-1.md` to `day-4.md` | The build, split into small steps. |

## Set up once

1. Copy everything in this folder into `C:\Users\KIIT\yt_rag_project`. If you already have a `CLAUDE.md` or `.claude\settings.json` there, keep a backup and merge by hand.
2. Create two free API keys. Neither needs a card.
   - **Cloudflare** (embeddings): copy your Account ID, then create an API token from the "Workers AI" template.
   - **Jina** (reranker): copy the key from jina.ai/reranker.
3. Add these lines to your `.env`, next to the Groq and Qdrant ones:

```
CLOUDFLARE_ACCOUNT_ID=
CLOUDFLARE_API_TOKEN=
JINA_API_KEY=
```

4. Open cloud.qdrant.io and check that your free cluster is running. Free clusters are suspended after a week without use and later deleted, and a deleted one can look like a `getaddrinfo failed` error.

## How to run a step

Open Claude Code in the project folder and type:

```
Read prompts/day-1.md and do Step 1.1 only. Stop at the checkpoint.
```

When a step is committed, type `/clear`, then start the next one. Small steps and a clean context matter because you are running a local model with a 64K window.

Stay in the default permission mode. If you press Shift+Tab into "accept edits", file changes stop asking, including the code-improver's.

## Two kinds of review

| | Self-review | code-improver agent |
|---|---|---|
| Who starts it | Claude Code, after every file it writes | Only you |
| Looks at | The code it just wrote | A whole pipeline across many files |
| Catches | Slips, wrong function names, missed cases | Files that are each fine but wrong together |
| Changes code | Yes, its own mistakes | Only the suggestions you approve |

### When to run the agent

Three planned runs are enough for this project:

| Run | When | Type this | Why then |
|---|---|---|---|
| 1 | After Step 3.3, before 3.4 | `@agent-code-improver REVIEW ask` | Cache, search, reranker, LLM and timestamps meet for the first time |
| 2 | After Step 4.1, before 4.2 | `@agent-code-improver REVIEW deploy` | Problems with many users, memory or limits are harder to find once live |
| 3 | After Step 4.5, before `v1.0` | `@agent-code-improver REVIEW full` | Last look at everything together |

Run it at other times only if one of these is true:

- **The result is wrong but every file looks right.** For example, a timestamp points to the wrong minute, or a cached answer belongs to another question.
- **An evaluation score dropped** and you cannot tell which change caused it.
- **One change touched three or more files in `src/ytrag/`,** or changed what one file passes to another.
- **You changed how videos are indexed:** `transcript.py`, `chunking.py` or the embedding model. Use `REVIEW ingest`.

Do not run it for a syntax error, a ruff warning, a failing test with a clear message, a change to one file, or after every step. Ruff, the tests and the self-review cover those, and a run takes a while on a local model.

**Before a run:** commit your work, make sure the tests pass, and type `/clear`.
**After a run:** reply with the IDs you want, such as `S1, S3`. Then re-run the evaluation it names, because a change that looks better can still lower your scores.

With a 64K context, `full` may not fit. If it runs short, run `ingest`, `ask` and `deploy` one at a time, with `/clear` between them.

## The four days

| Day | You finish with |
|---|---|
| 1 | Any video with captions is fetched, chunked and indexed |
| 2 | Hybrid search plus reranker, with measured scores |
| 3 | Answers with code-made timestamps, semantic cache, API with history, answer evaluation |
| 4 | Live on the internet, with the Scrub frontend, CI and README |

## Work only you can do

**The golden set, end of Day 1, about 60–90 minutes.** You write 40 questions and find the right moment for each one by watching the video. If a model writes the correct answers, the evaluation only checks the model against itself.

**The frontend design: done.** Four frames from the concept video are in `docs/design/`, and Step 4.4 describes every state. On Day 4 you check the page against them and take the README screenshot.

## If a step goes wrong

| You want to | Command Prompt |
|---|---|
| See what changed | `git status` then `git diff` |
| Undo uncommitted changes in one file | `git restore path\to\file.py` |
| See past commits | `git log --oneline` |
| Undo the last commit but keep the code | `git reset --soft HEAD~1` |
