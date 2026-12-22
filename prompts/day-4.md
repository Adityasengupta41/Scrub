# Day 4: go live

Follow `CLAUDE.md`. Do only the step I name, then stop at its checkpoint. After writing each file, review your own code as described under "Self-review" in `CLAUDE.md`, and fix what you find before moving on.

Result of the day: a public URL. The backend goes live **before** the frontend, so a hosting problem shows up in the morning and not at night.

---

## Step 4.1: Move to Qdrant Cloud

1. Run `uv run ytrag doctor` and confirm Qdrant Cloud answers.
2. Ask me to set `QDRANT_MODE=cloud` in `.env`. The code creates the three collections and their payload indexes if they are missing.
3. Index my golden-set videos and 3–5 good demo videos into the cloud from this laptop. YouTube blocks most cloud servers, so videos indexed from here are the ones guaranteed to work on the live site.
4. Re-run the retrieval evaluation against the cloud. Scores should match Day 2. If they do not, find out why before going on.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show both tables side by side. Commit message `chore: support Qdrant Cloud`.

> **For me, not for Claude Code. Agent run 2 of 3.** Before Step 4.2: `@agent-code-improver REVIEW deploy`

---

## Step 4.2: Deploy the backend to Render

My Qdrant Cloud cluster is in AWS sa-east-1 (São Paulo). Each question makes several Qdrant calls, so the server goes in Render's US East region (`virginia`), which is closer to it than Singapore. Before choosing, check Render's current list of regions and tell me if a closer one exists.

Write `render.yaml`:

```yaml
services:
  - type: web
    name: ytrag
    runtime: python
    plan: free
    region: virginia
    buildCommand: uv sync --frozen --no-dev
    startCommand: uv run --no-sync uvicorn ytrag.api:app --host 0.0.0.0 --port $PORT
    healthCheckPath: /api/health
    envVars:
      - key: QDRANT_MODE
        value: cloud
      - key: GROQ_API_KEY
        sync: false
      - key: QDRANT_URL
        sync: false
      - key: QDRANT_API_KEY
        sync: false
      - key: CLOUDFLARE_ACCOUNT_ID
        sync: false
      - key: CLOUDFLARE_API_TOKEN
        sync: false
      - key: JINA_API_KEY
        sync: false
```

`.python-version` must contain `3.13`, and `uv.lock` must be committed, because Render uses them to pick Python and uv.

Before pushing:

- Search the **whole git history** for leaked keys: check that `git log --all --oneline -- .env` prints nothing, and search `git log -p --all` for key prefixes such as `gsk_` and `jina_`. If anything turns up, stop and tell me. That key must be replaced, since deleting the file is not enough.
- Start the server with the exact start command, using port 8000, and check `/api/health`.

Then walk me through it one click at a time: Render → New → Blueprint → connect the GitHub repository → enter the secret values myself → Apply.

When it is live, test the public URL and report each result:

1. `/api/health` answers.
2. A covered question on an indexed video.
3. The same question again, which should be a cache hit.
4. An uncovered question.
5. A brand-new YouTube URL. Expect either success or a clean `TRANSCRIPT_BLOCKED` message.
6. The same new video through pasted transcript text.
7. The visitor's IP address: log X-Forwarded-For for one real request and confirm the last address is my real IP, not one of Render's proxies. If it isn't, fix which address the limits use before sharing the link.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the six results and Render's memory use, which must stay well under 512 MB. Commit message `feat: deploy to Render`.

---

## Step 4.3: Frontend

**Not written yet. Stop here and ask me for the frontend instructions.**

What is already fixed, whatever the design:

- It lives in `frontend/` and is served by the same FastAPI app, so there is one URL and no CORS setup.
- It uses only the routes in `docs/API.md`.
- It plays the video with the YouTube embed player from `moment.start`.
- A toggle shows or hides previous questions, using `GET /api/history`. Clicking one reopens its answer without a new LLM call.
- It inserts transcript and summary text as text, never as HTML.

---

## Step 4.4: CI, README and final check

1. **CI.** `.github/workflows/ci.yml`: on every push, run `uv sync --frozen`, `uv run ruff check .` and `uv run pytest -q`. It needs no API keys, because tests use fakes.
2. **README.** In this order: one-sentence description, live link, screenshot, what makes it different (code-made timestamps, honest refusals, five language styles), the flow diagram in Mermaid, **both evaluation tables**, how to run it locally, known limits. Every number must come from `evals/results/`. Include how many questions each was measured on.
3. **Known limits,** stated plainly: new videos may need a pasted transcript on the live site; the first visit after 15 quiet minutes takes about a minute; about 100 uncached answers a day; videos without captions are not supported.
4. **Fresh copy test.** Clone the repository into a new folder, follow the README word for word, and fix anything that does not work.
5. Run through the live site once on a phone.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the live URL, a green CI run and the README. Commit message `docs: add README, CI and results`.

> **For me, not for Claude Code. Agent run 3 of 3.** Before tagging: `@agent-code-improver REVIEW full`

Ask before running `git tag v1.0` and pushing.

---

## After launch

- Open the live site and ask a question at least once a week. Qdrant suspends a free cluster after a week without use, then deletes it.
- Open the site a minute or two before showing it to anyone, so it is awake.
