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
    startCommand: uv run --no-sync uvicorn ytrag.api:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log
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

`pyproject.toml` sets `python-preference = "only-managed"`, so uv installs its own Python, outside the project folder by default. Check Render's docs on whether files outside the project folder survive from the build to the running server. If they may not, add `UV_PYTHON_INSTALL_DIR` to `envVars` pointing inside the project folder (for example `/opt/render/project/src/.uv-python`), and make sure that folder is in `.gitignore`. Tell me what you found either way.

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
7. The visitor's IP address: add a temporary line that logs X-Forwarded-For only for requests with the header `X-Ip-Check: 1`, so no other visitor's IP is ever logged. I make one real request with `curl -4 -H "X-Ip-Check: 1" https://<public URL>/api/health`. Confirm the last address is my real IP, not one of Render's proxies. If it isn't, fix which address the limits use before sharing the link. Remove the temporary line before this step's commit.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the seven results and Render's memory use, which must stay well under 512 MB. Commit message `feat: deploy to Render`.

---

## Step 4.3: API additions for the frontend

The frontend design needs a few facts the API does not send yet. Add only these. Change nothing about how answers are made: not the LLM prompt, not its output schema, not the cache keys, `PROMPT_VERSION` or `INDEX_VERSION`.

1. **`GET /api/videos/{video_id}`** adds three fields, all `null` until the video is ready:
   - `duration`: whole seconds, the end of the last transcript line.
   - `chunk_count`: how many chunks are stored for the video.
   - `transcript_source`: `youtube` or `uploaded`.

   Videos indexed before this change must get them too, with no re-indexing. Work them out from what is already stored, and keep them in memory after the first time.
2. **`POST /api/ask`** adds `retrieval`:

   ```json
   "retrieval": {
     "candidates": 20,
     "kept": 5,
     "reranked_by": "jina",
     "matches": [{"start": 750, "end": 795, "score": 0.81}]
   }
   ```

   - `candidates` is how many chunks hybrid search returned. `kept` is how many went to the LLM.
   - `matches` lists the kept chunks in rank order, with the chunk's own start and end in whole seconds. `score` is Jina's score, or `null` when `reranked_by` is `none`, because the hybrid score means nothing to a reader.
   - `retrieval` is `null` for a cache hit, since no search ran.
   - These times come from the store and go only to the browser. Rule 1 in `CLAUDE.md` still holds: nothing here reaches the LLM.
3. **History items** already store the full reply, so new items include `retrieval`. Old items do not. Leave them as they are; the frontend must cope with the field missing.
4. Update `docs/API.md` with real replies for both routes, and add tests. Use at most 2 real questions for the examples (one Groq call each at most).

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the two new example replies and the test count. Commit message `feat: add video and retrieval details for the frontend`.

---

## Step 4.4: Frontend ("Scrub")

### Before writing any code

Open and look at the four design images in `docs/design/`:

| Image | State |
|---|---|
| `01-indexing.jpg` | A link was pasted and the transcript is being fetched |
| `02-ready.jpg` | The video is indexed; a question is typed |
| `03-answer.jpg` | The answer, the pipeline rows, the moment card and the timeline highlight |
| `04-history-on.jpg` | History is on: past questions are pinned to the timeline |

They are frames from a concept video. Copy the layout, spacing, colours and type closely, **with these exceptions:**

- The bottom strip ("CONCEPT 01 · SCRUB", the numbered captions, the 0:10 bar) belongs to the concept video. Do not build it.
- The whiteboard drawing and the custom control bar in `04-history-on.jpg` stand for the video. The real player is the YouTube embed with YouTube's own controls.
- Several labels in the images are made up. Use the real values from the API, as listed under "Answer panel" below. In particular, never write "BM25", "cross-encoder", "top 3", "24 chunks" or "best match 0.92".
- The chapter names under the timeline (intro, linear vs binary…) do not exist in the backend. Show times only.

Tell me in two or three lines how you read the design, then start.

### What is fixed

- Plain HTML, CSS and JavaScript modules in `frontend/`. No framework, no npm build step, no bundler: Render serves the files as they are.
- Served by the same FastAPI app at `/` (the Day 3 hook), so one URL and no CORS.
- It uses only the routes in `docs/API.md`.
- Every piece of text from the API or the user is inserted with `textContent`. No `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `new Function` or inline `on…=` handlers anywhere.
- The session ID is `crypto.randomUUID()`, kept in `localStorage` under `scrub.session`. Wrap storage in `try/catch`; if it fails, keep the ID in memory for this tab. Never show the ID.

Suggested files: `index.html`, `css/styles.css`, `js/app.js`, `js/api.js`, `js/player.js`, `js/timeline.js`, `js/answer.js`, `js/history.js`, `js/logic.js` (pure functions only: time labels, link to video ID, timeline buckets, which evidence lines are the main group, chip text), `demo-videos.json`.

### Look

Estimates taken from the images. Check them against the images and adjust:

| Token | Value |
|---|---|
| Page background | `#0a0a0c` |
| Card | `#141417`, 1 px border `#222126`, radius 14 px |
| Text / muted text | `#ececee` / `#8a8a90` |
| Accent (amber) | `#f0a822`, dark text on it; soft fill `rgba(240,168,34,.08)`, border `rgba(240,168,34,.45)` |
| Timeline bars | `#2a2a30` |
| Fonts | Inter for text; JetBrains Mono for times, the link, counts and small labels |

Inter has no Hindi or Bengali letters, so add **Noto Sans Devanagari** and **Noto Sans Bengali** to the font stack. Check a Hindi and a Bengali answer on screen. Load fonts from Google Fonts with system fallbacks.

### Layout

- **Desktop (1024 px and wider):** a header row, then two columns. Left, about two thirds: player card, timeline card, ask bar. Right: the answer panel, full height, with the moment card at its bottom.
- **Narrower:** one column in this order: header (link box on its own row), player, ask bar, answer panel, timeline.
- It must work on a 360 px wide phone with no sideways scrolling.

### Header

- **Logo:** amber square, "scrub", muted mono "/ yt-rag".
- **Link box:** link icon, mono input, placeholder "Paste a YouTube link…". Pasting a link starts indexing at once; Enter does too. Accept `watch?v=`, `youtu.be/`, `shorts/`, `embed/` links and bare 11-character IDs, and let the server have the last word. A × clears it. Ctrl or Cmd + V anywhere on the page, when no field has focus, pastes into the box.
  A badge at the right end of the box: pulsing "● indexing", amber "● {chunk_count} chunks indexed", or "● failed".
- **Language menu:** "Auto · matches your question" (the default), English, हिंदी, বাংলা, Hinglish, Banglish. Auto sends no `language`; the others send `en`, `hi`, `bn`, `hinglish`, `banglish`. Remember the choice.
- **History toggle:** "History" when off; amber, filled, "History on" when on. See "History" below.

Put the video ID in the address bar as `?v=…` with `history.replaceState`, so a reload or a shared link opens the same video. Never put the question in the address bar.

### Player card

| State | Shows |
|---|---|
| No video | "Paste a YouTube tutorial link above", then "Ask in English, हिंदी, বাংলা, Hinglish or Banglish." Below it, cards for the videos in `demo-videos.json` (thumbnail from `i.ytimg.com`, title from the status route), marked "ready to ask". Clicking one loads it. |
| Indexing | The skeleton from `01-indexing.jpg`, with the mono stage text: `fetching` → "fetching transcript…", `chunking` → "splitting into chunks…", `embedding` → "embedding chunks…", `storing` → "saving…". Poll the status every second, every 2 seconds after the first 30. |
| Ready | The title card from `02-ready.jpg`: amber mono label "READY · {duration}", the title (two lines at most), muted "{duration} · transcript fetched · {chunk_count} chunks embedded" ("transcript pasted" when `transcript_source` is `uploaded`), and the round play button, which loads the player at 0:00. |
| Playing | The YouTube embed, 16:9, from `youtube-nocookie.com`, through the IFrame Player API so the page can seek and read the current time. |
| Blocked (`TRANSCRIPT_BLOCKED` or `NO_CAPTIONS`) | The server's `message`, then a text area: "Paste the transcript". Add a short how-to: on YouTube, open the description, press "Show transcript", select all of it and copy. A "Choose file" button reads an `.srt`, `.vtt` or `.txt` file of at most 2 MB into the same text area in the browser. "Index this transcript" sends it, then polls as above. Show the server's message for the 3-an-hour limit and for a text without times. |
| Failed for another reason | The server's `message` and a "Try again" button. |

When a new answer arrives, load the player if needed, seek to `moment.start` and try to play. Browsers may block that; the Jump button then does it. Never start playback when an answer is reopened from history.

### Timeline card

- Title "Transcript timeline". When an answer is shown, an amber "Clip 12:41–14:05" next to it (or "At 12:41" when `moment.end` equals `moment.start`).
- Legend: solid amber square "answer", faint amber square "also relevant", ring "you asked before" (the ring only while History is on).
- **Bars:** 64 on desktop, 32 below 600 px. Each covers an equal slice of the video. Its height is the number of words spoken in that slice divided by the most in any slice (at least 8%), from `GET /api/videos/{video_id}/transcript`, loaded once per video. So the bars are real speech density, not decoration.
- **Colours:** bars inside the moment are solid amber (at least one bar). Bars inside `also_at` or a `retrieval.matches` range are faint amber with a 2 px amber cap. The rest are grey. A video with no answer yet is all grey.
- **Playhead:** an amber dot and thin line at the player's current time, updated every 250 ms while it plays.
- **Axis:** mono "00:00" at the left, the duration at the right, and three times at the quarters. No chapter names.
- **Input:** clicking a bar seeks there. The whole bar area is one keyboard control (`role="slider"`): arrow keys move one bar, Enter seeks. Hovering shows the time.
- **History pins** (History on): a ring above the bar for each past question on this video, at its `moment.start`. Hover or focus shows the question in a small pill as in `04-history-on.jpg`, cut at 40 characters. Clicking reopens that answer.

### Ask bar

Search icon, the input, and the amber "Ask ↵" button.

- Placeholder "Ask anything — English, हिंदी, বাংলা, Hinglish, Banglish…". Disabled, with "Add a video first", until the video is ready.
- Enter sends. 3 to 300 characters; show a counter after 250.
- While waiting: a spinner and "Asking…", plus the seconds after 3 seconds. One question at a time. Give up after 45 seconds with a clear message.

### Answer panel

Empty: the muted line from the images, "Ask a question — the answer and the exact moment land here."

With an answer, top to bottom:

1. **Header:** small spaced "ANSWER". Chips: the language (English, हिंदी, বাংলা, Hinglish, Banglish) in amber outline, and the cache: "cache · miss", "cache · hit" for `exact`, "cache · similar {similarity, 2 decimals}" for `semantic`.
2. **Pipeline rows,** a check mark, a label and a mono value on the right. Each must be true for this answer:

   | Case | Rows |
   |---|---|
   | `cache` is `miss`, `reranked_by` is `jina` | "Hybrid search · keywords + meaning" / "{candidates} chunks"; "Reranked · Jina" / "top {kept}"; "Timestamps from transcript times" / "no LLM" |
   | `reranked_by` is `none` | The second row becomes a warning: "Rerank skipped · Jina unavailable" / "search order" |
   | Cache hit | One row, "Answered from cache" / "exact" or "similar question", then the timestamps row |
   | Old history item without `retrieval` | Only the timestamps row |

   Under the rows, muted mono "answered in 3.6 s" from `timings_ms.total` (in ms below one second). Hovering the rows shows each step's time.
3. **The question** in curly quotes, muted.
4. **The summary,** larger (about 18 px, line height 1.6).
5. **Pasted-transcript notice** when `transcript_source` is `uploaded`: "This transcript was pasted by a visitor. Nobody has checked that it matches the video."
6. **"Also mentioned at"** with a mono chip per `also_at` label. A chip seeks there and plays.
7. **"Show the lines it's based on ({n})",** closed by default. Each evidence line has a mono time (a button that seeks) and its text. The **main group** is the lines whose start is from `moment.start` to `max(moment.end, moment.start + 15)`: normal text with an amber left border. The other lines are muted.
8. **The moment card,** at the bottom of the panel as in `03-answer.jpg`: amber border on a soft amber fill; the big mono amber "12:41 → 14:05" (or "12:41" alone when the end equals the start); the video title; "84 s clip" only for a range. No "best match" score: Jina's score is not a probability, and showing it as one would mislead. The amber "Jump ▸" button seeks to `moment.start` and plays.

When `covered` is `false`: the summary, a muted "Not in this video" chip in place of the moment card, no timeline highlight and no playback.

Errors: the server's `message` in a quiet warning box in the panel. If the server cannot be reached: "Can't reach the server. Check your connection and try again."

The answer area is `aria-live="polite"`.

### History

When the toggle is on:

- The timeline shows the pins described above.
- A panel opens under the button (a bottom sheet on phones) with up to 50 past questions from `GET /api/history`, newest first: the question, the video title, the moment label and how long ago. A "This video" filter, and "Clear history" at the bottom, which asks first and then calls `DELETE /api/history`.
- Clicking an item reopens its stored answer with **no** call to `/api/ask`. If it belongs to another video, load that video first (the status route), then show the answer, without playing.
- Refresh the list after each new answer. Remember the toggle.

### Waking the server

On load, call `/api/health`. If it has not answered in 3 seconds, show a thin banner: "Waking the server — free hosting sleeps after 15 quiet minutes. This takes about a minute." Remove it when the server answers.

### Accessibility

Everything works with the keyboard alone. Every icon button has a label. Focus shows as a 2 px amber ring. Text contrast is at least 4.5:1. With `prefers-reduced-motion`, nothing pulses or slides.

### Security header

Serve the frontend with a Content-Security-Policy allowing only this site, the YouTube player and its scripts and images, and Google Fonts. Allow no inline scripts. If the YouTube player breaks under it, tell me which source it needs and allow only that.

### Tests

1. `tests/test_frontend.py`, in pytest:
   - `/` serves `index.html` with the Content-Security-Policy header.
   - No file under `frontend/` contains any of the banned names from "What is fixed".
   - Every `/api/...` path in the JavaScript matches a route of the app.
   - `demo-videos.json` parses and holds 11-character video IDs.
2. Unit tests for `js/logic.js` in `frontend/tests/logic.test.js`, run with Node's built-in runner (`node --test frontend/tests`), no packages. Check `node --version` first; if Node is missing, tell me and skip this part.

### Checking it

1. Start the server locally against Qdrant Cloud.
2. Fill `demo-videos.json` with the videos indexed in Step 4.1.
3. Ask me to open `http://localhost:8000`, go through the checklist below, and paste screenshots of the four states in `docs/design/`, one wide and one at phone width (the browser's device toolbar). Compare each with its design image and list the differences. Fix what is wrong and leave what is intended.

   Checklist: a demo video; a pasted link that indexes; English, Hindi, Bengali, Hinglish and Banglish questions (the Hindi and Bengali letters render); the same question again (cache hit); an uncovered question; Jump and an "also mentioned" chip; History on, a pin, reopening an old answer from another video; Clear history; the transcript-paste box (use a video that fails, or tell me how to force one locally); keyboard only, start to finish.
4. This uses about 8 new answers from today's Groq quota. Tell me before going over 15.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the test results, the differences you left on purpose, and the files. Commit message `feat: add the Scrub frontend`. Then ask me before pushing. After the push, Render redeploys: run the checklist once more on the live URL, on a computer and on my phone.

---

## Step 4.5: CI, README and final check

1. **CI.** `.github/workflows/ci.yml`: on every push, run `uv sync --frozen`, `uv run ruff check .` and `uv run pytest -q`, then `node --test frontend/tests` with `actions/setup-node`. It needs no API keys, because tests use fakes.
2. **Screenshot.** Ask me for a screenshot of the live site showing an answer (the `03-answer.jpg` state), saved as `docs/screenshot.png`. A short GIF of paste → ask → jump is a bonus, if I make one.
3. **`.env.example`** with every key name and no values, if it does not exist yet.
4. **README,** in this order:
   1. **Scrub** (ytrag) and one sentence: paste a YouTube tutorial, ask in English, Hindi, Bengali, Hinglish or Banglish, and jump to the exact moment that answers it.
   2. The live link, then the screenshot.
   3. **How an answer is made,** in the order the answer panel shows it: hybrid search (keywords + meaning, 20 candidates), Jina reranking (top 5), one LLM call that cites line numbers, then code turns the lines into times. Add the semantic cache and the refusal when the video does not cover the question.
   4. **What makes it different:** timestamps made by code, never by the model; honest refusals; five language styles, each answered in its own script.
   5. The flow diagram in Mermaid.
   6. **Evaluation.** Two tables, with the number of questions for each row:
      - Retrieval: golden set (30 covered questions) and held-out set (11), Hit@1, Hit@3, Hit@5 and MRR.
      - Answers: timestamp within 15 s, correct refusals, wrong refusals, language match, p50 and p95 time, for the golden set (40) and the held-out set (13).

      Every number comes from `evals/results/`. Under the tables, state plainly:
      - the golden labels were set from the captions, and 10 of 40 were checked by a person by ear;
      - chunk length, the cache threshold and the moment start rule were tuned on the golden set, so its scores are optimistic;
      - the held-out set is the hard case (Hinglish and Banglish questions on Hindi captions), and one of its labels (h03) was corrected after the run, as described in its report;
      - the gap between the two is mostly search, which is the next thing to fix.
   7. How to run it locally, step by step, starting from `git clone`.
   8. A link to `docs/API.md`.
   9. **Known limits,** stated plainly: new videos may need a pasted transcript on the live site; the first visit after 15 quiet minutes takes about a minute; about 90 new answers a day for the whole site; videos without captions are not supported; history belongs to one browser; the timeline shows only the parts search found, not a score for every moment.
   10. **Next:** index an English translation of Hindi captions, to fix the search misses on Hinglish and Banglish questions.
5. **Fresh copy test.** Clone the repository into a new folder, follow the README word for word, and fix anything that does not work.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the live URL, a green CI run and the README. Commit message `docs: add README, CI and results`.

> **For me, not for Claude Code. Agent run 3 of 3.** Before tagging: `@agent-code-improver REVIEW full`

Ask before running `git tag v1.0` and pushing.

---

## After launch

- Open the live site and ask a question at least once a week. Qdrant suspends a free cluster after a week without use, then deletes it.
- Open the site a minute or two before showing it to anyone, so it is awake.
