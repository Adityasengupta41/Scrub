# Day 1: environment, transcripts, index

Follow `CLAUDE.md`. Do only the step I name, then stop at its checkpoint. After writing each file, review your own code as described under "Self-review" in `CLAUDE.md`, and fix what you find before moving on.

Result of the day: `uv run ytrag add <youtube-url>` fetches a video's captions, splits them into chunks, and stores them in Qdrant for hybrid search.

---

## Step 1.1: Environment layout and git

This folder may already be set up. **Look before you create.** Report which of these exist: `.git`, `.venv`, `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `src\`, any existing Python code. Keep what works. If existing code overlaps with this plan, tell me what you would keep or replace and wait for my answer.

Then run only what is missing, explaining each command in one line:

```
uv init --package --name ytrag --python 3.13 .
uv venv --python 3.13
.venv\Scripts\activate
uv add fastapi uvicorn httpx pydantic-settings qdrant-client youtube-transcript-api groq
uv add --dev pytest ruff
git init
git branch -M main
```

`uv init` fails if `pyproject.toml` exists, so skip it in that case. It may also create the git repository by itself.

Git refuses to commit until it knows who I am. Check `git config user.name` and `git config user.email`. If either is empty, ask me for the values, then run:

```
git config --global user.name "<my name>"
git config --global user.email "<my GitHub email>"
```

Target layout. Create folders now, and files only in the step that needs them:

```
yt_rag_project/
├── .claude/            agents/code-improver.md, settings.json
├── prompts/            day prompts
├── src/ytrag/
│   ├── config.py       settings from .env
│   ├── models.py       shared dataclasses
│   ├── transcript.py   fetch and parse captions
│   ├── text.py         tokenizer, sparse vectors, language detection
│   ├── chunking.py     lines to chunks
│   ├── clients.py      Cloudflare, Jina and Groq wrappers
│   ├── store.py        every Qdrant call
│   ├── ingest.py       URL to indexed video
│   ├── retrieval.py    hybrid search and rerank
│   ├── timestamps.py   line numbers to seconds
│   ├── answer.py       the one LLM call
│   ├── cache.py        semantic cache
│   ├── history.py      past questions
│   ├── service.py      the full ask() pipeline
│   ├── api.py          FastAPI app
│   └── cli.py          terminal commands
├── tests/
├── evals/              golden set, scripts, results
├── docs/
├── .env                secrets, never committed
├── .env.example        same names, empty values
└── pyproject.toml, uv.lock, .python-version, README.md
```

Also:

- `.gitignore` must contain `.env`, `.venv/`, `__pycache__/`, `qdrant_data/`, `.pytest_cache/`, `.ruff_cache/`, `evals/.cache/` and `.claude/settings.local.json`. The file `uv init` writes does **not** ignore `.env`, so add it before any commit.
- `config.py`: a `pydantic-settings` class with `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `JINA_API_KEY`, `QDRANT_MODE` (`local` or `cloud`, default `local`), and model names. Use `SecretStr` for keys. Missing keys should fail with a message naming the variable.
- `pyproject.toml`: script entry `ytrag = "ytrag.cli:main"`; ruff line length 100 with rules `E,F,I,UP,B,SIM`; pytest `testpaths = ["tests"]`.
- `uv run ytrag doctor`: makes one tiny real call to Cloudflare, Jina, Groq and Qdrant Cloud and prints OK or the error for each, never the key. Cloudflare must return a 1024-number vector. Check each API's response shape against its live reply rather than assuming it.

Endpoints:

```
Cloudflare  POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/baai/bge-m3   body {"text": ["..."]}
Jina        POST https://api.jina.ai/v1/rerank   body {"model", "query", "documents", "top_n", "return_documents": false}
```

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** Show the `doctor` output and prove `.env` is ignored with `git check-ignore .env`. Then commit protocol, message `chore: set up project environment`.

After the commit, tell me how to create an empty GitHub repository, then ask before running:

```
git remote add origin <my-repo-url>
git push -u origin main
```

---

## Step 1.2: Transcripts

In `models.py`:

```python
@dataclass(frozen=True)
class Line:
    idx: int      # position in the full transcript, 0-based
    start: float  # seconds, from YouTube
    end: float
    text: str
```

In `transcript.py`:

- `parse_video_id(url)` accepts `watch?v=`, `youtu.be/`, `/shorts/`, `/live/`, `/embed/`, a bare 11-character ID, and URLs with extra parameters. Anything else raises `InvalidUrl`.
- `fetch_lines(video_id)` uses `YouTubeTranscriptApi().list(video_id)`. Prefer human captions over automatic ones, and the video's original language over a translation. Do not use YouTube's auto-translate.
- Automatic captions overlap. Set `end = min(start + duration, next line's start)`. Drop empty lines and tags such as `[Music]`, then number the rest.
- `parse_uploaded(text)` reads the same data from text I paste or upload: `.srt`, `.vtt`, and YouTube's "Show transcript" panel (a time on one line, words on the next). It uses regular expressions only. This is needed because YouTube blocks most cloud servers, so the live site must have a second way in.
- Map library errors to our own: `NoCaptions`, `VideoUnavailable`, `TranscriptBlocked` (from `RequestBlocked` and `IpBlocked`).
- Get the title and channel from `https://www.youtube.com/oembed?url=...&format=json`. If it fails, use the video ID as the title.

**Tests:** every URL form, overlapping captions, all three upload formats, hours in timestamps, Hindi and Bengali text, and each error mapping. Use a fake transcript API.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** `uv run ytrag transcript <url>` prints the title, language, line count and first 5 lines for a real video I give you. Commit message `feat: fetch and parse video transcripts`.

---

## Step 1.3: Chunks, embeddings, index

**Tokenizer, `text.py`.** Use this exactly. Python's `\w+` breaks Hindi and Bengali words apart at vowel signs (`सर्च` becomes `सर`, `च`), which would quietly ruin keyword search:

```python
TOKEN = re.compile(r"[a-z0-9_+#]+|[\u0900-\u0963\u0966-\u097F]+|[\u0980-\u09FF]+")

def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())

def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    counts = Counter(zlib.crc32(t.encode()) for t in tokenize(text))
    return list(counts.keys()), [1 + c / (c + 1.2) for c in counts.values()]
```

**Chunking.** Group whole lines into chunks of about 60 seconds, with about 10 seconds of overlap. Never split a line. A chunk stores its lines, so every later step can still reach the original times.

**Embeddings.** `CloudflareEmbedder.embed(texts)` sends batches of 32, has a 30-second timeout, and retries 429 and 5xx three times with growing waits. Embed `"{video title}\n{chunk text}"`.

**Qdrant, `store.py`.** Collection `ytrag_chunks`:

```python
vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)}
sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)}
```

- Payload: `video_id`, `title`, `channel`, `language`, `chunk_idx`, `start`, `end`, `text`, `lines`, `index_version`.
- Create a keyword payload index on `video_id`. Qdrant Cloud needs an index on any field used in a filter.
- Point IDs come from `uuid5(video_id, chunk_idx)`, so indexing twice does not create duplicates.
- Modes: `:memory:` for tests, folder `./qdrant_data` for local, URL and key for cloud. The local folder can be opened by one process at a time, so if it is locked, say "stop the server first".

**Ingest, `ingest.py`.** `ingest(url, lines=None)`: if the video is already indexed with the current `index_version`, return at once. Otherwise fetch, chunk, embed, store. Report progress stages `fetching`, `chunking`, `embedding`, `storing`, `ready` through a callback. If it fails partway, delete that video's partial chunks.

**Tests** with a fake embedder and `:memory:` Qdrant: Hindi and Bengali words stay whole, no line is lost across chunks, indexing twice keeps the same count, a failed run leaves nothing behind.

**Self-review:** check all of this step's code and tell me what you found.

**Checkpoint:** `uv run ytrag add <url>` on a real video, run twice. Show the chunk count and both timings. The second run should be near-instant. Commit message `feat: chunk, embed and index videos`.

Then ask before running `git tag day-1` and `git push --tags`.

---

## Your homework tonight (not for Claude Code)

Index three videos you know well: one English, one Hindi or Hinglish, and one long one (over an hour). Write `evals/golden.jsonl`, one line per question:

```
{"id": "q01", "video_id": "abc123def45", "question": "binary search kaise kaam karta hai?", "lang": "hinglish", "covered": true, "gold_start": 778, "gold_end": 810}
{"id": "q31", "video_id": "abc123def45", "question": "What is a red-black tree?", "lang": "en", "covered": false, "gold_start": null, "gold_end": null}
```

- 30 questions the videos answer. Find the seconds yourself by watching.
- 10 they do not. Make these close to the topic, since unrelated ones are too easy.
- Mix the five styles: `en`, `hi`, `bn`, `hinglish`, `banglish`. Word questions as you would ask a friend, not by copying the lecturer's sentence.
