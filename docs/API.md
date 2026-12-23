# ytrag API

Start it with `uv run uvicorn ytrag.api:app --reload`. Try it at <http://localhost:8000/docs>.

All replies are JSON. The examples are real replies; `…` marks where a long list was cut.

- **Times** are in seconds from the start of the video. `moment` and `also_at` use whole seconds;
  transcript lines can have decimals. Labels such as `5:57–6:17` are ready to show.
- **`video_id`** may be the 11-character ID or a full YouTube link wherever it is sent.
- **`X-Session-Id`** is required for `/api/ask` and `/api/history`. The browser makes a random ID
  once, for example with `crypto.randomUUID()`, and keeps it. It must be 16 to 64 letters, digits,
  `-` or `_`. Anyone who has the ID can read that history, so do not show or share it.

| Method and path | Does |
|---|---|
| `POST /api/videos` | Starts indexing a video |
| `GET /api/videos/{video_id}` | Status, progress, title and length |
| `POST /api/videos/{video_id}/transcript` | Indexes a pasted transcript, if the captions could not be fetched |
| `GET /api/videos/{video_id}/transcript` | Every line with its times |
| `POST /api/ask` | Answers a question |
| `GET /api/history` | This visitor's past questions |
| `DELETE /api/history` | Clears this visitor's history |
| `GET /api/health` | `ok` |

## Add a video: `POST /api/videos`

```json
{"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw"}
```

`202` when indexing has started or is already running, `200` when the video is ready:

```json
{
  "video_id": "jNQXAC9IVRw",
  "status": "indexing",
  "title": null,
  "stage": "fetching",
  "error": null,
  "duration": null,
  "chunk_count": null,
  "transcript_source": null
}
```

Then ask for the status every second or so until it is `ready` or `failed`.

The captions come from YouTube. If YouTube blocks the server, they come from Supadata instead, and only
if they already exist. If Supadata fails too, for example because the month's free credits are used up,
or if there is no `SUPADATA_API_KEY`, the video fails with `TRANSCRIPT_BLOCKED`.

Supadata gives one final answer for each video, because a request can cost a credit: the captions, or
that there are none (`NO_CAPTIONS`). It is remembered, and Supadata is never asked for that video again.
If the request fails instead, because the credits are used up, for example, or it takes too long, Supadata
can be asked again after 24 hours. Until then, adding the video tries only YouTube.

A video whose transcript was pasted or came from Supadata is fetched again each time it is added, but
only from YouTube. If that works, YouTube's captions replace the stored ones. If not, the stored ones
stay and the video goes back to `ready`. Questions still work while this is tried.

## Video status: `GET /api/videos/{video_id}`

`GET /api/videos/DL8LSXUsfWE` → `200`

```json
{
  "video_id": "DL8LSXUsfWE",
  "status": "ready",
  "title": "DSA PATTERNS Episode 11 Sliding Window Pattern: Easy & Medium Questions",
  "stage": "ready",
  "error": null,
  "duration": 4183,
  "chunk_count": 120,
  "transcript_source": "youtube"
}
```

- `status`: `indexing`, `ready` or `failed`.
- `stage`: `fetching`, `chunking`, `embedding`, `storing`, `ready`. After a failure, the stage it
  stopped at.
- `title`, `duration`, `chunk_count` and `transcript_source` are `null` until the video is ready.
- `duration` is where the last transcript line ends, in whole seconds. The video itself can be a little
  longer.
- `chunk_count` is how many chunks are stored for the video.
- `transcript_source` is `youtube`, `supadata` when YouTube blocked the server and Supadata gave the
  video's captions, or `uploaded` when a visitor pasted the transcript.

Indexing runs in the background, so its errors appear here. The reply is still `200`, with `error`
filled in:

```json
{
  "video_id": "zzzzzzzzzzz",
  "status": "failed",
  "title": null,
  "stage": "fetching",
  "error": {
    "code": "VIDEO_UNAVAILABLE",
    "message": "This video cannot be opened. It may be private, deleted or age-restricted."
  },
  "duration": null,
  "chunk_count": null,
  "transcript_source": null
}
```

To try again, send `POST /api/videos` again. For `TRANSCRIPT_BLOCKED` and `NO_CAPTIONS`, show the box
for pasting a transcript.

## Paste a transcript: `POST /api/videos/{video_id}/transcript`

`text` is the text of YouTube's "Show transcript" panel, or of an `.srt` or `.vtt` file.

`POST /api/videos/M7lc1UVf-VE/transcript`

```json
{"text": "0:00\nhello and welcome\n0:05\ntoday we look at the player"}
```

`202`, then ask for the status as above:

```json
{
  "video_id": "M7lc1UVf-VE",
  "status": "indexing",
  "title": null,
  "stage": "fetching",
  "error": null,
  "duration": null,
  "chunk_count": null,
  "transcript_source": null
}
```

This works only after `POST /api/videos` failed for the video with `TRANSCRIPT_BLOCKED` or
`NO_CAPTIONS`. Otherwise the reply is `409` with `INVALID_REQUEST`, and nothing changes:

- the video was not added by its link first, or it failed for another reason;
- the video already has a transcript, fetched or pasted.

If saving a pasted transcript fails, it can be pasted again. After a server restart, the video must be
added by its link again first.

Each IP address can paste 3 transcripts an hour. A text without times, or with times past 12 hours,
is refused and does not count.

## Transcript: `GET /api/videos/{video_id}/transcript`

`GET /api/videos/jNQXAC9IVRw/transcript` → `200`

```json
{
  "video_id": "jNQXAC9IVRw",
  "title": "Me at the zoo",
  "lines": [
    {
      "idx": 0,
      "start": 1.2,
      "end": 3.3600000000000003,
      "text": "All right, so here we are, in front of the elephants"
    },
    {
      "idx": 1,
      "start": 5.318,
      "end": 7.974,
      "text": "the cool thing about these guys is that they have really..."
    },
    …
  ]
}
```

`idx` is the line number that an answer's `evidence` uses.

## Ask: `POST /api/ask`

Header `X-Session-Id: 3f0c1b9e-5a7d-4c86-9b1e-2d6f8a4e7c10`

```json
{
  "video_id": "DL8LSXUsfWE",
  "question": "What is the difference between a fixed window and a variable window?"
}
```

`question` is 3 to 300 characters. `language` is optional: `en`, `hi`, `bn`, `hinglish` or
`banglish`. Without it, the answer uses the language and script of the question.

`200`:

```json
{
  "covered": true,
  "summary": "A fixed window keeps the same size throughout the sliding process, while a variable window can change its size as it moves. In a fixed window the length remains constant, whereas in a variable window the length may increase or decrease from the front or back as it slides.",
  "language": "en",
  "moment": {"start": 341, "end": 341, "label": "5:41"},
  "also_at": [{"start": 357, "end": 377, "label": "5:57–6:17"}],
  "evidence": [
    {
      "idx": 147,
      "start": 346.639,
      "end": 348.88,
      "text": "रख दिए तो ये फिक्स विंडो होगा मतलब विंडो"
    },
    {
      "idx": 148,
      "start": 348.88,
      "end": 351.6,
      "text": "का साइज नहीं बदल रहा है अगर विंडो तीन"
    },
    …
  ],
  "cache": "miss",
  "similarity": null,
  "timings_ms": {"embed": 2359, "search": 697, "rerank": 892, "llm": 922, "total": 6307},
  "transcript_source": "youtube",
  "retrieval": {
    "candidates": 20,
    "kept": 5,
    "reranked_by": "jina",
    "matches": [
      {"start": 351, "end": 395, "score": 0.37356184},
      {"start": 386, "end": 429, "score": 0.1131092},
      {"start": 282, "end": 326, "score": 0.07866294},
      {"start": 317, "end": 360, "score": 0.06892816},
      {"start": 2481, "end": 2524, "score": 0.03011255}
    ]
  }
}
```

- Play the video from `moment.start`. `also_at` lists other places that support the answer.
- When the video does not cover the question, `covered` is `false`, `summary` says so in the right
  language, `moment` is `null`, and `also_at` and `evidence` are empty.
- `cache` is `exact`, `semantic` or `miss`. `similarity` is how close the nearest stored question
  is, from 0 to 1, or `null` if there was none.
- `timings_ms` has `0` for a step that did not run. The same question asked again came from
  the cache in 1055 ms, with `0` for every step but `total`.
- The server spends at most about 38 seconds on a question. If the time runs out before there is an
  answer, the reply is `503` with `BUSY`.
- `transcript_source` is `youtube`, `supadata` or `uploaded`, as in the video status. Show a notice only
  for `uploaded`: nobody has checked that the text belongs to the video.
- `retrieval` tells how the transcript was searched for this answer. It is `null` when the answer came
  from the cache, because no search ran.
  - `candidates` is how many chunks the search returned, and `kept` how many of them the LLM was sent:
    at most 5, and fewer if they are too long for the prompt.
  - `reranked_by` is `jina`, or `none` when Jina was not available and the search order was kept.
  - `matches` lists the kept chunks, best first, with each chunk's own start and end. `score` is Jina's
    score, or `null` when `reranked_by` is `none`. It only orders the chunks of one question. It is not
    a probability, so do not show it as one.

Limits on new answers. Answers from the cache never count. Neither does a question that fails before
the LLM is called, for example because the search failed or the time ran out. Once the LLM has been
called, the question counts, even if the LLM then fails.

| Limit | Per | Error |
|---|---|---|
| 10 an hour | session | `BUSY`, 429 |
| 30 an hour | IP address | `BUSY`, 429 |
| 90 a day (UTC) | whole site | `DAILY_LIMIT`, 429 |

The IP address is the last one in `X-Forwarded-For` that is not a proxy: private and internal
addresses and Cloudflare's published ranges are skipped. If none is left, the connection's own address
counts. Addresses that a visitor puts in the header themselves come first, so they are not used. The
app keeps the address only in memory and never writes it to its logs or database. A server restart
clears all counts.

## History: `GET /api/history`

Header `X-Session-Id`. Optional: `video_id`, and `limit` from 1 to 100 (default 20). Newest first.

`GET /api/history?video_id=DL8LSXUsfWE&limit=1` → `200`

```json
{
  "items": [
    {
      "id": "b9f3a9e1-6900-4659-81cb-2fe3d00ed052",
      "video_id": "DL8LSXUsfWE",
      "question": "What is the difference between a fixed window and a variable window?",
      "created_at": "2026-12-22T19:15:33.766572+00:00",
      "answer": {"covered": true, …}
    }
  ]
}
```

`answer` is the full reply of `/api/ask` from that time, so reopening it needs no other call.
`created_at` is in UTC. In answers saved before `retrieval` existed, it is `null` even when `cache` is
`miss`.

## Clear history: `DELETE /api/history`

Header `X-Session-Id`. The reply is `204` with no body. Other visitors' history is not touched.

## Health: `GET /api/health`

`200`, without calling any other service:

```json
{"status": "ok"}
```

## Errors

Every error has this shape. `message` is written for the student and can be shown as it is.

```json
{
  "error": {
    "code": "INVALID_URL",
    "message": "That is not a YouTube video link. Copy the link from YouTube and try again."
  }
}
```

| Code | HTTP status | Meaning |
|---|---|---|
| `INVALID_URL` | 400 | Not a YouTube link or video ID |
| `NO_CAPTIONS` | in the video status | The video has no captions |
| `VIDEO_UNAVAILABLE` | in the video status | Private, deleted or age-restricted |
| `TRANSCRIPT_BLOCKED` | in the video status | YouTube blocks this server, and Supadata could not give the captions either. Offer pasting the transcript |
| `NOT_INDEXED` | 404, or 409 while it is being indexed | Add the video first, or wait |
| `DAILY_LIMIT` | 429 | The site's 90 new answers for the day, or a provider's daily limit, are used up |
| `BUSY` | 503, 500, or 429 for an hourly limit | Try again later. The message says when |
| `INVALID_REQUEST` | 422, 413, 409, 404 or 405 | A field, header or path is wrong, the request is over 13 MB, a pasted text has no times, or this video does not accept a pasted transcript |
