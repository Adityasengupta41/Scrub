"""Get a video's captions from YouTube, or from pasted text, as numbered Lines."""

import html
import re
from collections.abc import Iterable, Sequence
from typing import Protocol
from urllib.parse import parse_qs, urlparse

import httpx
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnplayable,
    YouTubeTranscriptApi,
)
from youtube_transcript_api import VideoUnavailable as YouTubeVideoUnavailable

from ytrag.models import Captions, Line, VideoInfo

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
ID_PATH_PREFIXES = {"shorts", "live", "embed"}
PREFERRED_LANGUAGES = ("en", "hi", "bn")

OEMBED_URL = "https://www.youtube.com/oembed"
OEMBED_TIMEOUT_S = 10.0

# The "Show transcript" panel gives only start times; the last line needs some end.
LAST_LINE_SECONDS = 5.0

# Bracketed sound tags such as [Music], [संगीत] or [ __ ], but not code such as arr[i] or [0].
SOUND_TAG = re.compile(r"(?<!\w)\[[^\[\]\d]{0,40}\]|♪")
INLINE_TAG = re.compile(r"<[^>]+>")
STAMP = r"(?:\d+:)?\d{1,2}:\d{2}"
CUE_TIMES = re.compile(rf"({STAMP}[.,]\d{{1,3}})\s*-->\s*({STAMP}[.,]\d{{1,3}})")
PANEL_TIME = re.compile(STAMP)
UNIT = r"\d+ (?:hours?|minutes?|seconds?)"
SPOKEN_TIME = re.compile(rf"{UNIT}(?:, {UNIT})*")

RawLine = tuple[float, float | None, str]


class TranscriptError(Exception):
    """Captions could not be obtained. The message is safe to show the user."""


class InvalidUrl(TranscriptError):
    pass


class NoCaptions(TranscriptError):
    pass


class VideoUnavailable(TranscriptError):
    pass


class TranscriptBlocked(TranscriptError):
    pass


class UnreadableUpload(TranscriptError):
    pass


class Snippet(Protocol):
    text: str
    start: float
    duration: float


class TranscriptHandle(Protocol):
    language_code: str
    is_generated: bool

    def fetch(self) -> Iterable[Snippet]: ...


class TranscriptLister(Protocol):
    def list(self, video_id: str) -> Iterable[TranscriptHandle]: ...


def parse_video_id(url: str) -> str:
    text = url.strip()
    if VIDEO_ID.fullmatch(text):
        return text
    parsed = urlparse(text if "://" in text else f"https://{text}")
    host = (parsed.hostname or "").removeprefix("www.")
    parts = [part for part in parsed.path.split("/") if part]
    candidate = None
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in YOUTUBE_HOSTS:
        if parts == ["watch"]:
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in ID_PATH_PREFIXES:
            candidate = parts[1]
    if candidate and VIDEO_ID.fullmatch(candidate):
        return candidate
    raise InvalidUrl(f"Not a YouTube video link: {text[:100]!r}")


def _clean(text: str) -> str:
    return " ".join(SOUND_TAG.sub(" ", html.unescape(text)).split())


def _build_lines(raw: Sequence[RawLine]) -> tuple[Line, ...]:
    """Cap each end at the next start, drop lines that are empty after cleaning, number the rest."""
    ordered = sorted(raw, key=lambda item: item[0])
    lines: list[Line] = []
    for i, (start, end, text) in enumerate(ordered):
        next_start = ordered[i + 1][0] if i + 1 < len(ordered) else None
        if end is None:
            end = next_start if next_start is not None else start + LAST_LINE_SECONDS
        elif next_start is not None:
            end = min(end, next_start)
        cleaned = _clean(text)
        if cleaned:
            lines.append(Line(idx=len(lines), start=start, end=max(start, end), text=cleaned))
    return tuple(lines)


def _base_language(code: str) -> str:
    return code.split("-")[0].lower()


def _preference(code: str) -> int:
    base = _base_language(code)
    return (
        PREFERRED_LANGUAGES.index(base) if base in PREFERRED_LANGUAGES else len(PREFERRED_LANGUAGES)
    )


def choose_transcript(transcripts: Iterable[TranscriptHandle]) -> TranscriptHandle:
    """Prefer the spoken language over other languages, then human captions over automatic.

    YouTube only generates captions in the language that is spoken, so an automatic track
    tells us the original language. Human tracks in other languages are translations.
    Without an automatic track, human tracks are taken in PREFERRED_LANGUAGES order.
    Ties keep the order YouTube listed the tracks in.
    """
    available = list(transcripts)
    if not available:
        raise NoCaptions("This video has no captions.")
    generated = [t for t in available if t.is_generated]
    if not generated:
        return min(available, key=lambda t: _preference(t.language_code))
    original = _base_language(generated[0].language_code)
    return min(
        available, key=lambda t: (_base_language(t.language_code) != original, t.is_generated)
    )


def fetch_lines(video_id: str, api: TranscriptLister | None = None) -> Captions:
    source = api if api is not None else YouTubeTranscriptApi()
    try:
        chosen = choose_transcript(source.list(video_id))
        snippets = list(chosen.fetch())
    except RequestBlocked as exc:  # IpBlocked is a subclass
        raise TranscriptBlocked(
            "YouTube is blocking caption requests from this machine. Paste the transcript instead."
        ) from exc
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise NoCaptions("This video has no captions.") from exc
    except (YouTubeVideoUnavailable, VideoUnplayable, InvalidVideoId, AgeRestricted) as exc:
        raise VideoUnavailable(f"Video {video_id} is unavailable ({type(exc).__name__}).") from exc
    except CouldNotRetrieveTranscript as exc:
        raise TranscriptError(f"Could not get captions ({type(exc).__name__}).") from exc
    except OSError as exc:  # network errors from `requests` subclass OSError
        raise TranscriptError(
            f"Network error while fetching captions ({type(exc).__name__})."
        ) from exc
    lines = _build_lines([(s.start, s.start + s.duration, s.text) for s in snippets])
    if not lines:
        raise NoCaptions("This video's captions are empty.")
    return Captions(
        language_code=chosen.language_code, is_generated=chosen.is_generated, lines=lines
    )


def fetch_video_info(video_id: str, http: httpx.Client) -> VideoInfo:
    """Title and channel from YouTube oEmbed; the video ID stands in for the title on failure."""
    fallback = VideoInfo(video_id=video_id, title=video_id, channel=None)
    params = {"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"}
    try:
        response = http.get(OEMBED_URL, params=params, timeout=OEMBED_TIMEOUT_S)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    title = data.get("title")
    channel = data.get("author_name")
    return VideoInfo(
        video_id=video_id,
        title=title.strip() if isinstance(title, str) and title.strip() else video_id,
        channel=channel.strip() if isinstance(channel, str) and channel.strip() else None,
    )


def _seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def _parse_cues(text: str) -> list[RawLine]:
    """Read .srt and .vtt cues: a `start --> end` line, then text lines until a blank line."""
    raw: list[RawLine] = []
    previous = None
    for block in re.split(r"\n\s*\n", text):
        rows = block.split("\n")
        found = next(((i, m) for i, row in enumerate(rows) if (m := CUE_TIMES.search(row))), None)
        if found is None:
            continue
        i, match = found
        kept = []
        for row in rows[i + 1 :]:
            row_text = " ".join(INLINE_TAG.sub("", row).split())
            # YouTube's automatic .vtt repeats the previous cue's line at the top of each cue.
            if row_text and row_text != previous:
                kept.append(row_text)
                previous = row_text
        if kept:
            raw.append((_seconds(match[1]), _seconds(match[2]), " ".join(kept)))
    return raw


def _spoken_forms(total: int) -> list[str]:
    """Ways the panel spells a time out, longest first: "1 minute, 2 seconds", "0 seconds"."""
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    parts = [(hours, "hour"), (minutes, "minute"), (seconds, "second")]

    def say(value: int, unit: str) -> str:
        return f"{value} {unit}" if value == 1 else f"{value} {unit}s"

    without_zeros = ", ".join(say(v, u) for v, u in parts if v) or "0 seconds"
    first = next((i for i, (v, _) in enumerate(parts) if v), len(parts) - 1)
    with_zeros = ", ".join(say(v, u) for v, u in parts[first:])
    return sorted({without_zeros, with_zeros}, key=len, reverse=True)


def _split_glued_row(row: str) -> tuple[float, str] | None:
    """Split "1:021 minute, 2 secondsidentifying..." into (62.0, "identifying...")."""
    match = PANEL_TIME.match(row)
    if match is None:
        return None
    start = _seconds(match[0])
    rest = row[match.end() :]
    # Checking against the expected spelling, not a pattern, keeps "1 second" + "so..." apart.
    for spoken in _spoken_forms(int(start)):
        if rest.startswith(spoken):
            return start, rest[len(spoken) :]
    return None


def _parse_panel(text: str) -> list[RawLine]:
    """Read YouTube's "Show transcript" text, in either of the two shapes a copy can have.

    Glued: "0:088 secondsfor 2027 and..." per row, with chapter titles on rows of their own.
    Split: a time on one row, the words on the next rows.
    """
    rows = [row.strip() for row in text.split("\n")]
    glued = [split for row in rows if (split := _split_glued_row(row))]
    if glued:
        # Rows without a leading time are chapter titles, not speech.
        return [(start, None, words) for start, words in glued]
    raw: list[RawLine] = []
    start: float | None = None
    words: list[str] = []
    for row in rows:
        if PANEL_TIME.fullmatch(row):
            if start is not None and words:
                raw.append((start, None, " ".join(words)))
            start, words = _seconds(row), []
        # The panel can include a spoken form of the time, such as "1 minute, 5 seconds".
        elif row and start is not None and not SPOKEN_TIME.fullmatch(row):
            words.append(row)
    if start is not None and words:
        raw.append((start, None, " ".join(words)))
    return raw


def parse_uploaded(text: str) -> tuple[Line, ...]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    raw = _parse_cues(normalized) if "-->" in normalized else _parse_panel(normalized)
    lines = _build_lines(raw)
    if not lines:
        raise UnreadableUpload(
            "No timed lines found. Paste an .srt or .vtt file, or YouTube's 'Show transcript' text."
        )
    return lines
