"""Get a video's captions from YouTube, or from pasted text, as numbered Lines."""

import html
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

import httpx
import requests
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnplayable,
)
from youtube_transcript_api import VideoUnavailable as YouTubeVideoUnavailable
from youtube_transcript_api._transcripts import TranscriptList, TranscriptListFetcher

from ytrag.models import Captions, Line, VideoInfo

VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
ID_PATH_PREFIXES = {"shorts", "live", "embed"}
PREFERRED_LANGUAGES = ("en", "hi", "bn")

OEMBED_URL = "https://www.youtube.com/oembed"
OEMBED_TIMEOUT_S = 10.0
# Short, because Supadata is tried next when YouTube blocks this server.
YOUTUBE_TIMEOUT_S = 5.0

# The "Show transcript" panel gives only start times; the last line needs some end.
LAST_LINE_SECONDS = 5.0
# About the longest video YouTube takes. Without a limit, a small text with made-up times becomes
# more chunks than fit in the server's memory.
MAX_PASTED_HOURS = 12

# Bracketed sound tags such as [Music], [संगीत] or [ __ ], but not code such as arr[i] or [0].
SOUND_TAG = re.compile(r"(?<!\w)\[[^\[\]\d]{0,40}\]|♪")
# Both must give up early on a long run of digits or "<". Otherwise a pasted text could take hours.
INLINE_TAG = re.compile(r"<[^<>]+>")
STAMP = r"(?:\d{1,3}:)?\d{1,2}:\d{2}"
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
    """YouTube refuses to give captions to this machine, and there is no other source.

    `language` is the one to ask another source for. It is known if it was requested, or if
    YouTube listed the video's languages before it refused.
    """

    def __init__(self, message: str, language: str | None = None) -> None:
        super().__init__(message)
        self.language = language


class UnreadableUpload(TranscriptError):
    pass


class LanguageNotAvailable(TranscriptError):
    pass


class Snippet(Protocol):
    text: str
    start: float
    duration: float


class TranscriptHandle(Protocol):
    language_code: str
    is_generated: bool

    def fetch(self) -> Iterable[Snippet]: ...


@dataclass(frozen=True)
class TrackList:
    transcripts: tuple[TranscriptHandle, ...]
    original_language: str | None  # language of YouTube's default audio track, if listed


@dataclass(frozen=True)
class Choice:
    transcript: TranscriptHandle
    language_guessed: bool


class TranscriptLister(Protocol):
    def list_tracks(self, video_id: str) -> TrackList: ...


class CaptionFallback(Protocol):
    def fetch(self, video_id: str, language: str | None = None) -> Captions: ...


def _audio_track_id(track: object) -> str | None:
    track_id = track.get("audioTrackId") if isinstance(track, dict) else None
    return track_id if isinstance(track_id, str) else None


def _language_of(track_id: str | None) -> str | None:
    """The language before the dot, such as "en-US" in "en-US.4", or None if there is none."""
    if track_id is None:
        return None
    return track_id.split(".")[0] or None


def original_audio_language(captions_json: dict) -> str | None:
    """Language of the video's original audio track, or None if it cannot be told.

    The ".4" and ".10" endings are observed, not documented by YouTube: in Vq4w8JAWjtE the
    original was "en-US.4" and every dub "xx.10". So exactly one ".4" track wins; otherwise
    defaultAudioTrackIndex, which points into audioTracks, whose order changes per request.
    """
    tracks = captions_json.get("audioTracks")
    if not isinstance(tracks, list):
        return None
    track_ids = [_audio_track_id(track) for track in tracks]
    originals = [i for i in track_ids if i is not None and i.endswith(".4")]
    if len(originals) == 1 and (language := _language_of(originals[0])):
        return language
    index = captions_json.get("defaultAudioTrackIndex")
    if not isinstance(index, int) or not 0 <= index < len(tracks):
        return None
    return _language_of(track_ids[index])


class _SessionWithTimeout(requests.Session):
    """youtube-transcript-api sets no timeout, and requests would then wait forever."""

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        kwargs.setdefault("timeout", YOUTUBE_TIMEOUT_S)
        return super().request(method, url, **kwargs)


class _AudioAwareFetcher(TranscriptListFetcher):
    """The library's fetcher, also keeping the audio track data its TranscriptList drops."""

    def fetch_tracks(self, video_id: str) -> TrackList:
        captions_json = self._fetch_captions_json(video_id)
        transcripts = TranscriptList.build(self._http_client, video_id, captions_json)
        return TrackList(tuple(transcripts), original_audio_language(captions_json))


class YouTubeTracks:
    def __init__(self) -> None:
        session = _SessionWithTimeout()
        session.headers.update({"Accept-Language": "en-US"})  # as YouTubeTranscriptApi does
        self._fetcher = _AudioAwareFetcher(session, proxy_config=None)

    def list_tracks(self, video_id: str) -> TrackList:
        return self._fetcher.fetch_tracks(video_id)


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


def build_lines(raw: Sequence[RawLine]) -> tuple[Line, ...]:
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


def base_language(code: str) -> str:
    return code.split("-")[0].lower()


def _preference(language: str) -> int:
    if language in PREFERRED_LANGUAGES:
        return PREFERRED_LANGUAGES.index(language)
    return len(PREFERRED_LANGUAGES)


def _languages(transcripts: Iterable[TranscriptHandle]) -> list[str]:
    """Base language codes in listed order, without repeats."""
    return list(dict.fromkeys(base_language(t.language_code) for t in transcripts))


def _spoken_language(
    available: Sequence[TranscriptHandle], original_language: str | None
) -> tuple[str, bool]:
    """The video's spoken language, and whether it is a guess.

    YouTube generates automatic captions in the spoken language, but a dubbed video has one
    automatic track per dub, so several automatic languages need the default audio track.
    """
    generated = [t for t in available if t.is_generated]
    candidates = _languages(generated or available)
    if len(candidates) == 1:
        return candidates[0], False
    if original_language and base_language(original_language) in _languages(available):
        return base_language(original_language), False
    # min() keeps the first listed language among equally preferred ones.
    return min(candidates, key=_preference), True


def choose_transcript(
    transcripts: Iterable[TranscriptHandle],
    original_language: str | None = None,
    requested_language: str | None = None,
) -> Choice:
    """Pick a track in the requested or spoken language, human captions before automatic.

    Ties keep the order YouTube listed the tracks in.
    """
    available = list(transcripts)
    if not available:
        raise NoCaptions("This video has no captions.")
    if requested_language:
        language, guessed = base_language(requested_language), False
    else:
        language, guessed = _spoken_language(available, original_language)
    matching = [t for t in available if base_language(t.language_code) == language]
    if not matching:
        listed = ", ".join(_languages(available))
        raise LanguageNotAvailable(
            f"No captions in '{requested_language}'. Available languages: {listed}."
        )
    return Choice(min(matching, key=lambda t: t.is_generated), guessed)


def fetch_lines(
    video_id: str, api: TranscriptLister | None = None, language: str | None = None
) -> Captions:
    """Captions in `language` if given, otherwise in the video's spoken language."""
    source = api if api is not None else YouTubeTracks()
    wanted = language
    try:
        tracks = source.list_tracks(video_id)
        choice = choose_transcript(tracks.transcripts, tracks.original_language, language)
        chosen = choice.transcript
        wanted = chosen.language_code
        snippets = list(chosen.fetch())
    except (RequestBlocked, PoTokenRequired) as exc:  # IpBlocked is a RequestBlocked
        raise TranscriptBlocked(
            "YouTube is blocking caption requests from this machine. Paste the transcript instead.",
            wanted,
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
    lines = build_lines([(s.start, s.start + s.duration, s.text) for s in snippets])
    if not lines:
        raise NoCaptions("This video's captions are empty.")
    return Captions(
        language_code=chosen.language_code,
        is_generated=chosen.is_generated,
        language_guessed=choice.language_guessed,
        lines=lines,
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
    lines = build_lines(raw)
    if not lines:
        raise UnreadableUpload(
            "No timed lines found. Paste an .srt or .vtt file, or YouTube's 'Show transcript' text."
        )
    if lines[-1].start > MAX_PASTED_HOURS * 3600:
        raise UnreadableUpload(
            f"The times in this text go past {MAX_PASTED_HOURS} hours. Check it and paste it again."
        )
    return lines
