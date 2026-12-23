"""Captions from Supadata, for when YouTube blocks this server. One video costs one credit."""

import threading
import time
from collections.abc import Callable

import httpx
from pydantic import BaseModel, Field, ValidationError

from ytrag.models import Captions
from ytrag.transcript import (
    NoCaptions,
    TranscriptBlocked,
    VideoUnavailable,
    base_language,
    build_lines,
)

TRANSCRIPT_URL = "https://api.supadata.ai/v1/transcript"
TIMEOUT_S = 30.0
# Supadata may answer with a job to ask about. The free plan allows one request a second.
JOB_WAIT_S = 2.0
JOB_CHECKS = 30
REQUEST_GAP_S = 1.1  # a little over the second, since requests do not all travel equally fast


class _Cue(BaseModel):
    text: str
    offset: float = Field(ge=0)  # milliseconds, like the duration
    duration: float = Field(ge=0)


class _Transcript(BaseModel):
    content: list[_Cue]
    lang: str = Field(min_length=1)


class Supadata:
    def __init__(
        self,
        api_key: str,
        http: httpx.Client,
        wait: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._headers = {"x-api-key": api_key}
        self._http = http
        self._wait = wait
        self._clock = clock
        self._next_request_at = 0.0
        self._lock = threading.Lock()

    def fetch(self, video_id: str, language: str | None = None) -> Captions:
        """The video's own captions, in `language` if Supadata has them, otherwise in any.

        A failure is not tried again here, because the second try could cost another credit. It is
        raised as TranscriptBlocked: YouTube has blocked us, and pasting is what is left.
        """
        with self._lock:  # one video at a time, because of the limit of one request a second
            body = self._start(video_id, language)
            if "jobId" in body:
                body = self._finished(str(body["jobId"]))
        return _captions(body, language)

    def _start(self, video_id: str, language: str | None) -> dict:
        params = {
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "mode": "native",  # never captions made by AI, which cost 2 credits a minute
            "text": "false",
        }
        if language is not None:
            params["lang"] = base_language(language)
        response = self._get(TRANSCRIPT_URL, params)
        if response.status_code == 206:
            raise NoCaptions("This video has no captions.")
        if response.status_code == 404:  # deleted or private
            raise VideoUnavailable(f"Supadata: there is no video {video_id}.")
        return _body(response)

    def _finished(self, job_id: str) -> dict:
        for _ in range(JOB_CHECKS):
            self._wait(JOB_WAIT_S)
            body = _body(self._get(f"{TRANSCRIPT_URL}/{job_id}", {}))
            if body.get("status") == "completed":
                return body
            if body.get("status") == "failed":
                error = body.get("error")
                if isinstance(error, dict) and error.get("error") == "transcript-unavailable":
                    raise NoCaptions("This video has no captions.")
                raise TranscriptBlocked("Supadata: the job failed.")
        raise TranscriptBlocked("Supadata: the job took too long.")

    def _get(self, url: str, params: dict[str, str]) -> httpx.Response:
        self._wait(max(0.0, self._next_request_at - self._clock()))
        try:
            return self._http.get(url, params=params, headers=self._headers, timeout=TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise TranscriptBlocked(f"Supadata: {type(exc).__name__}.") from None
        finally:
            self._next_request_at = self._clock() + REQUEST_GAP_S


def _body(response: httpx.Response) -> dict:
    if response.is_error:
        raise TranscriptBlocked(f"Supadata: HTTP {response.status_code}.")
    try:
        body = response.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise TranscriptBlocked("Supadata: the reply is not a JSON object.")
    return body


def _captions(body: dict, language: str | None) -> Captions:
    try:
        transcript = _Transcript.model_validate(body)
    except ValidationError:
        raise TranscriptBlocked("Supadata: the reply has an unexpected shape.") from None
    lines = build_lines(
        [
            (cue.offset / 1000, (cue.offset + cue.duration) / 1000, cue.text)
            for cue in transcript.content
        ]
    )
    if not lines:
        raise NoCaptions("This video's captions are empty.")
    as_asked = language is not None and base_language(language) == base_language(transcript.lang)
    return Captions(
        language_code=transcript.lang,
        is_generated=None,
        # Supadata names no other languages, even for a dubbed video that has them.
        language_guessed=not as_asked,
        lines=lines,
        source="supadata",
    )
