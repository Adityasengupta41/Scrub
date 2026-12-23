"""Turn every failure into a code and a message that a student can understand."""

from dataclasses import dataclass
from typing import Literal

from ytrag.clients import ProviderError
from ytrag.deadline import OutOfTime
from ytrag.jobs import TooManyJobs
from ytrag.limits import DailyBudgetUsed, LimitReached
from ytrag.service import NotIndexed, StillIndexing, UploadRefused
from ytrag.transcript import (
    InvalidUrl,
    NoCaptions,
    TranscriptBlocked,
    TranscriptError,
    UnreadableUpload,
    VideoUnavailable,
)

ErrorCode = Literal[
    "INVALID_URL",
    "NO_CAPTIONS",
    "VIDEO_UNAVAILABLE",
    "TRANSCRIPT_BLOCKED",
    "NOT_INDEXED",
    "DAILY_LIMIT",
    "BUSY",
    "INVALID_REQUEST",
]


@dataclass(frozen=True)
class ErrorReply:
    status: int
    code: ErrorCode
    message: str


PASTE_HELP = (
    'You can still use it: on YouTube, open the video\'s description, choose "Show transcript", '
    "copy the text in that panel and paste it here."
)
INVALID_URL = ErrorReply(
    400,
    "INVALID_URL",
    "That is not a YouTube video link. Copy the link from YouTube and try again.",
)
NO_CAPTIONS = ErrorReply(
    422,
    "NO_CAPTIONS",
    "This video has no captions on YouTube. If you have its captions as an .srt or .vtt file, "
    "paste the text of the file here.",
)
VIDEO_UNAVAILABLE = ErrorReply(
    404,
    "VIDEO_UNAVAILABLE",
    "This video cannot be opened. It may be private, deleted or age-restricted.",
)
TRANSCRIPT_BLOCKED = ErrorReply(
    503,
    "TRANSCRIPT_BLOCKED",
    f"YouTube is not letting this site read the video's captions right now. {PASTE_HELP}",
)
NOT_INDEXED = ErrorReply(
    404, "NOT_INDEXED", "This video has not been added yet. Paste its link first."
)
STILL_INDEXING = ErrorReply(
    409, "NOT_INDEXED", "This video is still being prepared. Try again in a moment."
)
DAILY_LIMIT = ErrorReply(
    429,
    "DAILY_LIMIT",
    "Today's free limit for new questions is used up. Come back tomorrow. Questions that were "
    "already answered still work.",
)
BUSY = ErrorReply(503, "BUSY", "The service is busy. Wait a minute and try again.")
TOO_MANY_JOBS = ErrorReply(
    503, "BUSY", "Several videos are being prepared right now. Try again in a minute."
)
CAPTIONS_FAILED = ErrorReply(
    503, "BUSY", "The captions could not be read from YouTube just now. Try again in a minute."
)
UNEXPECTED = ErrorReply(500, "BUSY", "Something went wrong on our side. Try again in a minute.")


def _limit_reply(exc: LimitReached) -> ErrorReply:
    wait = "1 minute" if exc.wait_minutes == 1 else f"{exc.wait_minutes} minutes"
    if exc.action == "upload":
        message = f"Too many transcripts were pasted from your network. Try again in {wait}."
    else:
        message = (
            "You, or others on your network, have asked a lot of new questions this hour. "
            f"Try again in {wait}. Questions that were already answered still work."
        )
    return ErrorReply(429, "BUSY", message)


def error_reply(exc: Exception) -> ErrorReply:
    """The reply for a failure. Text from providers is never passed on to the visitor."""
    match exc:
        case InvalidUrl():
            return INVALID_URL
        case NoCaptions():
            return NO_CAPTIONS
        case VideoUnavailable():
            return VIDEO_UNAVAILABLE
        case TranscriptBlocked():
            return TRANSCRIPT_BLOCKED
        case UploadRefused():
            return ErrorReply(409, "INVALID_REQUEST", str(exc))
        case UnreadableUpload():
            return ErrorReply(422, "INVALID_REQUEST", str(exc))
        case TranscriptError():
            return CAPTIONS_FAILED
        case NotIndexed():
            return NOT_INDEXED
        case StillIndexing():
            return STILL_INDEXING
        case TooManyJobs():
            return TOO_MANY_JOBS
        case LimitReached():
            return _limit_reply(exc)
        case DailyBudgetUsed():
            return DAILY_LIMIT
        case ProviderError():
            return DAILY_LIMIT if exc.daily_limit else BUSY
        case OutOfTime():
            return BUSY
        case _:
            return UNEXPECTED
