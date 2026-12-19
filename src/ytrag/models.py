"""Shared dataclasses."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    idx: int  # position in the full transcript, 0-based
    start: float  # seconds, from YouTube
    end: float
    text: str


@dataclass(frozen=True)
class Captions:
    language_code: str
    is_generated: bool
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    title: str
    channel: str | None
