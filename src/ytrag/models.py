"""Shared dataclasses."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Line:
    idx: int  # position in the full transcript, 0-based
    start: float  # seconds, from YouTube
    end: float
    text: str


@dataclass(frozen=True)
class Chunk:
    idx: int  # position among the video's chunks, 0-based
    lines: tuple[Line, ...]  # whole lines, in order, never empty

    @property
    def start(self) -> float:
        return self.lines[0].start

    @property
    def end(self) -> float:
        return self.lines[-1].end

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines)


@dataclass(frozen=True)
class Captions:
    language_code: str
    is_generated: bool | None  # None: Supadata does not tell
    language_guessed: bool  # True when the spoken language could not be told for sure
    lines: tuple[Line, ...]
    source: Literal["youtube", "supadata"] = "youtube"


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    title: str
    channel: str | None
