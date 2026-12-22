"""Limit how many new questions one visitor can ask, since everyone shares Groq's daily quota."""

import math
import threading
import time
from collections.abc import Callable

QUESTIONS_PER_WINDOW = 10
WINDOW_S = 3600.0


class LimitReached(Exception):
    """The visitor must wait before asking another new question."""

    def __init__(self, wait_s: float) -> None:
        super().__init__(f"Question limit reached; {wait_s:.0f} s to wait")
        self.wait_minutes = max(1, math.ceil(wait_s / 60))


class QuestionLimiter:
    """Counts in memory, so a restart clears it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._asked: dict[str, list[float]] = {}

    def take(self, session_id: str) -> None:
        """Count one new question, or raise LimitReached. A question that later fails counts."""
        with self._lock:
            now = self._clock()
            self._forget_before(now - WINDOW_S)
            times = self._asked.setdefault(session_id, [])
            if len(times) >= QUESTIONS_PER_WINDOW:
                raise LimitReached(times[0] + WINDOW_S - now)
            times.append(now)

    def _forget_before(self, oldest: float) -> None:
        recent = {
            session_id: [asked for asked in times if asked > oldest]
            for session_id, times in self._asked.items()
        }
        self._asked = {session_id: times for session_id, times in recent.items() if times}
