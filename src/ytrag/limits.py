"""Limit new answers and uploads, since everyone shares the free quotas.

Counts are kept in memory only, so a restart clears them and no address is ever stored.
"""

import math
import threading
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Literal

QUESTIONS_PER_HOUR = 10  # for one session
# Higher, because a hostel or campus often shares one address.
QUESTIONS_PER_HOUR_PER_IP = 30
UPLOADS_PER_HOUR = 3
WINDOW_S = 3600.0
# Groq allows 100 requests a day; the rest is room for retries in the right script.
ANSWERS_PER_DAY = 90

Action = Literal["question", "upload"]


class LimitReached(Exception):
    """The visitor must wait before doing this again."""

    def __init__(self, action: Action, wait_s: float) -> None:
        super().__init__(f"Hourly {action} limit reached; {wait_s:.0f} s to wait")
        self.action = action
        self.wait_minutes = max(1, math.ceil(wait_s / 60))


class DailyBudgetUsed(Exception):
    """The whole site has used today's new answers."""


class HourlyLimiter:
    def __init__(self, action: Action, clock: Callable[[], float] = time.monotonic) -> None:
        self._action = action
        self._clock = clock
        self._lock = threading.Lock()
        self._used: dict[str, list[float]] = {}

    def take(self, limits: dict[str, int]) -> None:
        """Count one use for each name in `limits`, or raise LimitReached and count nothing.

        `limits` maps a visitor's name to the uses it has in an hour.
        """
        with self._lock:
            now = self._clock()
            self._forget_before(now - WINDOW_S)
            waits = [
                times[0] + WINDOW_S - now
                for visitor, limit in limits.items()
                if len(times := self._used.get(visitor, [])) >= limit
            ]
            if waits:
                raise LimitReached(self._action, max(waits))
            for visitor in limits:
                self._used.setdefault(visitor, []).append(now)

    def _forget_before(self, oldest: float) -> None:
        recent = {
            visitor: [used for used in times if used > oldest]
            for visitor, times in self._used.items()
        }
        self._used = {visitor: times for visitor, times in recent.items() if times}


def _today() -> date:
    return datetime.now(UTC).date()


class DailyBudget:
    """New answers for the whole site, per UTC day."""

    def __init__(self, limit: int = ANSWERS_PER_DAY, today: Callable[[], date] = _today) -> None:
        self._limit = limit
        self._today = today
        self._lock = threading.Lock()
        self._day = today()
        self._used = 0

    def take(self) -> None:
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used >= self._limit:
                raise DailyBudgetUsed
            self._used += 1


class Limits:
    """Every limit of the site, made once."""

    def __init__(self) -> None:
        self._questions = HourlyLimiter("question")
        self._uploads = HourlyLimiter("upload")
        self._budget = DailyBudget()

    def take_answer(self, session_id: str, ip: str) -> None:
        """Count one new answer. An answer that later fails counts."""
        # The hourly limit goes first, so a visitor who is over it uses none of the budget.
        self._questions.take(
            {f"session:{session_id}": QUESTIONS_PER_HOUR, f"ip:{ip}": QUESTIONS_PER_HOUR_PER_IP}
        )
        self._budget.take()

    def take_upload(self, ip: str) -> None:
        self._uploads.take({f"ip:{ip}": UPLOADS_PER_HOUR})
