"""One time budget for a whole question, which every call made for it must fit into."""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

# The frontend gives up after 45 seconds; the rest is for the visitor's network.
QUESTION_BUDGET_S = 38.0
# A normal reply takes less than this, so with less time left a call would probably be wasted.
MIN_CALL_S = 3.0
# Qdrant's client takes whole seconds only.
MIN_TIMEOUT_S = 1.0

# Set only inside time_budget. Indexing and the terminal commands have no budget.
_ends_at: ContextVar[float] = ContextVar("ends_at", default=math.inf)


class OutOfTime(Exception):
    """The question's time budget is used up."""


@contextmanager
def time_budget(seconds: float) -> Iterator[None]:
    token = _ends_at.set(monotonic() + seconds)
    try:
        yield
    finally:
        _ends_at.reset(token)


def has_budget() -> bool:
    return _ends_at.get() != math.inf


def has_time(seconds: float) -> bool:
    """Always true without a budget."""
    return _ends_at.get() - monotonic() >= seconds


def call_timeout(own_s: float) -> float:
    """The call's own timeout, or the time left if that is less."""
    left = _ends_at.get() - monotonic()
    if left < MIN_TIMEOUT_S:
        raise OutOfTime("No time is left for this question.")
    return min(own_s, left)
