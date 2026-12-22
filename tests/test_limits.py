from datetime import date

import pytest

from ytrag.limits import (
    QUESTIONS_PER_HOUR,
    WINDOW_S,
    DailyBudget,
    DailyBudgetUsed,
    HourlyLimiter,
    LimitReached,
    Limits,
)


def test_the_window_moves_with_each_use() -> None:
    now = 0.0
    limiter = HourlyLimiter("question", clock=lambda: now)
    for _ in range(10):
        limiter.take({"a": 10})
        now += 60
    with pytest.raises(LimitReached) as caught:
        limiter.take({"a": 10})
    assert caught.value.wait_minutes == 50
    limiter.take({"b": 10})

    now = WINDOW_S  # the first use is now an hour old; the second is not
    limiter.take({"a": 10})
    with pytest.raises(LimitReached):
        limiter.take({"a": 10})


def test_a_refused_use_counts_for_no_one() -> None:
    limiter = HourlyLimiter("question", clock=lambda: 0.0)
    limiter.take({"ip": 1})
    with pytest.raises(LimitReached):
        limiter.take({"session": 1, "ip": 1})
    limiter.take({"session": 1})


def test_old_visitors_are_forgotten() -> None:
    now = 0.0
    limiter = HourlyLimiter("question", clock=lambda: now)
    limiter.take({"a": 10})
    now = WINDOW_S + 1
    limiter.take({"b": 10})
    assert set(limiter._used) == {"b"}


def test_the_daily_budget_starts_again_the_next_day() -> None:
    day = date(2026, 12, 31)
    budget = DailyBudget(2, today=lambda: day)
    budget.take()
    budget.take()
    with pytest.raises(DailyBudgetUsed):
        budget.take()
    day = date(2027, 1, 1)
    budget.take()


def test_a_visitor_over_the_hourly_limit_uses_no_budget() -> None:
    limits = Limits()
    for _ in range(QUESTIONS_PER_HOUR):
        limits.take_answer("s", "203.0.113.7")
    with pytest.raises(LimitReached):
        limits.take_answer("s", "203.0.113.7")
    assert limits._budget._used == QUESTIONS_PER_HOUR
