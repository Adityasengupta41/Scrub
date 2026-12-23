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


def test_an_answer_given_back_frees_the_session_the_address_and_the_budget() -> None:
    limits = Limits()
    for _ in range(QUESTIONS_PER_HOUR - 1):
        limits.take_answer("s", "203.0.113.7")
    limits.take_answer("s", "203.0.113.7")()
    counts = {name: len(times) for name, times in limits._questions._used.items()}
    assert counts == {"session:s": QUESTIONS_PER_HOUR - 1, "ip:203.0.113.7": QUESTIONS_PER_HOUR - 1}
    assert limits._budget._used == QUESTIONS_PER_HOUR - 1
    limits.take_answer("s", "203.0.113.7")
    with pytest.raises(LimitReached):
        limits.take_answer("s", "203.0.113.7")


def test_a_question_refused_by_the_daily_budget_does_not_use_the_hourly_limits() -> None:
    limits = Limits()
    limits._budget = DailyBudget(0)
    for _ in range(QUESTIONS_PER_HOUR + 1):
        with pytest.raises(DailyBudgetUsed):
            limits.take_answer("s", "203.0.113.7")


def test_giving_back_removes_only_that_use_and_forgives_a_forgotten_one() -> None:
    now = 0.0
    limiter = HourlyLimiter("question", clock=lambda: now)
    first = limiter.take({"a": 2})
    now = 60.0
    second = limiter.take({"a": 2})
    limiter.give_back(["a"], second)
    assert limiter._used == {"a": [first]}
    now = WINDOW_S + 1
    limiter.take({"b": 2})
    limiter.give_back(["a"], first)
    assert limiter._used == {"b": [now]}


def test_giving_back_yesterdays_answer_does_not_add_to_today() -> None:
    day = date(2026, 12, 31)
    budget = DailyBudget(1, today=lambda: day)
    yesterday = budget.take()
    day = date(2027, 1, 1)
    budget.take()
    budget.give_back(yesterday)
    with pytest.raises(DailyBudgetUsed):
        budget.take()
