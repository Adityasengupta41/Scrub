import pytest

from ytrag.limits import QUESTIONS_PER_WINDOW, WINDOW_S, LimitReached, QuestionLimiter


def test_ten_questions_an_hour_for_each_session() -> None:
    now = 0.0
    limiter = QuestionLimiter(clock=lambda: now)
    for _ in range(QUESTIONS_PER_WINDOW):
        limiter.take("a")
        now += 60
    with pytest.raises(LimitReached) as caught:
        limiter.take("a")
    assert caught.value.wait_minutes == 50
    limiter.take("b")

    now = WINDOW_S  # the first question is now an hour old; the second is not
    limiter.take("a")
    with pytest.raises(LimitReached):
        limiter.take("a")


def test_old_sessions_are_forgotten() -> None:
    now = 0.0
    limiter = QuestionLimiter(clock=lambda: now)
    limiter.take("a")
    now = WINDOW_S + 1
    limiter.take("b")
    assert set(limiter._asked) == {"b"}
