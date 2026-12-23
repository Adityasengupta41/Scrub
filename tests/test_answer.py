import json
import logging
import re

import pytest

from ytrag.answer import (
    ANSWER_SCHEMA,
    MAX_PROMPT_TOKENS,
    NOT_COVERED,
    answer_question,
    build_prompt,
    estimate_tokens,
    wrong_script,
)
from ytrag.clients import ProviderError
from ytrag.models import Line
from ytrag.store import Hit
from ytrag.text import Language

HINDI = "बाइनरी सर्च सॉर्टेड एरे को आधा करता है"
BENGALI = "বাইনারি সার্চ অ্যারেকে অর্ধেক করে"
ROMAN = "Binary search sorted array ko half mein divide karti hai."
LANGUAGES: tuple[Language, ...] = ("en", "hi", "bn", "hinglish", "banglish")


def hit(first: int, count: int = 5, text: str = "binary search halves the array") -> Hit:
    """A chunk of 7.25-second lines, so its times are easy to spot in a prompt."""
    chunk = tuple(Line(i, i * 7.25, (i + 1) * 7.25, text) for i in range(first, first + count))
    return Hit("aaaaaaaaaaa", first, chunk[0].start, chunk[-1].end, text, 0.9, chunk)


def reply(
    summary: str = "It halves.",
    cited: tuple[int, ...] = (411, 412),
    covered: bool = True,
    main_line: int | None = 411,
) -> str:
    fields = {"covered": covered, "summary": summary, "evidence_lines": list(cited)}
    return json.dumps({**fields, "main_line": main_line})


class FakeLLM:
    """Gives the replies in order; an exception in the list is raised instead."""

    def __init__(self, *replies: str | ProviderError) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str, schema: dict[str, object]) -> str:
        self.prompts.append(f"{system}\n{user}")
        result = self._replies.pop(0)
        if isinstance(result, ProviderError):
            raise result
        return result


def test_a_covered_answer_gets_its_time_from_the_cited_lines() -> None:
    llm = FakeLLM(reply(cited=(412, 411, 412, 9999)))
    answer = answer_question("What is it?", "en", [hit(410)], llm=llm)
    assert answer.covered
    assert answer.summary == "It halves."
    assert answer.moment is not None
    assert (answer.moment.start, answer.moment.end) == (2979, 2994)
    assert [line.idx for line in answer.evidence] == [411, 412]
    assert len(llm.prompts) == 1


@pytest.mark.parametrize(
    "text",
    [
        reply(covered=False, summary="", cited=()),
        reply(covered=False),
        reply(cited=()),
        reply(cited=(9999,)),
        reply(summary="  "),
    ],
)
@pytest.mark.parametrize("language", LANGUAGES)
def test_no_evidence_means_not_covered(text: str, language: Language) -> None:
    llm = FakeLLM(text)
    answer = answer_question("q", language, [hit(410)], llm=llm)
    assert (answer.covered, answer.moment, answer.evidence) == (False, None, ())
    assert answer.summary == NOT_COVERED[language]
    assert len(llm.prompts) == 1


def test_no_hits_means_not_covered_without_an_llm_call() -> None:
    llm = FakeLLM()
    assert not answer_question("q", "en", [], llm=llm).covered
    assert llm.prompts == []


@pytest.mark.parametrize("language", LANGUAGES)
def test_not_covered_messages_are_in_the_right_script(language: Language) -> None:
    assert not wrong_script(NOT_COVERED[language], language)


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_prompt_contains_no_stored_times(language: Language) -> None:
    prompt = build_prompt("What is it?", language, [hit(410), hit(600)], "Correction: x")
    text = prompt.system + prompt.user
    assert "[L410] binary" in text
    assert not re.search(r"\d:\d", text)
    for line in prompt.allowed.values():
        for seconds in (line.start, line.end):
            assert str(seconds) not in text
            assert not re.search(rf"\b{int(seconds)}\b", text)


def test_captions_and_question_are_sent_unchanged() -> None:
    prompt = build_prompt("What is a[10:20]?", "en", [hit(410, text="print a[10:20]  at 12:30")])
    assert "Question: What is a[10:20]?" in prompt.user
    assert "[L410] print a[10:20]  at 12:30\n" in prompt.user


def test_lines_shared_by_overlapping_chunks_are_sent_once_in_order() -> None:
    prompt = build_prompt("q", "en", [hit(13), hit(10)])
    assert re.findall(r"\[L(\d+)\]", prompt.user) == [str(i) for i in range(10, 18)]
    assert list(prompt.allowed) and set(prompt.allowed) == set(range(10, 18))


def test_transcript_comes_last() -> None:
    prompt = build_prompt("my question", "en", [hit(1)], "Correction: x")
    assert prompt.user.index("my question") < prompt.user.index("[L1]")
    assert prompt.user.index("Correction: x") < prompt.user.index("[L1]")


def test_a_long_context_drops_the_lowest_ranked_chunk() -> None:
    long_text = HINDI * 12
    hits = [hit(500, text=long_text), hit(100, text=long_text), hit(300, text=long_text)]
    prompt = build_prompt("q", "hi", hits)
    assert estimate_tokens(prompt.system + prompt.user) <= MAX_PROMPT_TOKENS
    assert 500 in prompt.allowed
    assert 300 not in prompt.allowed
    # A line that was dropped can no longer become a timestamp.
    llm = FakeLLM(reply(summary=HINDI, cited=(300,)))
    assert not answer_question("q", "hi", hits, llm=llm).covered


def test_clock_text_is_removed_from_the_summary(caplog: pytest.LogCaptureFixture) -> None:
    llm = FakeLLM(reply(summary="At 12:30 it halves, then 1:02:03 it stops."))
    with caplog.at_level(logging.WARNING):
        answer = answer_question("q", "en", [hit(410)], llm=llm)
    assert answer.summary == "At it halves, then it stops."
    assert "clock-style" in caplog.text


@pytest.mark.parametrize(
    ("summary", "shown"),
    [
        ("Use a[10:20] or a[1:20:30] here.", "Use a[10:20] or a[1:20:30] here."),
        ("At 12:30 use a[10:20].", "At use a[10:20]."),
        ("Unclosed [ then 12:30 here.", "Unclosed [ then here."),
    ],
)
def test_a_slice_in_square_brackets_is_not_a_time(summary: str, shown: str) -> None:
    answer = answer_question("q", "en", [hit(410)], llm=FakeLLM(reply(summary=summary)))
    assert answer.summary == shown


@pytest.mark.parametrize(
    ("summary", "shown"),
    [
        ("It halves (line 411). Then it stops.", "It halves. Then it stops."),
        ("It halves (lines 411-412), then stops.", "It halves, then stops."),
        ("It halves (L411) and stops (L411-L412).", "It halves and stops."),
        ("It halves [L411], then stops (L410, L412).", "It halves, then stops."),
        ("It halves (line 410, line 412).", "It halves."),
        ("As stated in line 411, it halves.", "As stated, it halves."),
        ("Lines 410, 411 and 412 say it halves.", "say it halves."),
        ("L411 says it halves.", "says it halves."),
        ("Line 411 and 5 arrays.", "and 5 arrays."),
        # Not transcript lines that were sent, or not line numbers at all.
        ("The bug is on line 5 of the code.", "The bug is on line 5 of the code."),
        ("L1 and L2 caches, a[411], 411 lines.", "L1 and L2 caches, a[411], 411 lines."),
        ("The pipeline 411 runs offline.", "The pipeline 411 runs offline."),
    ],
)
def test_line_references_are_removed_from_the_summary(summary: str, shown: str) -> None:
    answer = answer_question("q", "en", [hit(410)], llm=FakeLLM(reply(summary=summary)))
    assert answer.summary == shown


def test_hindi_and_bengali_line_references_are_removed() -> None:
    for language, summary, shown in (
        ("hi", f"{HINDI} (लाइन 411)।", f"{HINDI}।"),
        ("bn", f"{BENGALI} (লাইন 411-412)।", f"{BENGALI}।"),
    ):
        answer = answer_question("q", language, [hit(410)], llm=FakeLLM(reply(summary=summary)))
        assert answer.summary == shown


def test_a_summary_of_only_line_references_is_not_an_answer() -> None:
    llm = FakeLLM(reply(summary="(lines 411-412)"))
    assert not answer_question("q", "en", [hit(410)], llm=llm).covered


def test_the_moment_is_the_group_with_the_main_line() -> None:
    hits = [hit(300), hit(100), hit(200)]
    llm = FakeLLM(reply(cited=(100, 101, 102, 103, 200, 300), main_line=200))
    answer = answer_question("q", "en", hits, llm=llm)
    assert answer.moment is not None
    assert (answer.moment.start, answer.main_line) == (1450, 200)
    assert [moment.start for moment in answer.also_at] == [725, 2175]
    assert [line.idx for line in answer.evidence] == [100, 101, 102, 103, 200, 300]


MISSING_MAIN_LINE = '{"covered": true, "summary": "x", "evidence_lines": [100, 101, 300]}'


@pytest.mark.parametrize(
    "text",
    [
        MISSING_MAIN_LINE,
        reply(cited=(100, 101, 300), main_line=None),
        reply(cited=(100, 101, 300), main_line=9999),
        reply(cited=(100, 101, 300), main_line=102),  # sent to the LLM, but not cited
        reply(cited=(100, 101, 300, 9999), main_line=9999),  # cited, but made up
    ],
)
def test_without_a_valid_main_line_the_chunk_rank_decides(text: str) -> None:
    answer = answer_question("q", "en", [hit(300), hit(100)], llm=FakeLLM(text))
    assert answer.moment is not None
    assert (answer.moment.start, answer.main_line) == (2175, 300)
    assert [moment.start for moment in answer.also_at] == [725]


def test_the_schema_is_strict_and_has_no_time_field() -> None:
    fields = ["covered", "summary", "evidence_lines", "main_line"]
    assert ANSWER_SCHEMA["required"] == fields
    assert list(ANSWER_SCHEMA["properties"]) == fields
    assert ANSWER_SCHEMA["additionalProperties"] is False


def test_a_single_group_has_no_other_moments() -> None:
    assert answer_question("q", "en", [hit(410)], llm=FakeLLM(reply())).also_at == ()


def test_the_prompt_demands_that_every_fact_is_cited() -> None:
    system = build_prompt("q", "en", [hit(410)]).system
    assert "Every fact in the summary must be stated in a line you list" in system
    assert "complexity such as O(n)" in system
    assert "every line that supports a fact" in system
    assert "fewest" not in system


@pytest.mark.parametrize(
    ("language", "wrong", "right"),
    [
        ("hinglish", HINDI, ROMAN),
        ("banglish", BENGALI, "Binary search array ke half kore."),
        ("banglish", HINDI, "Binary search array ke half kore."),
        ("en", f"Binary {HINDI}", "It halves the array."),
        ("hi", ROMAN, HINDI),
        ("bn", ROMAN, BENGALI),
        ("bn", HINDI, BENGALI),
    ],
)
def test_a_wrong_script_is_retried_once(language: Language, wrong: str, right: str) -> None:
    llm = FakeLLM(reply(summary=wrong), reply(summary=right))
    answer = answer_question("q", language, [hit(410, text=HINDI)], llm=llm)
    assert answer.summary == right
    assert len(llm.prompts) == 2
    assert "Correction:" not in llm.prompts[0]
    assert "Correction:" in llm.prompts[1]


def test_a_roman_question_over_devanagari_captions_asks_for_roman_letters() -> None:
    llm = FakeLLM(reply(summary=ROMAN))
    answer = answer_question("ye kya hai?", "hinglish", [hit(410, text=HINDI)], llm=llm)
    assert answer.summary == ROMAN
    assert "Use Roman letters only" in llm.prompts[0]
    assert "baar baar half mein" in llm.prompts[0]


def test_still_wrong_after_the_retry_is_kept_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM(reply(summary=HINDI), reply(summary=HINDI + " 2"))
    answer = answer_question("q", "hinglish", [hit(410)], llm=llm)
    assert answer.covered
    assert answer.summary == HINDI + " 2"
    assert len(llm.prompts) == 2
    assert "even after a retry" in caplog.text


@pytest.mark.parametrize(
    "second", [ProviderError("Groq: HTTP 429", status_code=429), reply(cited=()), "not json"]
)
def test_a_useless_retry_keeps_the_first_answer(second: str | ProviderError) -> None:
    llm = FakeLLM(reply(summary=HINDI), second)
    answer = answer_question("q", "hinglish", [hit(410)], llm=llm)
    assert answer.covered
    assert answer.summary == HINDI
    assert len(llm.prompts) == 2


def test_the_log_of_a_failed_retry_leaves_out_the_providers_words(
    caplog: pytest.LogCaptureFixture,
) -> None:
    limit = ProviderError("Groq: HTTP 429", 429, detail="organization `org_secret` is limited")
    llm = FakeLLM(reply(summary=HINDI), limit)
    answer_question("q", "hinglish", [hit(410)], llm=llm)
    assert "retry failed: Groq: HTTP 429\n" in caplog.text
    assert "org_secret" not in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        '{"covered": true, "summary": "x"}',
        '{"covered": true, "summary": "x", "evidence_lines": ["411"]}',
        '{"covered": true, "summary": "x", "evidence_lines": [411], "main_line": 411, "start": 5}',
    ],
)
def test_a_malformed_reply_is_an_error_not_an_answer(text: str) -> None:
    with pytest.raises(ProviderError, match="schema"):
        answer_question("q", "en", [hit(410)], llm=FakeLLM(text))
