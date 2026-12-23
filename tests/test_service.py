import json
from collections.abc import Iterator
from dataclasses import replace

import httpx
import pytest
from fakes import World
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse

from ytrag.cache import COLLECTION as CACHE
from ytrag.clients import JinaReranker, ProviderError
from ytrag.retrieval import EmptyQuestion
from ytrag.service import STAGES, NotIndexed, ask

VIDEO = "aaaaaaaaaaa"
OTHER = "bbbbbbbbbbb"
QUESTION = "What is binary search?"
REWORDED = "What does binary search mean?"


@pytest.fixture
def world() -> Iterator[World]:
    made = World()
    made.index(VIDEO)
    yield made
    made.close()


def test_only_the_first_ask_calls_the_llm_and_an_exact_hit_does_not_embed(world: World) -> None:
    results, embedded = [], []
    for question in (QUESTION, QUESTION, REWORDED):
        results.append(ask(world.services, VIDEO, question))
        embedded.append(world.embedder.calls)
    assert [result.cache.status for result in results] == ["miss", "exact", "semantic"]
    assert results[0].answer.covered
    assert results[0].answer == results[1].answer == results[2].answer
    assert embedded == [1, 1, 2]
    assert len(world.llm.prompts) == 1


def test_only_lines_of_this_video_reach_the_llm(world: World) -> None:
    world.index(OTHER, word="binary search")
    ask(world.services, VIDEO, QUESTION)
    assert "[L3] line 3" in world.llm.prompts[0]
    assert "[L3] binary search 3" not in world.llm.prompts[0]


def test_a_chosen_language_overrides_the_detected_one(world: World) -> None:
    assert ask(world.services, VIDEO, QUESTION).answer.language == "en"
    chosen = ask(world.services, VIDEO, QUESTION, "hinglish")
    assert (chosen.answer.language, chosen.cache.status) == ("hinglish", "miss")


def test_the_hook_runs_only_for_a_new_answer_and_can_stop_it(world: World) -> None:
    class Stop(Exception):
        pass

    def stop() -> None:
        raise Stop

    with pytest.raises(Stop):
        ask(world.services, VIDEO, QUESTION, before_new_answer=stop)
    assert world.llm.prompts == []
    ask(world.services, VIDEO, QUESTION)
    assert ask(world.services, VIDEO, QUESTION, before_new_answer=stop).answer.covered
    assert ask(world.services, VIDEO, REWORDED, before_new_answer=stop).answer.covered


def test_every_stage_has_a_time(world: World) -> None:
    assert set(ask(world.services, VIDEO, QUESTION).timings_ms) == set(STAGES)
    hit = ask(world.services, VIDEO, QUESTION).timings_ms
    assert [hit[stage] for stage in ("embed", "search", "rerank", "llm")] == [0, 0, 0, 0]


def test_an_llm_error_is_raised_and_not_stored(world: World) -> None:
    world.llm.error = ProviderError("Groq: HTTP 500", 500)
    with pytest.raises(ProviderError):
        ask(world.services, VIDEO, QUESTION)
    assert world.client.count(CACHE).count == 0


def test_asking_while_jina_is_down_answers_but_stores_nothing(world: World) -> None:
    world.jina.error = ProviderError("Jina: HTTP 402", 402)
    result = ask(world.services, VIDEO, QUESTION)
    assert result.answer.covered
    assert result.retrieval is not None and result.retrieval.reranked_by == "none"
    assert result.answer.start_line is None
    assert world.client.count(CACHE).count == 0


class WindowJina:
    """Keeps the chunk order, then replies to the call that chooses the start."""

    def __init__(self, reply: list[float] | ProviderError) -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        self.calls.append((question, texts))
        if len(self.calls) == 1:
            return [1.0] * len(texts)
        if isinstance(self.reply, ProviderError):
            raise self.reply
        return self.reply


def cite(world: World, monkeypatch: pytest.MonkeyPatch, cited: list[int]) -> None:
    """The LLM cites these lines, and calls the first one the main line."""
    reply = {
        "covered": True,
        "summary": "It halves.",
        "evidence_lines": cited,
        "main_line": cited[0],
    }
    monkeypatch.setattr(world.llm, "complete_json", lambda *args: json.dumps(reply))


def test_the_moment_starts_at_the_window_jina_likes_best_and_repeats_do_not_ask_jina(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    cite(world, monkeypatch, [3, 4, 15])
    jina = WindowJina([0.1, 0.2, 0.9])
    services = replace(world.services, jina=jina)
    first = ask(services, VIDEO, QUESTION)
    assert jina.calls[1] == (QUESTION, ["line 3 line 4", "line 4", "line 15"])
    assert first.answer.start_line == 15
    assert first.answer.moment is not None
    assert first.answer.moment.start == 55  # line 15 starts at 60
    assert [moment.start for moment in first.answer.also_at] == [12]

    repeats = [ask(services, VIDEO, question) for question in (QUESTION, REWORDED)]
    assert [repeat.cache.status for repeat in repeats] == ["exact", "semantic"]
    assert all(repeat.answer == first.answer for repeat in repeats)
    assert len(jina.calls) == 2


@pytest.mark.parametrize(
    "error", [ProviderError("Jina: HTTP 500", 500), ProviderError("Jina: ReadTimeout")]
)
def test_a_failed_start_choice_uses_the_main_line_and_is_tried_once(
    world: World, monkeypatch: pytest.MonkeyPatch, error: ProviderError
) -> None:
    cite(world, monkeypatch, [3, 4, 15])
    jina = WindowJina(error)
    services = replace(world.services, jina=jina)
    first = ask(services, VIDEO, QUESTION)
    assert first.answer.start_line is None
    assert first.answer.moment is not None and first.answer.moment.start == 12
    assert ask(services, VIDEO, QUESTION).answer == first.answer
    assert len(jina.calls) == 2


def test_the_log_leaves_out_the_question_that_jina_quotes(
    world: World, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cite(world, monkeypatch, [3, 4, 15])
    results = [{"index": 0, "relevance_score": 0.5}]
    replies = iter(
        [
            httpx.Response(200, json={"results": results}),  # ranks the one chunk
            httpx.Response(422, json={"detail": f"bad query: {QUESTION}"}),
        ]
    )
    with httpx.Client(transport=httpx.MockTransport(lambda request: next(replies))) as http:
        services = replace(world.services, jina=JinaReranker("jina-key", "m", http))
        assert ask(services, VIDEO, QUESTION).answer.covered
    assert "The moment starts by the main line: Jina: HTTP 422\n" in caplog.text
    assert QUESTION not in caplog.text


def test_one_cited_line_uses_the_main_line_without_asking_jina(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    cite(world, monkeypatch, [15])
    jina = WindowJina([1.0])
    answer = ask(replace(world.services, jina=jina), VIDEO, QUESTION).answer
    assert answer.start_line is None
    assert answer.moment is not None and answer.moment.start == 60
    assert len(jina.calls) == 1


def test_an_unknown_video_and_an_empty_question_are_refused(world: World) -> None:
    with pytest.raises(NotIndexed):
        ask(world.services, OTHER, QUESTION)
    with pytest.raises(EmptyQuestion):
        ask(world.services, VIDEO, "  ")


@pytest.mark.parametrize(("summary", "cited"), [("It halves.", [9999]), ("", [3])])
def test_a_claimed_answer_without_evidence_is_not_stored(
    world: World, monkeypatch: pytest.MonkeyPatch, summary: str, cited: list[int]
) -> None:
    bad = {"covered": True, "summary": summary, "evidence_lines": cited, "main_line": cited[0]}
    with monkeypatch.context() as broken:
        broken.setattr(world.llm, "complete_json", lambda *args: json.dumps(bad))
        assert not ask(world.services, VIDEO, QUESTION).answer.covered
    again = ask(world.services, VIDEO, QUESTION)
    assert (again.cache.status, again.answer.covered) == ("miss", True)


def test_a_rate_limited_cache_does_not_lose_the_answer(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise ResourceExhaustedResponse("slow down", 3)

    monkeypatch.setattr(world.services.cache, "save", fail)
    assert ask(world.services, VIDEO, QUESTION).answer.covered
