import json
from collections.abc import Iterator

import pytest
from fakes import World
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse

from ytrag.cache import COLLECTION as CACHE
from ytrag.clients import ProviderError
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
    assert result.reranked_by == "none"
    assert world.client.count(CACHE).count == 0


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
