"""A question's time budget, against services that are slow or hang. The clock is a fake one."""

import json
import math
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from itertools import product

import httpx
import pytest
from fakes import VECTOR, World
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException

from ytrag.api import create_app
from ytrag.clients import CloudflareEmbedder, GroqLLM, JinaReranker, ProviderError
from ytrag.deadline import QUESTION_BUDGET_S, OutOfTime, call_timeout, has_time, time_budget
from ytrag.retrieval import rerank_hits
from ytrag.store import Hit

VIDEO = "aaaaaaaaaaa"
SESSION = {"X-Session-Id": "session-one-aaaaaa"}
HANG = math.inf
FAST = 0.5
PROVIDERS = {"api.cloudflare.com": "cloudflare", "api.jina.ai": "jina", "api.groq.com": "groq"}
QDRANT_CALLS = ("scroll", "retrieve", "query_points", "upsert")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    made = Clock()
    monkeypatch.setattr("ytrag.deadline.monotonic", made)
    return made


class SlowWorld(World):
    """The real provider clients, over services that take `delays` seconds to reply."""

    def __init__(self, clock: Clock, delays: dict[str, float], summary: str = "It halves.") -> None:
        super().__init__()
        self.index(VIDEO)
        self.clock = clock
        self.delays = delays
        self.summary = summary
        self.status = 200
        self.calls: list[tuple[str, float]] = []  # (service, timeout), in order
        self.http.close()
        self.http = httpx.Client(transport=httpx.MockTransport(self._reply))
        self.services = replace(
            self.services,
            embedder=CloudflareEmbedder("account", "token", "m", self.http, sleep=clock.sleep),
            jina=JinaReranker("key", "m", self.http),
            llm=GroqLLM("key", "m", self.http),
        )
        for method in QDRANT_CALLS:
            setattr(self.client, method, self._slow_qdrant(method, getattr(self.client, method)))

    def _wait(self, service: str, timeout: float) -> bool:
        """False if the caller gave up first."""
        self.calls.append((service, timeout))
        delay = self.delays.get(service, FAST)
        self.clock.now += min(delay, timeout)
        return delay < timeout

    def _slow_qdrant(self, method: str, real: Callable[..., object]) -> Callable[..., object]:
        def slow(*args: object, timeout: int, **kwargs: object) -> object:
            if not self._wait(method, timeout):
                raise ResponseHandlingException(httpx.ReadTimeout("too slow"))
            return real(*args, **kwargs)

        return slow

    def _reply(self, request: httpx.Request) -> httpx.Response:
        service = PROVIDERS[request.url.host]
        if not self._wait(service, request.extensions["timeout"]["read"]):
            raise httpx.ReadTimeout("too slow")
        if self.status != 200 and service == "cloudflare":
            return httpx.Response(self.status, json={})
        body = json.loads(request.content)
        if service == "cloudflare":
            return httpx.Response(200, json={"result": {"data": [VECTOR for _ in body["text"]]}})
        if service == "jina":
            scores = [{"index": i, "relevance_score": 0.5} for i in range(len(body["documents"]))]
            return httpx.Response(200, json={"results": scores})
        answer = {
            "covered": True,
            "summary": self.summary,
            "evidence_lines": [3, 4],
            "main_line": 3,
        }
        choice = {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": json.dumps(answer)},
        }
        reply = {"id": "1", "object": "chat.completion", "created": 1, "model": "m"}
        return httpx.Response(200, json={**reply, "choices": [choice]})

    def count(self, service: str) -> int:
        return sum(name == service for name, _ in self.calls)


Ask = Callable[..., tuple[httpx.Response, SlowWorld, float, int]]


@pytest.fixture
def ask(clock: Clock) -> Iterator[Ask]:
    """Ask one new question. Returns the reply, the world, the seconds taken and what counted."""
    worlds: list[SlowWorld] = []

    def run(
        delays: dict[str, float], summary: str = "It halves.", status: int = 200
    ) -> tuple[httpx.Response, SlowWorld, float, int]:
        world = SlowWorld(clock, delays, summary)
        world.status = status
        worlds.append(world)
        app = create_app(lambda: nullcontext(world.services))
        with TestClient(app, raise_server_exceptions=False) as api:
            started = clock.now
            body = {"video_id": VIDEO, "question": "What is binary search?"}
            reply = api.post("/api/ask", json=body, headers=SESSION)
        limits = app.state.limits
        used = {len(times) for times in limits._questions._used.values()} or {0}
        assert used == {limits._budget._used}, "the session, address and site counts differ"
        return reply, world, clock.now - started, limits._budget._used

    yield run
    for world in worlds:
        world.close()


# Just under each call's own timeout, so the call succeeds and costs the most time it can.
SLOW = {"qdrant": 9.9, "cloudflare": 29.9, "jina": 9.9, "groq": 29.9}
WRONG_SCRIPT = "यह आधा करता है"


@pytest.mark.parametrize("summary", ["It halves.", WRONG_SCRIPT])
@pytest.mark.parametrize("qdrant", [FAST, 5.0, SLOW["qdrant"], HANG])
def test_no_mix_of_slow_services_goes_over_the_budget(
    ask: Ask, qdrant: float, summary: str
) -> None:
    providers = ("cloudflare", "jina", "groq")
    for picked in product(*((FAST, SLOW[name], HANG) for name in providers)):
        delays = dict(zip(providers, picked, strict=True)) | dict.fromkeys(QDRANT_CALLS, qdrant)
        reply, world, seconds, counted = ask(delays, summary)
        assert seconds <= QUESTION_BUDGET_S, delays
        assert reply.status_code in (200, 503), delays
        if reply.status_code == 503:
            assert reply.json()["error"]["code"] == "BUSY"
        # Counted exactly when the LLM was called.
        assert counted == (1 if world.count("groq") else 0), delays


def test_without_slow_services_every_call_keeps_its_own_timeout(ask: Ask) -> None:
    reply, world, _, counted = ask({})
    assert (reply.status_code, counted) == (200, 1)
    assert world.calls == [
        ("scroll", 10),
        ("retrieve", 10),
        ("cloudflare", 30),
        ("query_points", 10),
        ("query_points", 10),
        ("jina", 10),
        ("groq", 30),
        ("jina", 10),
        ("upsert", 3),
        ("upsert", 3),
    ]


def test_too_little_time_for_the_llm_is_busy_and_counts_on_no_limit(ask: Ask) -> None:
    # 0.5 + 0.5 + 25 + 0.5 + 0.5, then Jina uses 9 of the last 11 seconds.
    reply, world, seconds, counted = ask({"cloudflare": 25.0, "jina": 9.0})
    assert (reply.status_code, reply.json()["error"]["code"]) == (503, "BUSY")
    assert world.count("groq") == 0
    assert counted == 0
    assert seconds == 36


def test_a_late_llm_call_gets_only_the_time_left(ask: Ask) -> None:
    reply, world, seconds, counted = ask({"cloudflare": 25.0, "groq": HANG})
    assert (reply.status_code, counted) == (503, 1)
    assert dict(world.calls)["groq"] == pytest.approx(10.5)
    assert seconds == QUESTION_BUDGET_S


def test_an_answer_that_leaves_no_time_is_returned_without_the_last_steps(ask: Ask) -> None:
    # Groq replies with 0.5 seconds left: no choice of start, no cache or history save.
    reply, world, seconds, counted = ask({"cloudflare": 19.0, "groq": 16.0})
    assert (reply.status_code, reply.json()["summary"], counted) == (200, "It halves.", 1)
    assert world.calls[-1][0] == "groq"
    assert seconds == 37.5


def test_hanging_saves_cost_three_seconds_each_and_lose_nothing(ask: Ask) -> None:
    reply, world, seconds, _ = ask({"upsert": HANG})
    assert (reply.status_code, reply.json()["summary"]) == (200, "It halves.")
    assert world.calls[-2:] == [("upsert", 3), ("upsert", 3)]
    assert seconds == 4 + 6  # eight quick calls, then the two saves


def test_the_wrong_script_is_tried_again_only_if_there_is_time(ask: Ask) -> None:
    reply, world, _, _ = ask({}, WRONG_SCRIPT)
    assert (reply.status_code, world.count("groq")) == (200, 2)
    # 0.5 + 0.5 + 9 + 0.5 + 0.5 + 0.5 + 25 leaves 1.5 seconds.
    reply, world, _, _ = ask({"cloudflare": 9.0, "groq": 25.0}, WRONG_SCRIPT)
    assert (reply.status_code, reply.json()["summary"]) == (200, WRONG_SCRIPT)
    assert world.count("groq") == 1


def test_a_question_retries_the_embedding_once_after_a_second(ask: Ask) -> None:
    reply, world, seconds, counted = ask({}, status=500)
    assert (reply.status_code, counted) == (503, 0)
    assert world.count("cloudflare") == 2
    assert seconds == 0.5 * 4 + 1


def test_the_embedding_is_not_retried_without_enough_time(ask: Ask) -> None:
    # 1 + 29.9 leaves 7.1 seconds, enough to wait 1 and try again; the second try gets the rest.
    _, world, seconds, _ = ask({"cloudflare": 29.9}, status=500)
    assert world.count("cloudflare") == 2
    assert seconds <= QUESTION_BUDGET_S
    _, world, _, _ = ask({"cloudflare": 29.9, "scroll": 3.0, "retrieve": 2.0}, status=500)
    assert world.count("cloudflare") == 1


def test_indexing_keeps_its_three_retries(clock: Clock) -> None:
    world = SlowWorld(clock, {})
    world.status = 500
    with pytest.raises(ProviderError):
        world.services.embedder.embed(["a chunk"])
    assert world.count("cloudflare") == 4
    assert clock.now == 1000 + 4 * FAST + 2 + 4 + 8
    world.close()


@pytest.mark.parametrize(("budget", "tries"), [(23.5, 2), (22.5, 1)])
def test_jina_is_tried_again_only_if_the_llm_still_gets_its_time(
    clock: Clock, budget: float, tries: int
) -> None:
    world = SlowWorld(clock, {"jina": HANG})
    with time_budget(budget):
        found = rerank_hits("why?", [Hit(VIDEO, 0, 0.0, 4.0, "a", 0.5)], jina=world.services.jina)
        assert has_time(3)
    assert (found.reranked_by, world.count("jina")) == ("none", tries)
    world.close()


def test_a_timeout_is_the_smaller_of_its_own_and_the_time_left(clock: Clock) -> None:
    assert call_timeout(30) == 30
    with time_budget(20):
        assert (call_timeout(10), call_timeout(30)) == (10, 20)
        clock.now += 19.5
        with pytest.raises(OutOfTime):
            call_timeout(10)
    assert call_timeout(30) == 30  # the budget ends with its question
