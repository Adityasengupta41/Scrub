import json
from collections.abc import Callable

import httpx
import pytest

from ytrag.clients import (
    EMBED_DIM,
    RERANK_TIMEOUT_S,
    CloudflareEmbedder,
    CloudflareReranker,
    GroqLLM,
    JinaReranker,
    ProviderError,
)

ACCOUNT = "acct-123"
TOKEN = "cf-token-xyz"
JINA_KEY = "jina-key-xyz"


def make_http(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def embedder(handler: Callable[[httpx.Request], httpx.Response]) -> CloudflareEmbedder:
    return CloudflareEmbedder(ACCOUNT, TOKEN, "@cf/baai/bge-m3", make_http(handler))


def reranker(handler: Callable[[httpx.Request], httpx.Response]) -> JinaReranker:
    return JinaReranker(JINA_KEY, "jina-reranker-v3.5", make_http(handler))


def never_called(request: httpx.Request) -> httpx.Response:
    raise AssertionError("no request expected")


def test_embed_sends_texts_and_returns_vectors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/client/v4/accounts/{ACCOUNT}/ai/run/@cf/baai/bge-m3"
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert json.loads(request.content) == {"text": ["a", "b"]}
        data = [[0.1] * EMBED_DIM, [0.2] * EMBED_DIM]
        return httpx.Response(200, json={"result": {"data": data, "shape": [2, 1024]}})

    vectors = embedder(handler).embed(["a", "b"])
    assert len(vectors) == 2
    assert all(len(v) == EMBED_DIM for v in vectors)
    assert vectors[1][0] == 0.2


def test_embed_empty_input_makes_no_call() -> None:
    assert embedder(never_called).embed([]) == []


def test_embed_rejects_wrong_dimension() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"data": [[0.1] * 768]}})

    with pytest.raises(ProviderError, match="1024"):
        embedder(handler).embed(["a"])


def test_embed_rejects_wrong_vector_count() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"data": [[0.1] * EMBED_DIM]}})

    with pytest.raises(ProviderError, match="2 vectors"):
        embedder(handler).embed(["a", "b"])


def test_embed_rejects_non_numbers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"data": [[None] * EMBED_DIM]}})

    with pytest.raises(ProviderError, match="non-number"):
        embedder(handler).embed(["a"])


def test_http_error_shows_status_and_message_but_no_secrets() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]},
        )

    with pytest.raises(ProviderError) as caught:
        embedder(handler).embed(["a"])
    message = str(caught.value)
    assert "401" in message
    assert "Authentication error" in message
    assert ACCOUNT not in message
    assert TOKEN not in message


def test_network_failure_becomes_provider_error_without_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed", request=request)

    waits: list[float] = []
    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    with pytest.raises(ProviderError) as caught:
        client.embed(["a"])
    assert "ConnectError" in str(caught.value)
    assert ACCOUNT not in str(caught.value)
    assert len(waits) == 3


def test_embed_tries_again_after_a_dropped_connection() -> None:
    failures = iter([True])
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if next(failures, False):
            raise httpx.ReadError("dropped", request=request)
        return vectors_for(request)

    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    assert len(client.embed(["a"])) == 1
    assert len(waits) == 1


def test_non_json_reply_becomes_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    with pytest.raises(ProviderError, match="not JSON"):
        embedder(handler).embed(["a"])


def vectors_for(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["text"]
    return httpx.Response(200, json={"result": {"data": [[0.5] * EMBED_DIM for _ in texts]}})


def test_embed_sends_batches_of_32_in_order() -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sizes.append(len(json.loads(request.content)["text"]))
        return vectors_for(request)

    vectors = embedder(handler).embed([f"t{i}" for i in range(70)])
    assert sizes == [32, 32, 6]
    assert len(vectors) == 70


@pytest.mark.parametrize("status", [429, 500, 503])
def test_embed_retries_rate_limits_and_server_errors_with_growing_waits(status: int) -> None:
    replies = iter([status, status, status])
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        failure = next(replies, None)
        return httpx.Response(failure) if failure else vectors_for(request)

    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    assert len(client.embed(["a"])) == 1
    assert len(waits) == 3
    assert waits == sorted(waits) and waits[0] < waits[-1]


def test_embed_gives_up_after_three_retries() -> None:
    calls: list[int] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429)

    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    with pytest.raises(ProviderError, match="429"):
        client.embed(["a"])
    assert len(calls) == 4
    assert len(waits) == 3


def test_embed_does_not_retry_client_errors() -> None:
    calls: list[int] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400)

    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    with pytest.raises(ProviderError, match="400"):
        client.embed(["a"])
    assert calls == [1]
    assert waits == []


def test_jina_sends_expected_body_and_maps_shuffled_scores_back_by_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.jina.ai/v1/rerank"
        assert request.headers["Authorization"] == f"Bearer {JINA_KEY}"
        assert json.loads(request.content) == {
            "model": "jina-reranker-v3.5",
            "query": "q",
            "documents": ["x", "y", "z"],
            "top_n": 3,
            "return_documents": False,
        }
        results = [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.5},
            {"index": 1, "relevance_score": 0.1},
        ]
        return httpx.Response(200, json={"results": results})

    assert reranker(handler).rerank("q", ["x", "y", "z"]) == [0.5, 0.1, 0.9]


def test_jina_empty_texts_makes_no_call() -> None:
    assert reranker(never_called).rerank("q", []) == []


def test_jina_reports_tokens_used_from_the_reply() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        results = [{"index": 1, "relevance_score": 0.7}, {"index": 0, "relevance_score": 0.2}]
        return httpx.Response(200, json={"usage": {"total_tokens": 812}, "results": results})

    reply = reranker(handler).rerank_with_usage("q", ["x", "y"])
    assert reply.scores == [0.2, 0.7]
    assert reply.total_tokens == 812


@pytest.mark.parametrize("usage", [None, {}, {"total_tokens": "812"}, {"total_tokens": True}])
def test_jina_missing_or_bad_token_count_is_none(usage: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"usage": usage, "results": [{"index": 0, "relevance_score": 0.5}]}
        )

    reply = reranker(handler).rerank_with_usage("q", ["x"])
    assert reply.scores == [0.5]
    assert reply.total_tokens is None


@pytest.mark.parametrize(
    "results",
    [
        [{"index": 5, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
        [{"index": 0, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
        [{"index": 0, "relevance_score": "high"}, {"index": 1, "relevance_score": 0.1}],
        [{"index": 0, "relevance_score": True}, {"index": 1, "relevance_score": 0.1}],
        [{"index": 0, "relevance_score": 0.9}, {"index": True, "relevance_score": 0.1}],
    ],
    ids=["out-of-range", "duplicate", "string-score", "bool-score", "bool-index"],
)
def test_jina_rejects_bad_results(results: list[dict]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": results})

    with pytest.raises(ProviderError, match="valid index"):
        reranker(handler).rerank("q", ["x", "y"])


def test_jina_rejects_a_missing_score() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.9}]})

    with pytest.raises(ProviderError, match="expected 2 scores, got 1"):
        reranker(handler).rerank("q", ["x", "y"])


def test_jina_error_detail_is_reported_without_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "model not found"})

    with pytest.raises(ProviderError) as caught:
        reranker(handler).rerank("q", ["x"])
    assert caught.value.status_code == 422
    assert "model not found" in str(caught.value)
    assert JINA_KEY not in str(caught.value)


def cloudflare_reranker(handler: Callable[[httpx.Request], httpx.Response]) -> CloudflareReranker:
    return CloudflareReranker(ACCOUNT, TOKEN, "@cf/baai/bge-reranker-base", make_http(handler))


def test_cloudflare_sends_contexts_and_maps_shuffled_scores_back_by_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == (
            f"/client/v4/accounts/{ACCOUNT}/ai/run/@cf/baai/bge-reranker-base"
        )
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert json.loads(request.content) == {
            "query": "q",
            "contexts": [{"text": "x"}, {"text": "y"}, {"text": "z"}],
        }
        # The shape seen in a real reply: sorted best first, with an id per context.
        response = [{"id": 1, "score": 0.98}, {"id": 0, "score": 3.7e-05}, {"id": 2, "score": 0.2}]
        return httpx.Response(200, json={"result": {"response": response}, "success": True})

    assert cloudflare_reranker(handler).rerank("q", ["x", "y", "z"]) == [3.7e-05, 0.98, 0.2]


def test_cloudflare_empty_texts_makes_no_call() -> None:
    assert cloudflare_reranker(never_called).rerank("q", []) == []


def test_cloudflare_rejects_reply_without_response_list() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"data": []}})

    with pytest.raises(ProviderError, match="Cloudflare: reply has no results list"):
        cloudflare_reranker(handler).rerank("q", ["x"])


GROQ_KEY = "gsk-key-xyz"
SCHEMA: dict[str, object] = {"type": "object"}


def groq_reply(content: str | None, finish_reason: str = "stop") -> httpx.Response:
    message = {"role": "assistant", "content": content}
    choice = {"index": 0, "finish_reason": finish_reason, "message": message}
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m"}
    return httpx.Response(200, json={**body, "choices": [choice]})


def test_groq_sends_a_strict_schema_and_returns_the_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/openai/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-120b"
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert body["reasoning_effort"] == "low"
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["response_format"]["json_schema"]["schema"] == SCHEMA
        return groq_reply('{"a": 1}')

    llm = GroqLLM(GROQ_KEY, "openai/gpt-oss-120b", make_http(handler))
    assert llm.complete_json("rules", "question", SCHEMA) == '{"a": 1}'


@pytest.mark.parametrize(
    ("usage", "tokens"),
    [({"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}, 10), (None, None)],
)
def test_groq_reports_the_tokens_used(usage: dict | None, tokens: int | None) -> None:
    body = {**json.loads(groq_reply("{}").content), "usage": usage}
    llm = GroqLLM(GROQ_KEY, "m", make_http(lambda request: httpx.Response(200, json=body)))
    assert llm.complete_json_with_usage("s", "u", SCHEMA).total_tokens == tokens


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_groq_http_errors_are_not_retried_and_hide_the_key(status: int) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(status, json={"error": {"message": "Some reason"}})

    with pytest.raises(ProviderError, match="Some reason") as caught:
        GroqLLM(GROQ_KEY, "m", make_http(handler)).complete_json("s", "u", SCHEMA)
    assert caught.value.status_code == status
    assert GROQ_KEY not in str(caught.value)
    assert len(calls) == 1


def test_groq_network_failure_becomes_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed", request=request)

    with pytest.raises(ProviderError, match="APIConnectionError"):
        GroqLLM(GROQ_KEY, "m", make_http(handler)).complete_json("s", "u", SCHEMA)


@pytest.mark.parametrize(
    ("response", "problem"),
    [
        (groq_reply(None), "empty"),
        (groq_reply('{"cov', "length"), "cut off"),
        (httpx.Response(200, json={"choices": []}), "no choices"),
        (httpx.Response(200, text="<html>oops</html>"), "no choices"),
        (
            httpx.Response(200, content=b"{oops", headers={"content-type": "application/json"}),
            "not JSON",
        ),
    ],
)
def test_groq_unusable_replies_become_provider_errors(
    response: httpx.Response, problem: str
) -> None:
    llm = GroqLLM(GROQ_KEY, "m", make_http(lambda request: response))
    with pytest.raises(ProviderError, match=problem):
        llm.complete_json("s", "u", SCHEMA)


def test_embed_does_not_wait_for_a_used_up_daily_limit() -> None:
    calls: list[int] = []
    waits: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        message = "you have used up your daily free allocation of 10,000 neurons"
        return httpx.Response(429, json={"errors": [{"message": message}]})

    client = CloudflareEmbedder(ACCOUNT, TOKEN, "m", make_http(handler), sleep=waits.append)
    with pytest.raises(ProviderError) as caught:
        client.embed(["a"])
    assert caught.value.daily_limit
    assert (calls, waits) == ([1], [])


def test_jina_has_a_shorter_timeout() -> None:
    timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.5}]})

    reranker(handler).rerank("q", ["x"])
    assert timeouts == [RERANK_TIMEOUT_S]
