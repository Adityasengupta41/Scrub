import json
from collections.abc import Callable

import httpx
import pytest

from ytrag.clients import EMBED_DIM, CloudflareEmbedder, JinaReranker, ProviderError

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

    with pytest.raises(ProviderError) as caught:
        embedder(handler).embed(["a"])
    assert "ConnectError" in str(caught.value)
    assert ACCOUNT not in str(caught.value)


def test_non_json_reply_becomes_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    with pytest.raises(ProviderError, match="not JSON"):
        embedder(handler).embed(["a"])


def test_rerank_sends_expected_body_and_returns_pairs() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.jina.ai/v1/rerank"
        assert request.headers["Authorization"] == f"Bearer {JINA_KEY}"
        assert json.loads(request.content) == {
            "model": "jina-reranker-v3.5",
            "query": "q",
            "documents": ["x", "y"],
            "top_n": 2,
            "return_documents": False,
        }
        results = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]
        return httpx.Response(200, json={"results": results})

    assert reranker(handler).rerank("q", ["x", "y"], top_n=2) == [(1, 0.9), (0, 0.1)]


def test_rerank_empty_documents_makes_no_call() -> None:
    assert reranker(never_called).rerank("q", [], top_n=3) == []


def test_rerank_rejects_out_of_range_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 5, "relevance_score": 0.9}]})

    with pytest.raises(ProviderError, match="valid index"):
        reranker(handler).rerank("q", ["x"], top_n=1)


def test_rerank_error_detail_is_reported_without_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": "model not found"})

    with pytest.raises(ProviderError) as caught:
        reranker(handler).rerank("q", ["x"], top_n=1)
    assert "422" in str(caught.value)
    assert "model not found" in str(caught.value)
    assert JINA_KEY not in str(caught.value)
