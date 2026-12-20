"""Wrappers around the Cloudflare Workers AI and Jina HTTP APIs."""

import time
from collections.abc import Callable

import httpx

CLOUDFLARE_RUN_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
EMBED_DIM = 1024
EMBED_BATCH = 32
TIMEOUT_S = 30.0
RETRY_WAITS_S = (2.0, 4.0, 8.0)


class ProviderError(Exception):
    """A provider call failed or replied in an unexpected shape. Never contains a key."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.status_code is not None and (self.status_code == 429 or self.status_code >= 500)


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    if isinstance(body.get("errors"), list):
        messages = [str(e.get("message", "")) for e in body["errors"] if isinstance(e, dict)]
        return "; ".join(m for m in messages if m)[:200]
    return str(body.get("detail", ""))[:200]


def _post_json(http: httpx.Client, provider: str, url: str, token: str, body: dict) -> dict:
    # Errors name the provider, not the URL: the Cloudflare URL contains the account ID.
    try:
        response = http.post(
            url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=TIMEOUT_S
        )
    except httpx.HTTPError as exc:
        raise ProviderError(f"{provider}: {type(exc).__name__}") from None
    if response.is_error:
        detail = _error_detail(response)
        suffix = f": {detail}" if detail else ""
        raise ProviderError(
            f"{provider}: HTTP {response.status_code}{suffix}", status_code=response.status_code
        )
    try:
        reply = response.json()
    except ValueError:
        raise ProviderError(f"{provider}: reply was not JSON") from None
    if not isinstance(reply, dict):
        raise ProviderError(f"{provider}: reply was not a JSON object")
    return reply


class CloudflareEmbedder:
    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str,
        http: httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._url = CLOUDFLARE_RUN_URL.format(account_id=account_id, model=model)
        self._token = api_token
        self._http = http
        self._sleep = sleep

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            vectors.extend(self._embed_batch_with_retry(texts[i : i + EMBED_BATCH]))
        return vectors

    def _embed_batch_with_retry(self, texts: list[str]) -> list[list[float]]:
        for wait in RETRY_WAITS_S:
            try:
                return self._embed_batch(texts)
            except ProviderError as exc:
                if not exc.retryable:
                    raise
            self._sleep(wait)
        return self._embed_batch(texts)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        reply = _post_json(self._http, "Cloudflare", self._url, self._token, {"text": texts})
        result = reply.get("result")
        vectors = result.get("data") if isinstance(result, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ProviderError(f"Cloudflare: expected {len(texts)} vectors in result.data")
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != EMBED_DIM:
                raise ProviderError(f"Cloudflare: expected vectors of {EMBED_DIM} numbers")
        try:
            return [[float(x) for x in vector] for vector in vectors]
        except (TypeError, ValueError):
            raise ProviderError("Cloudflare: vector contains a non-number") from None


class JinaReranker:
    def __init__(self, api_key: str, model: str, http: httpx.Client) -> None:
        self._key = api_key
        self._model = model
        self._http = http

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return (document index, relevance score) pairs, best first."""
        if not documents:
            return []
        body = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,
        }
        reply = _post_json(self._http, "Jina", JINA_RERANK_URL, self._key, body)
        results = reply.get("results")
        if not isinstance(results, list):
            raise ProviderError("Jina: reply has no results list")
        ranked = []
        for item in results:
            index = item.get("index") if isinstance(item, dict) else None
            score = item.get("relevance_score") if isinstance(item, dict) else None
            valid_index = isinstance(index, int) and 0 <= index < len(documents)
            if not valid_index or not isinstance(score, int | float):
                raise ProviderError("Jina: result without a valid index and relevance_score")
            ranked.append((index, float(score)))
        return ranked
