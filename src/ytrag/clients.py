"""Wrappers around the Cloudflare Workers AI, Jina and Groq APIs."""

import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import groq
import httpx
from groq.types.chat import ChatCompletion

from ytrag.deadline import MIN_CALL_S, call_timeout, has_budget, has_time

logger = logging.getLogger(__name__)

CLOUDFLARE_RUN_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
EMBED_DIM = 1024
EMBED_BATCH = 32
TIMEOUT_S = 30.0
# Shorter, because an answer without reranking is better than a long wait. Jina is tried twice.
RERANK_TIMEOUT_S = 10.0
RETRY_WAITS_S = (2.0, 4.0, 8.0)
QUESTION_RETRY_WAITS_S = (1.0,)  # while a student is waiting
# Room for low-effort reasoning plus four sentences in Bengali script.
MAX_COMPLETION_TOKENS = 1024


# Groq says "tokens per day (TPD)"; Cloudflare says "daily free allocation".
DAILY = re.compile(r"\bper day\b|\bdaily\b", re.IGNORECASE)


class ProviderError(Exception):
    """A provider call failed or replied in an unexpected shape. Never contains a key.

    `detail` is the provider's own words. They can name an account or quote the question, so
    they are part of str() but not of `log_text`.
    """

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        *,
        detail: str = "",
        no_reply: bool = False,
    ) -> None:
        super().__init__(f"{message}: {detail}" if detail else message)
        self.status_code = status_code
        self.no_reply = no_reply  # the connection failed or timed out
        self._message = message

    @property
    def log_text(self) -> str:
        return f"{self._message} (daily limit)" if self.daily_limit else self._message

    @property
    def retryable(self) -> bool:
        if self.no_reply:
            return True
        if self.status_code is None or self.daily_limit:
            return False
        return self.status_code == 429 or self.status_code >= 500

    @property
    def daily_limit(self) -> bool:
        """The day's free quota is used up, so waiting a minute will not help."""
        return self.status_code == 429 and DAILY.search(str(self)) is not None


def log_text(exc: Exception) -> str:
    """What the server log may say about a failure."""
    return exc.log_text if isinstance(exc, ProviderError) else str(exc)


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


def _post_json(
    http: httpx.Client,
    provider: str,
    url: str,
    token: str,
    body: dict,
    timeout_s: float = TIMEOUT_S,
) -> dict:
    timeout = call_timeout(timeout_s)
    # Errors name the provider, not the URL: the Cloudflare URL contains the account ID.
    try:
        response = http.post(
            url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=timeout
        )
    except httpx.HTTPError as exc:
        raise ProviderError(f"{provider}: {type(exc).__name__}", no_reply=True) from None
    if response.is_error:
        raise ProviderError(
            f"{provider}: HTTP {response.status_code}",
            status_code=response.status_code,
            detail=_error_detail(response),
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
        for wait in QUESTION_RETRY_WAITS_S if has_budget() else RETRY_WAITS_S:
            try:
                return self._embed_batch(texts)
            except ProviderError as exc:
                if not exc.retryable or not has_time(wait + MIN_CALL_S):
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


class Reranker(Protocol):
    def rerank(self, question: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in the order the texts were given."""
        ...


def _scores_in_order(
    provider: str, results: object, count: int, index_key: str, score_key: str
) -> list[float]:
    """Put scores from a reply sorted best first back into input order, by each item's index."""
    if not isinstance(results, list):
        raise ProviderError(f"{provider}: reply has no results list")
    scores: dict[int, float] = {}
    for item in results:
        index = item.get(index_key) if isinstance(item, dict) else None
        score = item.get(score_key) if isinstance(item, dict) else None
        # bool is a subclass of int in Python, so True would pass as index 1 or score 1.0.
        valid_index = (
            isinstance(index, int)
            and not isinstance(index, bool)
            and 0 <= index < count
            and index not in scores
        )
        valid_score = isinstance(score, int | float) and not isinstance(score, bool)
        if not valid_index or not valid_score or not math.isfinite(score):
            raise ProviderError(f"{provider}: result without a valid {index_key} and {score_key}")
        scores[index] = float(score)
    if len(scores) != count:
        raise ProviderError(f"{provider}: expected {count} scores, got {len(scores)}")
    return [scores[i] for i in range(count)]


@dataclass(frozen=True)
class JinaReply:
    scores: list[float]
    # usage.total_tokens from the reply, or None if it was missing: Jina's limit is in tokens.
    total_tokens: int | None


def _total_tokens(reply: dict) -> int | None:
    usage = reply.get("usage")
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
    valid = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0
    return tokens if valid else None


class JinaReranker:
    def __init__(self, api_key: str, model: str, http: httpx.Client) -> None:
        self._key = api_key
        self._model = model
        self._http = http

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        return self.rerank_with_usage(question, texts).scores

    def rerank_with_usage(self, question: str, texts: list[str]) -> JinaReply:
        if not texts:
            return JinaReply([], 0)
        body = {
            "model": self._model,
            "query": question,
            "documents": texts,
            "top_n": len(texts),
            "return_documents": False,
        }
        reply = _post_json(
            self._http, "Jina", JINA_RERANK_URL, self._key, body, timeout_s=RERANK_TIMEOUT_S
        )
        results = reply.get("results")
        scores = _scores_in_order("Jina", results, len(texts), "index", "relevance_score")
        return JinaReply(scores, _total_tokens(reply))


class CloudflareReranker:
    def __init__(self, account_id: str, api_token: str, model: str, http: httpx.Client) -> None:
        self._url = CLOUDFLARE_RUN_URL.format(account_id=account_id, model=model)
        self._token = api_token
        self._http = http

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        body = {"query": question, "contexts": [{"text": text} for text in texts]}
        reply = _post_json(self._http, "Cloudflare", self._url, self._token, body)
        result = reply.get("result")
        response = result.get("response") if isinstance(result, dict) else None
        return _scores_in_order("Cloudflare", response, len(texts), "id", "score")


def _groq_error(exc: groq.APIError) -> ProviderError:
    if not isinstance(exc, groq.APIStatusError):
        return ProviderError(f"Groq: {type(exc).__name__}")
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    detail = str(error.get("message", ""))[:200] if isinstance(error, dict) else ""
    return ProviderError(
        f"Groq: HTTP {exc.status_code}", status_code=exc.status_code, detail=detail
    )


@dataclass(frozen=True)
class GroqReply:
    text: str
    total_tokens: int | None  # None if the reply had no usage


class GroqLLM:
    def __init__(self, api_key: str, model: str, http: httpx.Client) -> None:
        # No automatic retries: the free plan allows 100 requests a day for everyone together.
        self._client = groq.Groq(
            api_key=api_key, timeout=TIMEOUT_S, max_retries=0, http_client=http
        )
        self._model = model

    def complete_json(self, system: str, user: str, schema: dict[str, object]) -> str:
        return self.complete_json_with_usage(system, user, schema).text

    def complete_json_with_usage(
        self, system: str, user: str, schema: dict[str, object]
    ) -> GroqReply:
        """One request. The text is JSON that Groq's strict mode made to follow the schema."""
        try:
            reply = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                reasoning_effort="low",
                temperature=0,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "strict": True, "schema": schema},
                },
                timeout=call_timeout(TIMEOUT_S),
            )
        except groq.APIError as exc:
            raise _groq_error(exc) from None
        except ValueError:
            raise ProviderError("Groq: reply was not JSON") from None
        # The SDK returns plain text, not an error, when a reply is not marked as JSON.
        if not isinstance(reply, ChatCompletion) or not reply.choices:
            raise ProviderError("Groq: reply has no choices")
        if reply.usage is not None:
            logger.info(
                "Groq tokens: %d prompt, %d completion",
                reply.usage.prompt_tokens,
                reply.usage.completion_tokens,
            )
        choice = reply.choices[0]
        if choice.finish_reason == "length":
            raise ProviderError("Groq: reply was cut off before it finished")
        if not choice.message.content:
            raise ProviderError("Groq: reply was empty")
        tokens = reply.usage.total_tokens if reply.usage is not None else None
        return GroqReply(choice.message.content, tokens)
