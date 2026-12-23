"""The whole question-to-answer flow, and the clients it needs."""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Literal

import httpx
from qdrant_client.common.client_exceptions import QdrantException
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ytrag.answer import PROMPT_VERSION, Answer, JsonLLM, answer_question, hits_in_prompt
from ytrag.cache import AnswerCache, CacheKey, Lookup
from ytrag.clients import (
    TIMEOUT_S,
    CloudflareEmbedder,
    GroqLLM,
    JinaReranker,
    ProviderError,
    Reranker,
    log_text,
)
from ytrag.config import Settings
from ytrag.deadline import MIN_CALL_S, OutOfTime, has_time
from ytrag.history import HistoryStore
from ytrag.ingest import Embedder
from ytrag.retrieval import RerankedBy, embed_question, rerank_hits, search_with_vector
from ytrag.store import ChunkStore, Hit, StoredVideo, open_client
from ytrag.supadata import Supadata
from ytrag.text import Language, detect_language
from ytrag.timestamps import pick_start_line, resolve_moments, start_windows
from ytrag.transcript import CaptionFallback, TranscriptLister

logger = logging.getLogger(__name__)

# QdrantException covers a 429 with a Retry-After header, which is not an UnexpectedResponse.
QDRANT_ERRORS = (UnexpectedResponse, ResponseHandlingException, QdrantException)
# A failed save must not lose an answer that is ready.
SAVE_ERRORS = (*QDRANT_ERRORS, OutOfTime)
TranscriptSource = Literal["youtube", "uploaded", "supadata"]
STAGES = ("embed", "search", "rerank", "llm", "total")


class NotIndexed(Exception):
    """The video has no stored transcript yet."""


class StillIndexing(Exception):
    """The video's transcript is only partly stored."""


class UploadRefused(Exception):
    """This video does not take a pasted transcript. The message is safe to show the user."""


@dataclass(frozen=True)
class Services:
    """Every client, made once and shared by all requests."""

    store: ChunkStore
    cache: AnswerCache
    history: HistoryStore
    embedder: Embedder
    jina: Reranker
    llm: JsonLLM
    http: httpx.Client
    transcripts: TranscriptLister | None = None  # None: YouTube
    fallback: CaptionFallback | None = None  # used only when YouTube blocks this server


def _open_supadata(settings: Settings, http: httpx.Client) -> Supadata | None:
    if settings.supadata_api_key is None:
        return None
    return Supadata(settings.supadata_api_key.get_secret_value(), http)


@contextmanager
def open_services(settings: Settings) -> Iterator[Services]:
    account = settings.require("cloudflare_account_id")
    token = settings.require("cloudflare_api_token")
    jina_key = settings.require("jina_api_key")
    groq_key = settings.require("groq_api_key")
    client = open_client(settings)
    try:
        store = ChunkStore(client)
        cache = AnswerCache(client, store)
        history = HistoryStore(client)
        for collection in (store, cache, history):
            collection.ensure_collection()
        with httpx.Client(timeout=TIMEOUT_S) as http:
            yield Services(
                store=store,
                cache=cache,
                history=history,
                embedder=CloudflareEmbedder(account, token, settings.embed_model, http),
                jina=JinaReranker(jina_key, settings.rerank_model, http),
                llm=GroqLLM(groq_key, settings.llm_model, http),
                http=http,
                fallback=_open_supadata(settings, http),
            )
    finally:
        client.close()


@dataclass(frozen=True)
class Retrieval:
    """What the search for a new answer found. It holds times, so it must never reach the LLM."""

    candidates: int  # chunks that the search returned
    kept: tuple[Hit, ...]  # the chunks sent to the LLM, best first
    reranked_by: RerankedBy


@dataclass(frozen=True)
class Asked:
    answer: Answer
    cache: Lookup
    retrieval: Retrieval | None  # None when the answer came from the cache
    timings_ms: dict[str, int]  # one entry per stage; 0 for a stage that did not run
    transcript_source: TranscriptSource


@contextmanager
def _timed(timings_ms: dict[str, int], stage: str) -> Iterator[None]:
    started = time.perf_counter()
    yield
    timings_ms[stage] = round((time.perf_counter() - started) * 1000)


def transcript_source(video: StoredVideo) -> TranscriptSource:
    match video.caption_type:
        case "uploaded" | "supadata" as source:
            return source
        case _:
            return "youtube"


def _cache_key(video_id: str, video: StoredVideo, language: Language) -> CacheKey:
    return CacheKey(
        video_id=video_id,
        language=language,
        index_version=video.index_version or 0,  # 0: stored without a version
        prompt_version=PROMPT_VERSION,
        caption_language=video.language or "unknown",
    )


def _with_best_start(question: str, answer: Answer, jina: Reranker) -> Answer:
    """Start the moment at the cited lines that Jina finds closest to the question.

    The answer is unchanged if there is no choice to make or Jina fails. Jina is tried only once,
    because the answer is ready and the student is waiting.
    """
    main_line = next((line for line in answer.evidence if line.idx == answer.main_line), None)
    if main_line is None or len(answer.evidence) < 2:
        return answer
    windows = start_windows(answer.evidence)
    try:
        scores = jina.rerank(question, [" ".join(line.text for line in w) for w in windows])
    except (ProviderError, OutOfTime) as exc:
        logger.warning("The moment starts by the main line: %s", log_text(exc))
        return answer
    start_line = pick_start_line(windows, scores, main_line)
    lines = {line.idx: line for line in answer.evidence}
    moment, also_at = resolve_moments(list(lines), main_line.idx, lines, start_line)
    return replace(answer, moment=moment, also_at=also_at, start_line=start_line)


def _nothing_to_give_back() -> None:
    pass


def _allow() -> Callable[[], None]:
    return _nothing_to_give_back


def ask(
    services: Services,
    video_id: str,
    question: str,
    language: Language | None = None,
    before_new_answer: Callable[[], Callable[[], None]] = _allow,
    video: StoredVideo | None = None,
) -> Asked:
    """Answer from the cache, or by searching and one LLM call.

    `before_new_answer` runs only when the cache has no answer; it may raise to stop there.
    It returns a function that undoes it, called if the question fails before the LLM call.
    `video` saves a lookup when the caller has already read it from the store.
    """
    timings_ms = dict.fromkeys(STAGES, 0)
    with _timed(timings_ms, "total"):
        if video is None:
            video = services.store.stored_video(video_id)
        if video is None:
            raise NotIndexed(video_id)
        key = _cache_key(video_id, video, language or detect_language(question))
        answer, cached, retrieval = _ask(services, key, question, timings_ms, before_new_answer)
    return Asked(answer, cached, retrieval, timings_ms, transcript_source(video))


def _ask(
    services: Services,
    key: CacheKey,
    question: str,
    timings_ms: dict[str, int],
    before_new_answer: Callable[[], Callable[[], None]],
) -> tuple[Answer, Lookup, Retrieval | None]:
    exact = services.cache.find_exact(key, question)
    if exact is not None and exact.answer is not None:
        return exact.answer, exact, None
    with _timed(timings_ms, "embed"):
        vector = embed_question(question, services.embedder)
    cached = services.cache.find_similar(key, question, vector)
    if cached.answer is not None:
        return cached.answer, cached, None

    give_back = before_new_answer()
    llm_may_run = False
    try:
        with _timed(timings_ms, "search"):
            hits = search_with_vector(
                key.video_id, question, vector, "hybrid", store=services.store
            )
        with _timed(timings_ms, "rerank"):
            found = rerank_hits(question, hits, jina=services.jina)
        if not has_time(MIN_CALL_S):
            raise OutOfTime("Too little time is left for the LLM.")
        llm_may_run = True
    finally:
        if not llm_may_run:
            give_back()
    with _timed(timings_ms, "llm"):
        answer = answer_question(question, key.language, found.hits, llm=services.llm)
    if found.reranked_by == "jina":  # otherwise Jina has just failed
        answer = _with_best_start(question, answer, services.jina)
    try:
        services.cache.save(key, question, vector, answer, found.reranked_by)
    except SAVE_ERRORS as exc:
        logger.warning("The answer could not be cached: %s", type(exc).__name__)
    kept = hits_in_prompt(question, key.language, found.hits)
    return answer, cached, Retrieval(len(hits), kept, found.reranked_by)
