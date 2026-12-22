"""Terminal commands: `ytrag doctor`, `transcript`, `add`, `search` and `ask`."""

import argparse
import io
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import groq
import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ytrag.answer import PROMPT_VERSION, Answer, JsonLLM, answer_question
from ytrag.cache import AnswerCache, CacheKey, Lookup
from ytrag.clients import (
    TIMEOUT_S,
    CloudflareEmbedder,
    GroqLLM,
    JinaReranker,
    ProviderError,
    Reranker,
)
from ytrag.config import ConfigError, Settings, load_settings
from ytrag.ingest import Embedder, ingest
from ytrag.retrieval import (
    SEARCH_MODES,
    EmptyQuestion,
    RerankedBy,
    SearchMode,
    embed_question,
    retrieve,
)
from ytrag.retrieval import search as run_search
from ytrag.store import ChunkStore, StoredVideo, StoreError, open_client
from ytrag.text import detect_language
from ytrag.timestamps import clock
from ytrag.transcript import TranscriptError, fetch_lines, fetch_video_info, parse_video_id

logger = logging.getLogger(__name__)

Status = Literal["OK", "FAIL", "SKIPPED"]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str


def check_cloudflare(settings: Settings, http: httpx.Client) -> str:
    embedder = CloudflareEmbedder(
        settings.require("cloudflare_account_id"),
        settings.require("cloudflare_api_token"),
        settings.embed_model,
        http,
    )
    vectors = embedder.embed(["ping"])
    return f"{len(vectors[0])}-number vector"


def check_jina(settings: Settings, http: httpx.Client) -> str:
    reranker = JinaReranker(settings.require("jina_api_key"), settings.rerank_model, http)
    scores = reranker.rerank("ping", ["pong", "ping pong"])
    return f"{len(scores)} results from {settings.rerank_model}"


def check_groq(settings: Settings, http: httpx.Client) -> str:
    # Listing models costs no completion request from the 100-a-day free quota. models.retrieve()
    # cannot be used: the SDK escapes the "/" in "openai/gpt-oss-120b" and Groq replies 404.
    client = groq.Groq(
        api_key=settings.require("groq_api_key"),
        timeout=TIMEOUT_S,
        max_retries=0,
        http_client=http,
    )
    model_ids = {model.id for model in client.models.list().data}
    if settings.llm_model not in model_ids:
        raise ProviderError(f"Groq: model {settings.llm_model} is not available to this key")
    return f"{settings.llm_model} available"


def check_qdrant_cloud(settings: Settings) -> str:
    client = QdrantClient(
        url=settings.require("qdrant_url"),
        api_key=settings.require("qdrant_api_key"),
        timeout=int(TIMEOUT_S),
    )
    try:
        collections = client.get_collections().collections
    finally:
        client.close()
    return f"{len(collections)} collections"


def run_check(name: str, check: Callable[[], str]) -> CheckResult:
    try:
        return CheckResult(name, "OK", check())
    except (ConfigError, ProviderError) as exc:
        return CheckResult(name, "FAIL", str(exc))
    except groq.APIError as exc:
        return CheckResult(name, "FAIL", f"{type(exc).__name__}: {exc.message}")
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        return CheckResult(name, "FAIL", f"{type(exc).__name__}: {exc}")


def run_doctor(settings: Settings, http: httpx.Client) -> list[CheckResult]:
    results = [
        run_check("Cloudflare", lambda: check_cloudflare(settings, http)),
        run_check("Jina", lambda: check_jina(settings, http)),
        run_check("Groq", lambda: check_groq(settings, http)),
    ]
    if settings.qdrant_mode == "cloud":
        results.append(run_check("Qdrant Cloud", lambda: check_qdrant_cloud(settings)))
    else:
        results.append(CheckResult("Qdrant Cloud", "SKIPPED", "QDRANT_MODE=local"))
    return results


def doctor() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Config error: {exc}")
        return 1
    with httpx.Client(timeout=TIMEOUT_S) as http:
        results = run_doctor(settings, http)
    for result in results:
        print(f"{result.name:<13} {result.status:<8} {result.detail}")
    return 1 if any(result.status == "FAIL" for result in results) else 0


def print_language(language: str | None, caption_type: str | None, guessed: bool) -> None:
    print(f"Language: {language or 'unknown'} ({caption_type or 'unknown'} captions)")
    if guessed:
        print(
            "Warning:  the spoken language could not be told for sure, so it is a guess. "
            "Use --lang to choose another."
        )


def transcript(url: str, language: str | None) -> int:
    try:
        video_id = parse_video_id(url)
        captions = fetch_lines(video_id, language=language)
    except TranscriptError as exc:
        print(f"Error: {exc}")
        return 1
    with httpx.Client() as http:
        info = fetch_video_info(video_id, http)
    print(f"Title:    {info.title}")
    print(f"Channel:  {info.channel or 'unknown'}")
    caption_type = "automatic" if captions.is_generated else "human"
    print_language(captions.language_code, caption_type, captions.language_guessed)
    print(f"Lines:    {len(captions.lines)}")
    for line in captions.lines[:5]:
        print(f"[L{line.idx}] {clock(line.start)}-{clock(line.end)}  {line.text}")
    return 0


def add(url: str, language: str | None) -> int:
    started = time.perf_counter()
    try:
        settings = load_settings()
        embedder_keys = (
            settings.require("cloudflare_account_id"),
            settings.require("cloudflare_api_token"),
        )
        client = open_client(settings)
    except (ConfigError, StoreError) as exc:
        print(f"Error: {exc}")
        return 1
    try:
        with httpx.Client(timeout=TIMEOUT_S) as http:
            embedder = CloudflareEmbedder(*embedder_keys, settings.embed_model, http)
            result = ingest(
                url,
                store=ChunkStore(client),
                embedder=embedder,
                http=http,
                language=language,
                on_progress=lambda stage: print(f"  {stage}"),
            )
    except (TranscriptError, ProviderError) as exc:
        print(f"Error: {exc}")
        return 1
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        print(f"Error: Qdrant {type(exc).__name__}: {exc}")
        return 1
    finally:
        client.close()
    print(f"Title:    {result.title}")
    print_language(result.language, result.caption_type, result.language_guessed)
    state = "already indexed" if result.already_indexed else "indexed"
    print(f"{result.video_id}: {result.chunk_count} chunks, {state}")
    print(f"Took {time.perf_counter() - started:.2f} s")
    return 0


def search(url: str, question: str, mode: SearchMode) -> int:
    try:
        video_id = parse_video_id(url)
        settings = load_settings()
        embedder_keys = (
            settings.require("cloudflare_account_id"),
            settings.require("cloudflare_api_token"),
        )
        client = open_client(settings)
    except (TranscriptError, ConfigError, StoreError) as exc:
        print(f"Error: {exc}")
        return 1
    try:
        store = ChunkStore(client)
        store.ensure_collection()
        if store.stored_video(video_id) is None:
            print(f"Error: {video_id} is not indexed. Run: ytrag add {video_id}")
            return 1
        with httpx.Client(timeout=TIMEOUT_S) as http:
            embedder = CloudflareEmbedder(*embedder_keys, settings.embed_model, http)
            result = run_search(video_id, question, mode, store=store, embedder=embedder)
    except (EmptyQuestion, ProviderError) as exc:
        print(f"Error: {exc}")
        return 1
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        print(f"Error: Qdrant {type(exc).__name__}: {exc}")
        return 1
    finally:
        client.close()
    if not result.hits:
        print("No matching chunks.")
    for rank, hit in enumerate(result.hits, start=1):
        span = f"{clock(hit.start)}-{clock(hit.end)}"
        print(f"{rank:>2}  {hit.score:.4f}  {span:<15}  {hit.text[:80]}")
    return 0


def print_answer(video_id: str, answer: Answer) -> None:
    print(f"Language: {answer.language}")
    print(f"Summary:  {answer.summary}")
    if answer.moment is None:
        return
    print(f"Moment:   {answer.moment.label}")
    print(f"Link:     https://youtu.be/{video_id}?t={answer.moment.start}")
    print("Evidence:")
    for line in answer.evidence:
        print(f"  [L{line.idx}] {clock(line.start)}  {line.text}")


def print_cache(cache: Lookup) -> None:
    if cache.status == "miss":
        nearest = "none" if cache.similarity is None else f"{cache.similarity:.3f}"
        print(f"Cache:    miss (nearest similarity: {nearest})")
    else:
        print(f"Cache:    {cache.status} (similarity: {cache.similarity:.3f})")


@dataclass(frozen=True)
class Asked:
    answer: Answer
    cache: Lookup
    reranked_by: RerankedBy | None  # None when the answer came from the cache


def cache_key(video_id: str, video: StoredVideo, question: str) -> CacheKey:
    return CacheKey(
        video_id=video_id,
        language=detect_language(question),
        index_version=video.index_version or 0,  # 0: stored without a version
        prompt_version=PROMPT_VERSION,
        caption_language=video.language or "unknown",
    )


def answer_with_cache(
    question: str,
    key: CacheKey,
    *,
    cache: AnswerCache,
    store: ChunkStore,
    embedder: Embedder,
    jina: Reranker,
    llm: JsonLLM,
) -> Asked:
    exact = cache.find_exact(key, question)
    if exact is not None:
        return Asked(exact.answer, exact, None)
    vector = embed_question(question, embedder)
    cached = cache.find_similar(key, question, vector)
    if cached.answer is not None:
        return Asked(cached.answer, cached, None)
    found = retrieve(key.video_id, question, vector, store=store, jina=jina)
    answer = answer_question(question, key.language, found.hits, llm=llm)
    try:
        cache.save(key, question, vector, answer, found.reranked_by)
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        logger.warning("The answer could not be cached: %s", type(exc).__name__)
    return Asked(answer, cached, found.reranked_by)


def ask(url: str, question: str) -> int:
    try:
        video_id = parse_video_id(url)
        settings = load_settings()
        embedder_keys = (
            settings.require("cloudflare_account_id"),
            settings.require("cloudflare_api_token"),
        )
        jina_key = settings.require("jina_api_key")
        groq_key = settings.require("groq_api_key")
        client = open_client(settings)
    except (TranscriptError, ConfigError, StoreError) as exc:
        print(f"Error: {exc}")
        return 1
    try:
        store = ChunkStore(client)
        store.ensure_collection()
        video = store.stored_video(video_id)
        if video is None:
            print(f"Error: {video_id} is not indexed. Run: ytrag add {video_id}")
            return 1
        cache = AnswerCache(client, store)
        cache.ensure_collection()
        with httpx.Client(timeout=TIMEOUT_S) as http:
            started = time.perf_counter()
            asked = answer_with_cache(
                question,
                cache_key(video_id, video, question),
                cache=cache,
                store=store,
                embedder=CloudflareEmbedder(*embedder_keys, settings.embed_model, http),
                jina=JinaReranker(jina_key, settings.rerank_model, http),
                llm=GroqLLM(groq_key, settings.llm_model, http),
            )
            seconds = time.perf_counter() - started
    except (EmptyQuestion, ProviderError) as exc:
        print(f"Error: {exc}")
        return 1
    except (UnexpectedResponse, ResponseHandlingException) as exc:
        print(f"Error: Qdrant {type(exc).__name__}: {exc}")
        return 1
    finally:
        client.close()
    if asked.reranked_by == "none":
        print("Warning:  Jina reranking was not used, so the evidence may be weaker.")
    print_answer(video_id, asked.answer)
    print_cache(asked.cache)
    print(f"Took:     {seconds:.2f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Piped or redirected output on Windows defaults to cp1252, which cannot print Hindi or Bengali.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="ytrag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="make one tiny real call to each provider")
    show = commands.add_parser("transcript", help="fetch a video's captions and show the start")
    index = commands.add_parser("add", help="fetch, chunk, embed and store a video")
    for command in (show, index):
        command.add_argument("url", help="YouTube link or 11-character video ID")
        command.add_argument(
            "--lang", help="caption language code, such as en, hi or bn (default: spoken language)"
        )
    find = commands.add_parser("search", help="show the chunks of a video that match a question")
    find.add_argument("url", help="YouTube link or 11-character video ID of an indexed video")
    find.add_argument("question")
    find.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    question = commands.add_parser("ask", help="answer a question from a video, with a timestamp")
    question.add_argument("url", help="YouTube link or 11-character video ID of an indexed video")
    question.add_argument("question")
    args = parser.parse_args(argv)
    if args.command == "transcript":
        return transcript(args.url, args.lang)
    if args.command == "add":
        return add(args.url, args.lang)
    if args.command == "search":
        return search(args.url, args.question, args.mode)
    if args.command == "ask":
        return ask(args.url, args.question)
    return doctor()
