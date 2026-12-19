"""Terminal commands: `ytrag doctor` and `ytrag transcript <url>`."""

import argparse
import io
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import groq
import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ytrag.clients import TIMEOUT_S, CloudflareEmbedder, JinaReranker, ProviderError
from ytrag.config import ConfigError, Settings, load_settings
from ytrag.transcript import TranscriptError, fetch_lines, fetch_video_info, parse_video_id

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
    ranked = reranker.rerank("ping", ["pong", "ping pong"], top_n=2)
    return f"{len(ranked)} results from {settings.rerank_model}"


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


def clock(seconds: float) -> str:
    whole = int(seconds)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def transcript(url: str) -> int:
    try:
        video_id = parse_video_id(url)
        captions = fetch_lines(video_id)
    except TranscriptError as exc:
        print(f"Error: {exc}")
        return 1
    with httpx.Client() as http:
        info = fetch_video_info(video_id, http)
    kind = "automatic" if captions.is_generated else "human"
    print(f"Title:    {info.title}")
    print(f"Channel:  {info.channel or 'unknown'}")
    print(f"Language: {captions.language_code} ({kind} captions)")
    print(f"Lines:    {len(captions.lines)}")
    for line in captions.lines[:5]:
        print(f"[L{line.idx}] {clock(line.start)}-{clock(line.end)}  {line.text}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # Piped or redirected output on Windows defaults to cp1252, which cannot print Hindi or Bengali.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="ytrag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="make one tiny real call to each provider")
    show = commands.add_parser("transcript", help="fetch a video's captions and show the start")
    show.add_argument("url", help="YouTube link or 11-character video ID")
    args = parser.parse_args(argv)
    if args.command == "transcript":
        return transcript(args.url)
    return doctor()
