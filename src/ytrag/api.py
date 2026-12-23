"""The HTTP API. Run: uv run uvicorn ytrag.api:app --reload"""

import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractContextManager, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ytrag import service
from ytrag.cache import CacheStatus
from ytrag.client_ip import visitor_address
from ytrag.clients import ProviderError, log_text
from ytrag.config import load_settings
from ytrag.deadline import QUESTION_BUDGET_S, OutOfTime, time_budget
from ytrag.errors import BUSY, UNEXPECTED, ErrorCode, ErrorReply, error_reply
from ytrag.ingest import Stage, ingest, is_current
from ytrag.jobs import Failure, IndexJobs, TooManyJobs
from ytrag.limits import DailyBudgetUsed, LimitReached, Limits
from ytrag.memory import peak_memory_mb
from ytrag.models import Line
from ytrag.retrieval import RerankedBy
from ytrag.service import (
    QDRANT_ERRORS,
    SAVE_ERRORS,
    Asked,
    NotIndexed,
    Retrieval,
    Services,
    StillIndexing,
    TranscriptSource,
    UploadRefused,
    open_services,
    transcript_source,
)
from ytrag.store import StoredVideo
from ytrag.text import Language
from ytrag.transcript import TranscriptError, parse_uploaded, parse_video_id

logger = logging.getLogger(__name__)

FRONTEND = Path("frontend")
# Only this site, the YouTube player with its script and thumbnails, and Google Fonts.
FRONTEND_POLICY = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self' https://www.youtube.com",
        "style-src 'self' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' https://i.ytimg.com",
        "connect-src 'self'",
        "frame-src https://www.youtube-nocookie.com",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ]
)
MAX_TRANSCRIPT_CHARS = 2_000_000  # a 10-hour video is well under 1 million
# MAX_TRANSCRIPT_CHARS at up to 6 bytes each in JSON, and some room.
MAX_BODY_BYTES = 13_000_000
# A pasted transcript is taken only after fetching the captions failed with one of these.
UPLOAD_AFTER = ("TRANSCRIPT_BLOCKED", "NO_CAPTIONS")


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str


class ErrorBody(BaseModel):
    error: ErrorDetail


class VideoRequest(BaseModel):
    url: Annotated[str, StringConstraints(max_length=2000)]


class TranscriptRequest(BaseModel):
    text: Annotated[str, StringConstraints(max_length=MAX_TRANSCRIPT_CHARS)]


class AskRequest(BaseModel):
    video_id: Annotated[str, StringConstraints(max_length=2000)]
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
    language: Language | None = None


class VideoReply(BaseModel):
    video_id: str
    status: Literal["indexing", "ready", "failed"]
    title: str | None = None
    stage: Stage | None = None
    error: ErrorDetail | None = None
    # These three are known only when the video is ready.
    duration: int | None = None
    chunk_count: int | None = None
    transcript_source: TranscriptSource | None = None


class FromObject(BaseModel):
    """Built straight from a dataclass that has the same field names."""

    model_config = ConfigDict(from_attributes=True)


class LineReply(FromObject):
    idx: int
    start: float
    end: float
    text: str


class TranscriptReply(BaseModel):
    video_id: str
    title: str
    lines: list[LineReply]


class MomentReply(FromObject):
    start: int
    end: int
    label: str


class MatchReply(BaseModel):
    start: int
    end: int
    score: float | None


class RetrievalReply(BaseModel):
    candidates: int
    kept: int
    reranked_by: RerankedBy
    matches: list[MatchReply]


class AnswerReply(BaseModel):
    covered: bool
    summary: str
    language: Language
    moment: MomentReply | None
    also_at: list[MomentReply]
    evidence: list[LineReply]
    cache: CacheStatus
    similarity: float | None
    timings_ms: dict[str, int]
    # The defaults are for history saved before these fields existed.
    transcript_source: TranscriptSource = "youtube"
    retrieval: RetrievalReply | None = None  # also None for an answer from the cache


class HistoryEntry(FromObject):
    id: str
    video_id: str
    question: str
    created_at: str
    answer: AnswerReply


class HistoryReply(BaseModel):
    items: list[HistoryEntry]


class HealthReply(BaseModel):
    status: Literal["ok"] = "ok"


def _services(request: Request) -> Services:
    return request.app.state.services


def _jobs(request: Request) -> IndexJobs:
    return request.app.state.jobs


def _limits(request: Request) -> Limits:
    return request.app.state.limits


def _client_ip(request: Request) -> str:
    """The address that the hourly limits count."""
    visitor = visitor_address(",".join(request.headers.getlist("X-Forwarded-For")))
    if visitor is not None:
        return visitor
    return request.client.host if request.client else "unknown"


ServicesDep = Annotated[Services, Depends(_services)]
JobsDep = Annotated[IndexJobs, Depends(_jobs)]
LimitsDep = Annotated[Limits, Depends(_limits)]
ClientIp = Annotated[str, Depends(_client_ip)]
SessionId = Annotated[
    str,
    Header(
        alias="X-Session-Id",
        pattern=r"^[A-Za-z0-9_-]{16,64}$",
        description="A random ID made by the browser, such as crypto.randomUUID()",
    ),
]

router = APIRouter(prefix="/api", responses={422: {"model": ErrorBody}})


def _run_index(
    services: Services, jobs: IndexJobs, video_id: str, lines: Sequence[Line] | None
) -> None:
    reply = UNEXPECTED  # stays for an exception not listed below, so a job never hangs
    done = False
    try:
        ingest(
            video_id,
            lines,
            store=services.store,
            embedder=services.embedder,
            http=services.http,
            forget_answers=services.cache.delete_video,
            transcript_api=services.transcripts,
            fallback=services.fallback,
            on_progress=lambda stage: jobs.advance(video_id, stage),
        )
        done = True
    except (TranscriptError, ProviderError) as exc:
        logger.warning("Indexing %s failed: %s", video_id, log_text(exc))
        reply = error_reply(exc)
        if lines is None and reply.code in UPLOAD_AFTER:
            jobs.allow_upload(video_id)
    except QDRANT_ERRORS as exc:
        logger.warning("Indexing %s failed: Qdrant %s", video_id, type(exc).__name__)
        reply = BUSY
    finally:
        if done:
            jobs.finish(video_id)
        else:
            jobs.fail(video_id, Failure(reply.code, reply.message))
        peak = peak_memory_mb()
        if peak is not None:
            logger.info("Peak memory after indexing %s: %d MB", video_id, peak)


def _video_reply(services: Services, jobs: IndexJobs, video_id: str) -> VideoReply:
    job = jobs.get(video_id)
    if job is not None and job.failure is None:
        return VideoReply(video_id=video_id, status="indexing", stage=job.stage)
    stored = services.store.stored_video(video_id)
    if stored is not None:
        details = services.store.details(video_id, stored)
        return VideoReply(
            video_id=video_id,
            status="ready",
            title=stored.title,
            stage="ready",
            duration=details.duration if details else None,
            chunk_count=details.chunk_count if details else None,
            transcript_source=transcript_source(stored),
        )
    if job is None or job.failure is None:
        raise NotIndexed(video_id)
    error = ErrorDetail(code=job.failure.code, message=job.failure.message)
    return VideoReply(video_id=video_id, status="failed", stage=job.stage, error=error)


def _start_index(
    services: Services,
    jobs: IndexJobs,
    tasks: BackgroundTasks,
    response: Response,
    video_id: str,
    lines: Sequence[Line] | None = None,
) -> VideoReply:
    """Index in the background, unless the video is already being indexed."""
    if jobs.start(video_id):
        tasks.add_task(_run_index, services, jobs, video_id, lines)
    reply = _video_reply(services, jobs, video_id)
    response.status_code = 202 if reply.status == "indexing" else 200
    return reply


@router.post("/videos")
def add_video(
    body: VideoRequest,
    tasks: BackgroundTasks,
    response: Response,
    services: ServicesDep,
    jobs: JobsDep,
) -> VideoReply:
    video_id = parse_video_id(body.url)
    stored = services.store.stored_video(video_id)
    if stored is not None and is_current(stored):
        return _video_reply(services, jobs, video_id)
    try:
        return _start_index(services, jobs, tasks, response, video_id)
    except TooManyJobs:
        if stored is None:
            raise
        return _video_reply(services, jobs, video_id)  # the stored transcript still works


@router.get("/videos/{video_id}")
def get_video(video_id: str, services: ServicesDep, jobs: JobsDep) -> VideoReply:
    return _video_reply(services, jobs, parse_video_id(video_id))


@router.post("/videos/{video_id}/transcript")
def add_transcript(
    video_id: str,
    body: TranscriptRequest,
    tasks: BackgroundTasks,
    response: Response,
    services: ServicesDep,
    jobs: JobsDep,
    limits: LimitsDep,
    ip: ClientIp,
) -> VideoReply:
    """Only for a video whose captions could not be fetched, and that has no transcript yet."""
    parsed_id = parse_video_id(video_id)
    if services.store.stored_video(parsed_id) is not None:
        raise UploadRefused("This video already has a transcript, so nothing was changed.")
    if not jobs.may_upload(parsed_id):
        raise UploadRefused(
            "Add the video by its link first. Pasting a transcript is only for videos whose "
            "captions could not be fetched."
        )
    lines = parse_uploaded(body.text)
    jobs.check_room()  # first, so a refused paste does not count
    limits.take_upload(ip)
    return _start_index(services, jobs, tasks, response, parsed_id, lines)


def _usable_video(services: Services, jobs: IndexJobs, video_id: str) -> StoredVideo:
    """The stored video, unless its transcript is missing or only partly stored.

    While a new version is still being fetched, the stored one stays usable.
    """
    job = jobs.get(video_id)
    running = job is not None and job.failure is None
    stored = services.store.stored_video(video_id)
    if running and (stored is None or job.stage == "storing"):
        raise StillIndexing(video_id)
    if stored is None:
        raise NotIndexed(video_id)
    return stored


@router.get("/videos/{video_id}/transcript")
def get_transcript(video_id: str, services: ServicesDep, jobs: JobsDep) -> TranscriptReply:
    parsed_id = parse_video_id(video_id)
    stored = _usable_video(services, jobs, parsed_id)
    lines = services.store.lines(parsed_id)
    return TranscriptReply(
        video_id=parsed_id,
        title=stored.title,
        lines=[LineReply.model_validate(lines[idx]) for idx in sorted(lines)],
    )


def _retrieval_reply(retrieval: Retrieval) -> RetrievalReply:
    # Without Jina the score is the hybrid one, which means nothing to a reader.
    by_jina = retrieval.reranked_by == "jina"
    return RetrievalReply(
        candidates=retrieval.candidates,
        kept=len(retrieval.kept),
        reranked_by=retrieval.reranked_by,
        matches=[
            MatchReply(start=int(hit.start), end=int(hit.end), score=hit.score if by_jina else None)
            for hit in retrieval.kept
        ],
    )


def _answer_reply(asked: Asked) -> AnswerReply:
    answer = asked.answer
    return AnswerReply(
        covered=answer.covered,
        summary=answer.summary,
        language=answer.language,
        moment=MomentReply.model_validate(answer.moment) if answer.moment else None,
        also_at=[MomentReply.model_validate(moment) for moment in answer.also_at],
        evidence=[LineReply.model_validate(line) for line in answer.evidence],
        cache=asked.cache.status,
        similarity=asked.cache.similarity,
        timings_ms=asked.timings_ms,
        transcript_source=asked.transcript_source,
        retrieval=_retrieval_reply(asked.retrieval) if asked.retrieval else None,
    )


@router.post("/ask")
def ask(
    body: AskRequest,
    session_id: SessionId,
    services: ServicesDep,
    jobs: JobsDep,
    limits: LimitsDep,
    ip: ClientIp,
) -> AnswerReply:
    video_id = parse_video_id(body.video_id)
    with time_budget(QUESTION_BUDGET_S):
        # Half a transcript would give, and cache, a wrong "not covered".
        video = _usable_video(services, jobs, video_id)
        asked = service.ask(
            services,
            video_id,
            body.question,
            body.language,
            before_new_answer=lambda: limits.take_answer(session_id, ip),
            video=video,
        )
        reply = _answer_reply(asked)
        try:
            services.history.add(session_id, video_id, body.question, reply.model_dump())
        except SAVE_ERRORS as exc:
            logger.warning("The question could not be added to history: %s", type(exc).__name__)
    return reply


@router.get("/history")
def get_history(
    session_id: SessionId,
    services: ServicesDep,
    video_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> HistoryReply:
    parsed_id = parse_video_id(video_id) if video_id else None
    items = services.history.recent(session_id, parsed_id, limit)
    return HistoryReply(items=[HistoryEntry.model_validate(item) for item in items])


@router.delete("/history", status_code=204)
def clear_history(session_id: SessionId, services: ServicesDep) -> None:
    services.history.clear(session_id)


@router.get("/health")
async def health() -> HealthReply:
    # async, so it needs no thread and still answers when all of them are busy.
    return HealthReply()


def _json(reply: ErrorReply) -> JSONResponse:
    body = {"error": {"code": reply.code, "message": reply.message}}
    return JSONResponse(body, status_code=reply.status)


def _on_known_error(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, ProviderError | OutOfTime):
        logger.warning("%s %s failed: %s", request.method, request.url.path, log_text(exc))
    return _json(error_reply(exc))


def _on_qdrant_error(request: Request, exc: Exception) -> JSONResponse:
    logger.warning("%s %s: Qdrant %s", request.method, request.url.path, type(exc).__name__)
    return _json(BUSY)


def _on_unexpected(request: Request, exc: Exception) -> JSONResponse:
    # Starlette raises the exception again after this reply, so the server log has the details.
    return _json(UNEXPECTED)


def _on_invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    fields = [str(error["loc"][-1]) for error in exc.errors()]
    if "question" in fields:
        message = "Write a question of 3 to 300 characters."
    elif "X-Session-Id" in fields:
        message = "The X-Session-Id header must be 16 to 64 letters, digits, '-' or '_'."
    else:
        message = f"The request is not valid. Check: {', '.join(dict.fromkeys(fields))}."
    return _json(ErrorReply(422, "INVALID_REQUEST", message))


def _on_http_error(request: Request, exc: HTTPException) -> JSONResponse:
    """Unknown paths and wrong methods."""
    return _json(ErrorReply(exc.status_code, "INVALID_REQUEST", str(exc.detail)))


def _open_from_env() -> AbstractContextManager[Services]:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    # Only this package: httpx logs full URLs, and Cloudflare's contains the account ID.
    logging.getLogger("ytrag").setLevel(logging.INFO)
    return open_services(load_settings())


class _BodyLimit:
    """Stop reading a request that is too large, before it fills the server's memory."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        received = 0

        async def limited() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, "The request is too large.")
            return message

        await self._app(scope, limited, send)


class _Frontend(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Content-Security-Policy"] = FRONTEND_POLICY
        # The browser asks each time if a file changed, so a new version is never mixed with an old.
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    open_clients: Callable[[], AbstractContextManager[Services]] = _open_from_env,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with open_clients() as services:
            app.state.services = services
            yield

    app = FastAPI(title="ytrag", lifespan=lifespan)
    app.add_middleware(_BodyLimit)
    app.state.jobs = IndexJobs()
    app.state.limits = Limits()
    app.include_router(router)
    for known in (
        TranscriptError,
        ProviderError,
        OutOfTime,
        NotIndexed,
        StillIndexing,
        UploadRefused,
        TooManyJobs,
        LimitReached,
        DailyBudgetUsed,
    ):
        app.add_exception_handler(known, _on_known_error)
    for qdrant_error in QDRANT_ERRORS:
        app.add_exception_handler(qdrant_error, _on_qdrant_error)
    app.add_exception_handler(RequestValidationError, _on_invalid_request)
    app.add_exception_handler(HTTPException, _on_http_error)
    app.add_exception_handler(Exception, _on_unexpected)
    if FRONTEND.is_dir():
        app.mount("/", _Frontend(directory=FRONTEND, html=True))
    return app


app = create_app()
