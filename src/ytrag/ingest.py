"""Turn a YouTube URL into an indexed video: fetch, chunk, embed, store."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import httpx

from ytrag.chunking import chunk_lines
from ytrag.models import Captions, Line
from ytrag.store import CaptionType, ChunkStore, Source, StoredVideo, SupadataRecord
from ytrag.text import sparse_vector
from ytrag.transcript import (
    CaptionFallback,
    NoCaptions,
    TranscriptBlocked,
    TranscriptLister,
    base_language,
    fetch_lines,
    fetch_video_info,
    parse_video_id,
)

# Raise this when chunking, embedding or payload changes, so old videos are indexed again.
INDEX_VERSION = 3
SUPADATA_RETRY_S = 24 * 60 * 60  # after a request without a final answer

Stage = Literal["fetching", "chunking", "embedding", "storing", "ready"]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestResult:
    video_id: str
    title: str
    language: str | None
    caption_type: str | None
    chunk_count: int
    already_indexed: bool
    language_guessed: bool
    replaced: bool  # an earlier transcript of this video was replaced


def _ignore_progress(stage: Stage) -> None:
    pass


def _stands_in(stored: StoredVideo) -> bool:
    return stored.caption_type in ("uploaded", "supadata")


def is_current(
    stored: StoredVideo, language: str | None = None, *, uploading: bool = False
) -> bool:
    """Stored with this INDEX_VERSION and, if a language is asked for, in that language.

    A transcript that is not from YouTube only stands in for YouTube's, so a fetch always tries to
    replace it.
    """
    if _stands_in(stored) and not uploading:
        return False
    if stored.index_version != INDEX_VERSION:
        return False
    if language is None:
        return True
    return stored.language is not None and base_language(stored.language) == base_language(language)


def _ask_supadata(
    video_id: str, language: str | None, store: ChunkStore, supadata: CaptionFallback
) -> Captions:
    """What Supadata said about this video, asking it only if there is no final answer yet.

    Captions and "no captions" are final, because each request can cost a credit. The captions are
    kept because embedding or storing them can fail after the credit is spent.
    """
    now = time.time()
    record = store.supadata_record(video_id)
    if record is not None:
        if record.captions is not None:
            return record.captions
        if record.result == "no_captions":
            raise NoCaptions("This video has no captions.")
        if now - record.asked_at < SUPADATA_RETRY_S:
            raise TranscriptBlocked("Supadata failed for this video less than 24 hours ago.")
    # Before the request, so it counts even if the server stops during it.
    store.save_supadata_record(video_id, SupadataRecord("asked", now))
    try:
        captions = supadata.fetch(video_id, language)
    except NoCaptions:
        store.save_supadata_record(video_id, SupadataRecord("no_captions", now))
        raise
    store.save_supadata_record(video_id, SupadataRecord("captions", now, captions))
    return captions


def _fetch(
    video_id: str,
    language: str | None,
    transcript_api: TranscriptLister | None,
    store: ChunkStore,
    fallback: CaptionFallback | None,
) -> Captions:
    """From YouTube. The fallback costs money, so it is used only when YouTube blocks us."""
    try:
        return fetch_lines(video_id, transcript_api, language)
    except TranscriptBlocked as exc:
        if fallback is None:
            raise
        return _ask_supadata(video_id, exc.language, store, fallback)


def _caption_type(captions: Captions) -> CaptionType:
    if captions.source == "supadata":
        return "supadata"
    return "automatic" if captions.is_generated else "human"


def _source(
    video_id: str,
    lines: Sequence[Line] | None,
    language: str | None,
    transcript_api: TranscriptLister | None,
    store: ChunkStore,
    fallback: CaptionFallback | None,
    http: httpx.Client,
) -> tuple[Source, Sequence[Line], bool]:
    """Captions and video details, and whether the spoken language was guessed."""
    if lines is not None:
        if not lines:
            raise NoCaptions("There are no caption lines to index.")
        source = Source(fetch_video_info(video_id, http), language, "uploaded")
        return source, lines, False
    captions = _fetch(video_id, language, transcript_api, store, fallback)
    info = fetch_video_info(video_id, http)
    source = Source(info, captions.language_code, _caption_type(captions))
    return source, captions.lines, captions.language_guessed


def ingest(
    url: str,
    lines: Sequence[Line] | None = None,
    *,
    store: ChunkStore,
    embedder: Embedder,
    http: httpx.Client,
    forget_answers: Callable[[str], None],
    language: str | None = None,
    transcript_api: TranscriptLister | None = None,
    fallback: CaptionFallback | None = None,
    on_progress: Callable[[Stage], None] = _ignore_progress,
) -> IngestResult:
    """Index a video. `lines` are pasted or uploaded captions, used instead of fetching them.

    `language` picks the caption track; for uploaded lines it records their language.
    `fallback` gives the captions when YouTube blocks this machine. It is not used for a video whose
    stored transcript was pasted or came from it.
    `forget_answers` deletes the video's cached answers, whose line numbers mean the old lines.
    """
    video_id = parse_video_id(url)
    store.ensure_collection()
    stored = store.stored_video(video_id)
    if stored is not None and is_current(stored, language, uploading=lines is not None):
        on_progress("ready")
        return IngestResult(
            video_id,
            stored.title,
            stored.language,
            stored.caption_type,
            store.count(video_id),
            already_indexed=True,
            language_guessed=False,  # warned about when it was indexed
            replaced=False,
        )

    on_progress("fetching")
    if stored is not None and _stands_in(stored):
        fallback = None
    source, lines, guessed = _source(
        video_id, lines, language, transcript_api, store, fallback, http
    )

    on_progress("chunking")
    chunks = chunk_lines(lines)

    on_progress("embedding")
    dense = embedder.embed([f"{source.video.title}\n{chunk.text}" for chunk in chunks])
    sparse = [sparse_vector(chunk.text) for chunk in chunks]

    on_progress("storing")
    # Before the old transcript goes: if this fails, that transcript is still there and whole.
    forget_answers(video_id)
    stored_ok = False
    try:
        # Chunks from an older index_version may outnumber the new ones; clear them all first.
        store.delete_video(video_id)
        store.add_chunks(source, chunks, dense, sparse, INDEX_VERSION)
        stored_ok = True
    finally:
        if not stored_ok:
            store.delete_video(video_id)

    on_progress("ready")
    return IngestResult(
        video_id,
        source.video.title,
        source.language,
        source.caption_type,
        len(chunks),
        already_indexed=False,
        language_guessed=guessed,
        replaced=stored is not None,
    )
