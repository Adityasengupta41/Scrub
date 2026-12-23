"""Every Qdrant call: the chunk collection, and writing, searching and removing chunks."""

import math
import threading
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from ytrag.clients import EMBED_DIM
from ytrag.config import Settings
from ytrag.deadline import call_timeout
from ytrag.models import Captions, Chunk, Line, VideoInfo

COLLECTION = "ytrag_chunks"
INDEXES = {"video_id": PayloadSchemaType.KEYWORD}
LOCAL_PATH = "./qdrant_data"
# For every call that does not ask for longer, because a student may be waiting for it.
QDRANT_TIMEOUT_S = 10
# For setting up collections and writing a video's chunks: slower, and in the background.
QDRANT_WRITE_TIMEOUT_S = 30
# For saving an answer that is ready to be sent.
SAVE_TIMEOUT_S = 3
TIMED_VIDEOS = 20  # videos whose line times are kept in memory
DETAILED_VIDEOS = 1000  # the same for VideoDetails, which are tiny
UPSERT_BATCH = 64
SCROLL_PAGE = 256
# Fixed so the same video and chunk always get the same point ID, on any machine.
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ytrag/chunks")

CaptionType = Literal["human", "automatic", "uploaded", "supadata"]
# "asked": the request was sent, but it brought no final answer.
SupadataResult = Literal["asked", "no_captions", "captions"]


class StoreError(Exception):
    """The vector store could not be opened. The message is safe to show the user."""


class _OneCallAtATime:
    """A local-folder client for several threads. Qdrant's local mode has no locking of its own."""

    def __init__(self, client: QdrantClient) -> None:
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Callable[..., Any]:
        method = getattr(self._client, name)

        def locked(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return method(*args, **kwargs)

        return locked


def open_client(settings: Settings) -> QdrantClient:
    """Qdrant Cloud or the local folder, by QDRANT_MODE. Tests use QdrantClient(":memory:")."""
    if settings.qdrant_mode == "cloud":
        return QdrantClient(
            url=settings.require("qdrant_url"),
            api_key=settings.require("qdrant_api_key"),
            timeout=QDRANT_TIMEOUT_S,
        )
    try:
        # The API server opens the client in one thread and uses it in others.
        client = QdrantClient(path=LOCAL_PATH, force_disable_check_same_thread=True)
        return cast(QdrantClient, _OneCallAtATime(client))
    except RuntimeError as exc:
        if "already accessed" in str(exc):
            raise StoreError(
                f"The local Qdrant folder {LOCAL_PATH} is in use by another process. "
                "Stop the server first."
            ) from None
        raise


def qdrant_timeout(own_s: int = QDRANT_TIMEOUT_S) -> int:
    """Rounded down to whole seconds, because Qdrant's client drops the decimals."""
    return int(call_timeout(own_s))


def ensure_indexes(
    client: QdrantClient, collection: str, indexes: Mapping[str, PayloadSchemaType]
) -> None:
    """Create the payload indexes the collection lacks. Qdrant Cloud refuses a filter without one.

    Checked even for an existing collection: a lost connection can leave one with no indexes.
    """
    existing = client.get_collection(collection).payload_schema
    for name, schema in indexes.items():
        if name not in existing:
            client.create_payload_index(
                collection,
                field_name=name,
                field_schema=schema,
                timeout=QDRANT_WRITE_TIMEOUT_S,
            )


def point_id(video_id: str, chunk_idx: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{video_id}/{chunk_idx}"))


def _supadata_point_id(video_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{video_id}/supadata"))


def _video_filter(video_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))])


@dataclass(frozen=True)
class Source:
    """What a video's chunks were made from: the same on every chunk of a video."""

    video: VideoInfo
    language: str | None
    caption_type: CaptionType


@dataclass(frozen=True)
class StoredVideo:
    index_version: int | None
    title: str
    language: str | None
    caption_type: str | None


@dataclass(frozen=True)
class SupadataRecord:
    """What came of the last request to Supadata for a video."""

    result: SupadataResult
    asked_at: float  # seconds since 1970, just before the request
    captions: Captions | None = None  # only for the result "captions"


@dataclass(frozen=True)
class VideoDetails:
    duration: int  # whole seconds, the end of the last transcript line
    chunk_count: int


@dataclass(frozen=True)
class Hit:
    """One chunk returned by a search, with the score of the last step that ranked it."""

    video_id: str
    chunk_idx: int
    start: float
    end: float
    text: str
    score: float
    lines: tuple[Line, ...] = ()


def _lines(payload: dict) -> tuple[Line, ...]:
    return tuple(
        Line(int(line["idx"]), float(line["start"]), float(line["end"]), str(line["text"]))
        for line in payload["lines"]
    )


def _hit(point: ScoredPoint) -> Hit:
    # Every field is written by _payload; a missing one is a broken index, so fail loudly
    # instead of inventing a time.
    payload = point.payload or {}
    return Hit(
        video_id=str(payload["video_id"]),
        chunk_idx=int(payload["chunk_idx"]),
        start=float(payload["start"]),
        end=float(payload["end"]),
        text=str(payload["text"]),
        score=point.score,
        lines=_lines(payload),
    )


class LineTimes:
    """Start and end of every line of a video, at 16 bytes a line."""

    def __init__(self, spans: Iterable[tuple[int, float, float]]) -> None:
        self._starts, self._ends = array("d"), array("d")
        for idx, start, end in spans:
            missing = idx + 1 - len(self._starts)
            if missing > 0:
                self._starts.extend([math.nan] * missing)
                self._ends.extend([math.nan] * missing)
            self._starts[idx], self._ends[idx] = start, end

    def __len__(self) -> int:
        return len(self._starts)

    def get(self, idx: int) -> tuple[float, float] | None:
        """None if the video has no such line."""
        if not 0 <= idx < len(self._starts) or math.isnan(self._starts[idx]):
            return None
        return self._starts[idx], self._ends[idx]


class _VideoMemory[T]:
    """What was read about the videos used last. The least recently used one is dropped first."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._lock = threading.Lock()
        self._videos: OrderedDict[str, tuple[Hashable, T]] = OrderedDict()
        self._forgotten = 0

    def get(self, video_id: str, version: Hashable) -> tuple[T | None, int]:
        """What is known if it is of this version, and a mark that `put` needs."""
        with self._lock:
            stored_version, known = self._videos.get(video_id, (None, None))
            if known is None or stored_version != version:
                return None, self._forgotten
            self._videos.move_to_end(video_id)
            return known, self._forgotten

    def put(self, video_id: str, version: Hashable, known: T, mark: int) -> None:
        with self._lock:
            if mark != self._forgotten:  # a video changed while this was being read
                return
            self._videos[video_id] = (version, known)
            self._videos.move_to_end(video_id)
            if len(self._videos) > self._size:
                self._videos.popitem(last=False)

    def forget(self, video_id: str) -> None:
        with self._lock:
            self._forgotten += 1
            self._videos.pop(video_id, None)


def _sparse_query(indices: list[int]) -> SparseVector:
    return SparseVector(indices=indices, values=[1.0] * len(indices))


def _line_payloads(lines: Iterable[Line]) -> list[dict[str, object]]:
    return [
        {"idx": line.idx, "start": line.start, "end": line.end, "text": line.text} for line in lines
    ]


def _supadata_payload(video_id: str, record: SupadataRecord) -> dict[str, object]:
    # Not named video_id, so no search, count or delete of the video's chunks finds this point.
    payload: dict[str, object] = {
        "supadata_video_id": video_id,
        "result": record.result,
        "asked_at": record.asked_at,
    }
    if record.captions is not None:
        payload["language"] = record.captions.language_code
        payload["language_guessed"] = record.captions.language_guessed
        payload["lines"] = _line_payloads(record.captions.lines)
    return payload


def _supadata_record(payload: dict) -> SupadataRecord:
    result, asked_at = payload["result"], float(payload["asked_at"])
    if result != "captions":
        return SupadataRecord(result, asked_at)
    captions = Captions(
        language_code=str(payload["language"]),
        is_generated=None,
        language_guessed=bool(payload["language_guessed"]),
        lines=_lines(payload),
        source="supadata",
    )
    return SupadataRecord(result, asked_at, captions)


def _payload(source: Source, chunk: Chunk, index_version: int) -> dict[str, object]:
    return {
        "video_id": source.video.video_id,
        "title": source.video.title,
        "channel": source.video.channel,
        "language": source.language,
        "caption_type": source.caption_type,
        "chunk_idx": chunk.idx,
        "start": chunk.start,
        "end": chunk.end,
        "text": chunk.text,
        "lines": _line_payloads(chunk.lines),
        "index_version": index_version,
        "complete": False,  # add_chunks sets it to True once every chunk is stored
    }


class ChunkStore:
    def __init__(self, client: QdrantClient) -> None:
        self._client = client
        self._times = _VideoMemory[LineTimes](TIMED_VIDEOS)
        self._details = _VideoMemory[VideoDetails](DETAILED_VIDEOS)

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config={"dense": VectorParams(size=EMBED_DIM, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
                timeout=QDRANT_WRITE_TIMEOUT_S,
            )
        ensure_indexes(self._client, COLLECTION, INDEXES)

    def stored_video(self, video_id: str) -> StoredVideo | None:
        """What a video's chunks were stored with, or None if it has none or only some of them."""
        records, _ = self._client.scroll(
            COLLECTION,
            scroll_filter=_video_filter(video_id),
            limit=1,
            with_payload=["index_version", "title", "language", "caption_type", "complete"],
            timeout=qdrant_timeout(),
        )
        if not records:
            return None
        payload = records[0].payload or {}
        # Videos stored before this field existed do not have it, and count as complete.
        if payload.get("complete") is False:
            return None
        version = payload.get("index_version")
        title = payload.get("title")
        language = payload.get("language")
        caption_type = payload.get("caption_type")
        return StoredVideo(
            index_version=version if isinstance(version, int) else None,
            title=title if isinstance(title, str) else video_id,
            language=language if isinstance(language, str) else None,
            caption_type=caption_type if isinstance(caption_type, str) else None,
        )

    def supadata_record(self, video_id: str) -> SupadataRecord | None:
        """None if Supadata was never asked for this video."""
        records = self._client.retrieve(
            COLLECTION,
            ids=[_supadata_point_id(video_id)],
            with_payload=True,
            timeout=qdrant_timeout(),
        )
        return _supadata_record(records[0].payload or {}) if records else None

    def save_supadata_record(self, video_id: str, record: SupadataRecord) -> None:
        """`delete_video` leaves it, so that deleting a video does not cost another credit."""
        point = PointStruct(
            id=_supadata_point_id(video_id),
            vector={},
            payload=_supadata_payload(video_id, record),
        )
        self._client.upsert(COLLECTION, points=[point], timeout=QDRANT_WRITE_TIMEOUT_S)

    def count(self, video_id: str) -> int:
        return self._client.count(COLLECTION, count_filter=_video_filter(video_id)).count

    def lines(self, video_id: str) -> dict[int, Line]:
        """The video's whole stored transcript, by line number."""
        payloads = self._payloads(video_id, ["lines"])
        return {line.idx: line for payload in payloads for line in _lines(payload)}

    def line_times(self, video_id: str, version: Hashable) -> LineTimes:
        """The times of the video's lines, read from Qdrant only the first time.

        `version` says which transcript is meant. Another process may have replaced the one that
        is in memory, and then the version differs.
        """
        times, mark = self._times.get(video_id, version)
        if times is None:
            fields = ["lines[].idx", "lines[].start", "lines[].end"]
            times = LineTimes(
                (int(line["idx"]), float(line["start"]), float(line["end"]))
                for payload in self._payloads(video_id, fields)
                for line in payload["lines"]
            )
            if len(times):
                self._times.put(video_id, version, times, mark)
        return times

    def details(self, video_id: str, version: Hashable) -> VideoDetails | None:
        """Read from Qdrant only the first time, like `line_times`. None if nothing is stored."""
        details, mark = self._details.get(video_id, version)
        if details is None:
            ends = [
                (int(payload["chunk_idx"]), float(payload["end"]))
                for payload in self._payloads(video_id, ["chunk_idx", "end"])
            ]
            if not ends:
                return None
            _, last_end = max(ends)
            details = VideoDetails(int(last_end), len(ends))
            self._details.put(video_id, version, details, mark)
        return details

    def _forget(self, video_id: str) -> None:
        self._times.forget(video_id)
        self._details.forget(video_id)

    def _payloads(self, video_id: str, fields: list[str]) -> Iterator[dict[str, Any]]:
        """These fields of every chunk of the video."""
        offset = None
        while True:
            records, offset = self._client.scroll(
                COLLECTION,
                scroll_filter=_video_filter(video_id),
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=fields,
                timeout=qdrant_timeout(),
            )
            for record in records:
                yield record.payload or {}
            if offset is None:
                return

    def delete_video(self, video_id: str) -> None:
        try:
            self._client.delete(
                COLLECTION,
                points_selector=FilterSelector(filter=_video_filter(video_id)),
                timeout=QDRANT_WRITE_TIMEOUT_S,
            )
        finally:
            self._forget(video_id)  # a delete that timed out may still have happened

    def add_chunks(
        self,
        source: Source,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[tuple[list[int], list[float]]],
        index_version: int,
    ) -> None:
        # strict=True raises ValueError before anything is written if the lengths differ.
        points = [
            PointStruct(
                id=point_id(source.video.video_id, chunk.idx),
                vector={
                    "dense": dense_vector,
                    "sparse": SparseVector(indices=indices, values=values),
                },
                payload=_payload(source, chunk, index_version),
            )
            for chunk, dense_vector, (indices, values) in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), UPSERT_BATCH):
            self._client.upsert(
                COLLECTION,
                points=points[i : i + UPSERT_BATCH],
                timeout=QDRANT_WRITE_TIMEOUT_S,
            )
        # Last, so a crash or a lost connection before this leaves the video marked as partial.
        self._client.set_payload(
            COLLECTION,
            payload={"complete": True},
            points=_video_filter(source.video.video_id),
            timeout=QDRANT_WRITE_TIMEOUT_S,
        )
        self._forget(source.video.video_id)

    def search_dense(self, video_id: str, dense: list[float], limit: int) -> list[Hit]:
        response = self._client.query_points(
            COLLECTION,
            query=dense,
            using="dense",
            query_filter=_video_filter(video_id),
            limit=limit,
            with_payload=True,
            timeout=qdrant_timeout(),
        )
        return [_hit(point) for point in response.points]

    def search_sparse(self, video_id: str, indices: list[int], limit: int) -> list[Hit]:
        response = self._client.query_points(
            COLLECTION,
            query=_sparse_query(indices),
            using="sparse",
            query_filter=_video_filter(video_id),
            limit=limit,
            with_payload=True,
            timeout=qdrant_timeout(),
        )
        return [_hit(point) for point in response.points]

    def search_hybrid(
        self, video_id: str, dense: list[float], indices: list[int], limit: int
    ) -> list[Hit]:
        """Dense and sparse in one call, merged by reciprocal rank fusion."""
        only_this_video = _video_filter(video_id)
        response = self._client.query_points(
            COLLECTION,
            prefetch=[
                Prefetch(query=dense, using="dense", filter=only_this_video, limit=limit),
                Prefetch(
                    query=_sparse_query(indices),
                    using="sparse",
                    filter=only_this_video,
                    limit=limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=limit,
            with_payload=True,
            timeout=qdrant_timeout(),
        )
        return [_hit(point) for point in response.points]
