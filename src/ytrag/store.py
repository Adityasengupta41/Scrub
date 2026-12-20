"""Every Qdrant call: the chunk collection, writing a video's chunks, and removing them."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from ytrag.clients import EMBED_DIM, TIMEOUT_S
from ytrag.config import Settings
from ytrag.models import Chunk, VideoInfo

COLLECTION = "ytrag_chunks"
LOCAL_PATH = "./qdrant_data"
UPSERT_BATCH = 64
# Fixed so the same video and chunk always get the same point ID, on any machine.
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ytrag/chunks")

CaptionType = Literal["human", "automatic", "uploaded"]


class StoreError(Exception):
    """The vector store could not be opened. The message is safe to show the user."""


def open_client(settings: Settings) -> QdrantClient:
    """Qdrant Cloud or the local folder, by QDRANT_MODE. Tests use QdrantClient(":memory:")."""
    if settings.qdrant_mode == "cloud":
        return QdrantClient(
            url=settings.require("qdrant_url"),
            api_key=settings.require("qdrant_api_key"),
            timeout=int(TIMEOUT_S),
        )
    try:
        return QdrantClient(path=LOCAL_PATH)
    except RuntimeError as exc:
        if "already accessed" in str(exc):
            raise StoreError(
                f"The local Qdrant folder {LOCAL_PATH} is in use by another process. "
                "Stop the server first."
            ) from None
        raise


def point_id(video_id: str, chunk_idx: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{video_id}/{chunk_idx}"))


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
        "lines": [
            {"idx": line.idx, "start": line.start, "end": line.end, "text": line.text}
            for line in chunk.lines
        ],
        "index_version": index_version,
    }


class ChunkStore:
    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    def ensure_collection(self) -> None:
        if self._client.collection_exists(COLLECTION):
            return
        self._client.create_collection(
            COLLECTION,
            vectors_config={"dense": VectorParams(size=EMBED_DIM, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )
        self._client.create_payload_index(
            COLLECTION, field_name="video_id", field_schema=PayloadSchemaType.KEYWORD
        )

    def stored_video(self, video_id: str) -> StoredVideo | None:
        """What a video's chunks were stored with, or None if it has no chunks."""
        records, _ = self._client.scroll(
            COLLECTION,
            scroll_filter=_video_filter(video_id),
            limit=1,
            with_payload=["index_version", "title", "language", "caption_type"],
        )
        if not records:
            return None
        payload = records[0].payload or {}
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

    def count(self, video_id: str) -> int:
        return self._client.count(COLLECTION, count_filter=_video_filter(video_id)).count

    def delete_video(self, video_id: str) -> None:
        self._client.delete(
            COLLECTION, points_selector=FilterSelector(filter=_video_filter(video_id))
        )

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
            self._client.upsert(COLLECTION, points=points[i : i + UPSERT_BATCH])
