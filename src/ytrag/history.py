"""Each visitor's past questions with their full answers, so reopening one needs no LLM call."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Direction,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    OrderBy,
    PayloadSchemaType,
    PointStruct,
)

from ytrag.store import (
    QDRANT_WRITE_TIMEOUT_S,
    SAVE_TIMEOUT_S,
    ensure_indexes,
    qdrant_timeout,
)

COLLECTION = "ytrag_history"
INDEXES = {
    "session_id": PayloadSchemaType.KEYWORD,
    "video_id": PayloadSchemaType.KEYWORD,
    "created_at": PayloadSchemaType.DATETIME,
}


@dataclass(frozen=True)
class HistoryItem:
    id: str
    video_id: str
    question: str
    created_at: str  # ISO 8601, UTC
    answer: dict[str, object]


def _filter(session_id: str, video_id: str | None = None) -> Filter:
    fields = {"session_id": session_id}
    if video_id is not None:
        fields["video_id"] = video_id
    return Filter(
        must=[
            FieldCondition(key=name, match=MatchValue(value=value))
            for name, value in fields.items()
        ]
    )


class HistoryStore:
    def __init__(self, client: QdrantClient) -> None:
        self._client = client

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION, vectors_config={}, timeout=QDRANT_WRITE_TIMEOUT_S
            )
        ensure_indexes(self._client, COLLECTION, INDEXES)

    def add(self, session_id: str, video_id: str, question: str, answer: dict[str, object]) -> None:
        payload = {
            "session_id": session_id,
            "video_id": video_id,
            "question": question,
            "created_at": datetime.now(UTC).isoformat(),
            "answer": answer,
        }
        point = PointStruct(id=str(uuid.uuid4()), vector={}, payload=payload)
        self._client.upsert(COLLECTION, points=[point], timeout=qdrant_timeout(SAVE_TIMEOUT_S))

    def recent(self, session_id: str, video_id: str | None, limit: int) -> list[HistoryItem]:
        """This visitor's questions, newest first."""
        records, _ = self._client.scroll(
            COLLECTION,
            scroll_filter=_filter(session_id, video_id),
            limit=limit,
            order_by=OrderBy(key="created_at", direction=Direction.DESC),
            with_payload=True,
        )
        items = []
        for record in records:
            payload = record.payload or {}
            items.append(
                HistoryItem(
                    id=str(record.id),
                    video_id=payload["video_id"],
                    question=payload["question"],
                    created_at=payload["created_at"],
                    answer=payload["answer"],
                )
            )
        return items

    def clear(self, session_id: str) -> None:
        self._client.delete(COLLECTION, points_selector=FilterSelector(filter=_filter(session_id)))
