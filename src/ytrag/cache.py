"""Semantic cache: reuse the answer to the same, or nearly the same, question about a video.

Only line numbers and their text are stored, never times. Code works the times out again on every
hit, from the transcript stored now.
"""

import json
import uuid
from dataclasses import asdict, dataclass
from typing import Literal

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from ytrag.answer import Answer, not_covered, wrong_script
from ytrag.clients import EMBED_DIM
from ytrag.guard import may_share_answer, normalize_question
from ytrag.models import Line
from ytrag.retrieval import RerankedBy
from ytrag.store import (
    QDRANT_WRITE_TIMEOUT_S,
    SAVE_TIMEOUT_S,
    ChunkStore,
    ensure_indexes,
    qdrant_timeout,
)
from ytrag.text import Language
from ytrag.timestamps import resolve_moments

COLLECTION = "ytrag_cache"
CACHE_THRESHOLD = 0.93
# The guard may reject the nearest question while the next one is a true match.
SIMILAR_CANDIDATES = 5
POINT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "ytrag/cache")

CacheStatus = Literal["exact", "semantic", "miss"]


@dataclass(frozen=True)
class CacheKey:
    """Everything that must be equal before a stored answer may be reused."""

    video_id: str
    language: Language  # of the answer
    index_version: int
    prompt_version: int
    # Indexing a video again with another caption track gives the line numbers a new meaning.
    caption_language: str


KEY_INDEXES = {
    "video_id": PayloadSchemaType.KEYWORD,
    "language": PayloadSchemaType.KEYWORD,
    "index_version": PayloadSchemaType.INTEGER,
    "prompt_version": PayloadSchemaType.INTEGER,
    "caption_language": PayloadSchemaType.KEYWORD,
}


@dataclass(frozen=True)
class Lookup:
    status: CacheStatus
    # 1.0 for an exact hit. For a miss, the nearest question's similarity, or None if there is none.
    similarity: float | None
    answer: Answer | None  # None only for a miss


def _point_id(key: CacheKey, question: str) -> str:
    """The same for the same key and normalized question, so an exact match is a lookup by ID."""
    name = json.dumps([asdict(key), normalize_question(question)], sort_keys=True)
    return str(uuid.uuid5(POINT_NAMESPACE, name))


def _video_filter(video_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))])


def _key_filter(key: CacheKey) -> Filter:
    return Filter(
        must=[
            FieldCondition(key=name, match=MatchValue(value=value))
            for name, value in asdict(key).items()
        ]
    )


class AnswerCache:
    def __init__(self, client: QdrantClient, store: ChunkStore) -> None:
        self._client = client
        self._store = store

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                timeout=QDRANT_WRITE_TIMEOUT_S,
            )
        ensure_indexes(self._client, COLLECTION, KEY_INDEXES)

    def count(self, video_id: str) -> int:
        return self._client.count(COLLECTION, count_filter=_video_filter(video_id)).count

    def delete_video(self, video_id: str) -> None:
        self._client.delete(
            COLLECTION,
            points_selector=FilterSelector(filter=_video_filter(video_id)),
            timeout=QDRANT_WRITE_TIMEOUT_S,
        )

    def find_exact(self, key: CacheKey, question: str) -> Lookup | None:
        """Needs no question vector, so it can run before the question is embedded."""
        records = self._client.retrieve(
            COLLECTION, ids=[_point_id(key, question)], timeout=qdrant_timeout()
        )
        answer = self._answer(key, records[0].payload or {}) if records else None
        return Lookup("exact", 1.0, answer) if answer is not None else None

    def find_similar(self, key: CacheKey, question: str, question_vector: list[float]) -> Lookup:
        """A semantic hit or a miss."""
        points = self._client.query_points(
            COLLECTION,
            query=question_vector,
            query_filter=_key_filter(key),
            limit=SIMILAR_CANDIDATES,
            with_payload=True,
            timeout=qdrant_timeout(),
        ).points
        for point in points:
            if point.score < CACHE_THRESHOLD:
                break
            payload = point.payload or {}
            if not may_share_answer(question, str(payload["question"])):
                continue
            answer = self._answer(key, payload)
            if answer is not None:
                return Lookup("semantic", point.score, answer)
        return Lookup("miss", points[0].score if points else None, None)

    def _answer(self, key: CacheKey, payload: dict) -> Answer | None:
        """The stored answer with fresh times, or None if a cited line is no longer stored.

        Also None for an answer stored without the text of its lines, so it is made again.
        """
        if not payload["covered"]:
            return not_covered(key.language)
        cited, main_line = payload["evidence_lines"], payload["main_line"]
        texts = payload.get("evidence_texts")
        if texts is None:
            return None
        times = self._store.line_times(key.video_id, (key.index_version, key.caption_language))
        lines: dict[int, Line] = {}
        for idx, text in zip(cited, texts, strict=True):
            span = times.get(idx)
            if span is None:
                return None
            lines[idx] = Line(idx, *span, text)
        start_line = payload.get("start_line")  # absent from answers stored before it existed
        moment, also_at = resolve_moments(cited, main_line, lines, start_line)
        return Answer(
            covered=True,
            summary=payload["summary"],
            language=key.language,
            moment=moment,
            evidence=tuple(lines[idx] for idx in cited),
            main_line=main_line,
            also_at=also_at,
            start_line=start_line,
        )

    def save(
        self,
        key: CacheKey,
        question: str,
        question_vector: list[float],
        answer: Answer,
        reranked_by: RerankedBy,
    ) -> bool:
        """Store an answer. Returns False, storing nothing, if it is not good enough to repeat."""
        if reranked_by != "jina" or answer.unproven:
            return False
        if answer.covered and wrong_script(answer.summary, key.language):
            return False
        payload = {
            **asdict(key),
            "question": question,
            "covered": answer.covered,
            "summary": answer.summary,
            "evidence_lines": [line.idx for line in answer.evidence],
            "evidence_texts": [line.text for line in answer.evidence],
            "main_line": answer.main_line,
            "start_line": answer.start_line,
        }
        point = PointStruct(id=_point_id(key, question), vector=question_vector, payload=payload)
        self._client.upsert(COLLECTION, points=[point], timeout=qdrant_timeout(SAVE_TIMEOUT_S))
        return True
