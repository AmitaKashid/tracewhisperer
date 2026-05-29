from __future__ import annotations

import logging
from typing import Any

from tracewhisperer.domain.models import EvidenceSpan, TraceEvent
from tracewhisperer.retrieval.embeddings import HashingEmbedder

logger = logging.getLogger(__name__)


class QdrantHybridRetriever:
    """Qdrant-backed retrieval adapter.

    The adapter is intentionally isolated so CI can run without a Qdrant server.
    In production, use Qdrant's dense + sparse vector collection and query API;
    this class provides the same `search` contract as the local retriever.
    """

    def __init__(self, url: str, collection: str, api_key: str | None = None, dim: int = 256):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError("qdrant-client is not installed") from exc
        self.client = QdrantClient(url=url, api_key=api_key)
        self.models = models
        self.collection = collection
        self.embedder = HashingEmbedder(dim=dim)
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:  # pragma: no cover - requires Qdrant
        collections = {item.name for item in self.client.get_collections().collections}
        if self.collection in collections:
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": self.models.VectorParams(size=self.dim, distance=self.models.Distance.COSINE)
            },
        )

    def upsert_events(self, events: list[TraceEvent]) -> None:  # pragma: no cover - requires Qdrant
        points: list[Any] = []
        for event in events:
            points.append(
                self.models.PointStruct(
                    id=event.event_id,
                    vector={"dense": self.embedder.embed(event.searchable_text())},
                    payload={
                        "run_id": event.run_id,
                        "seq": event.seq,
                        "event_type": event.event_type.value,
                        "component": event.component,
                        "text": event.searchable_text(),
                    },
                )
            )
        if points:
            self.client.upsert(collection_name=self.collection, points=points)

    def search(self, run_id: str, query: str, limit: int = 8) -> list[EvidenceSpan]:  # pragma: no cover
        query_vector = self.embedder.embed(query)
        results = self.client.search(
            collection_name=self.collection,
            query_vector=("dense", query_vector),
            query_filter=self.models.Filter(
                must=[self.models.FieldCondition(key="run_id", match=self.models.MatchValue(value=run_id))]
            ),
            limit=limit,
            with_payload=True,
        )
        evidence: list[EvidenceSpan] = []
        for result in results:
            payload = result.payload or {}
            evidence.append(
                EvidenceSpan(
                    run_id=str(payload["run_id"]),
                    event_id=str(result.id),
                    seq=int(payload["seq"]),
                    event_type=payload["event_type"],
                    component=str(payload["component"]),
                    text=str(payload["text"]),
                    score=float(result.score),
                    semantic_score=float(result.score),
                    source="qdrant",
                )
            )
        return evidence
