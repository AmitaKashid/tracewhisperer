from __future__ import annotations

from tracewhisperer.config import Settings
from tracewhisperer.retrieval.local import LocalHybridRetriever
from tracewhisperer.retrieval.qdrant_retriever import QdrantHybridRetriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def build_retriever(settings: Settings, store: SQLiteTraceStore):
    if settings.retriever == "qdrant":
        return QdrantHybridRetriever(
            url=settings.qdrant_url,
            collection=settings.qdrant_collection,
            api_key=settings.qdrant_api_key,
            dim=settings.local_embedding_dim,
        )
    return LocalHybridRetriever(store=store)
