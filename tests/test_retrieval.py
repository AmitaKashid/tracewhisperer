from __future__ import annotations

from tracewhisperer.retrieval.embeddings import HashingEmbedder, cosine_similarity
from tracewhisperer.retrieval.local import LocalHybridRetriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def test_embedding_is_deterministic() -> None:
    embedder = HashingEmbedder(dim=32)
    assert embedder.embed("retrieval latency") == embedder.embed("retrieval latency")


def test_cosine_similarity_self_is_positive() -> None:
    embedder = HashingEmbedder(dim=32)
    vector = embedder.embed("cost spike token usage")
    assert cosine_similarity(vector, vector) > 0.99


def test_local_hybrid_retriever_finds_latency_event(store: SQLiteTraceStore) -> None:
    hits = LocalHybridRetriever(store).search("demo-latency-004", "latency TTFT slow", limit=4)
    assert hits
    assert any("ttft" in hit.text.lower() or "latency" in hit.text.lower() for hit in hits)


def test_local_hybrid_retriever_returns_citations(store: SQLiteTraceStore) -> None:
    hit = LocalHybridRetriever(store).search("demo-hallucination-003", "unsupported claim", limit=1)[0]
    assert hit.citation().startswith("[")
