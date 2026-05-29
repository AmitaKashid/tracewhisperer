from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from tracewhisperer.domain.models import EvidenceSpan, TraceEvent
from tracewhisperer.retrieval.embeddings import HashingEmbedder, cosine_similarity, tokenize
from tracewhisperer.storage.sqlite import SQLiteTraceStore


@dataclass(frozen=True)
class IndexedEvent:
    event: TraceEvent
    tokens: Counter[str]
    vector: list[float]


class LocalHybridRetriever:
    """Hybrid keyword + semantic retrieval over trace events.

    The local implementation combines BM25-style lexical scoring with a hashing
    vector similarity score. Qdrant can replace it in production without
    changing the agent layer.
    """

    def __init__(self, store: SQLiteTraceStore, embedder: HashingEmbedder | None = None):
        self.store = store
        self.embedder = embedder or HashingEmbedder()

    def search(self, run_id: str, query: str, limit: int = 8) -> list[EvidenceSpan]:
        events = self.store.events_for_run(run_id)
        if not events:
            return []
        indexed = [IndexedEvent(e, Counter(tokenize(e.searchable_text())), self.embedder.embed(e.searchable_text())) for e in events]
        doc_freq: dict[str, int] = defaultdict(int)
        for item in indexed:
            for token in item.tokens:
                doc_freq[token] += 1
        query_tokens = tokenize(query)
        query_vector = self.embedder.embed(query)
        total_docs = len(indexed)
        avg_doc_len = sum(sum(item.tokens.values()) for item in indexed) / max(total_docs, 1)

        scored: list[EvidenceSpan] = []
        for item in indexed:
            keyword_score = self._bm25(item.tokens, query_tokens, doc_freq, total_docs, avg_doc_len)
            semantic_score = cosine_similarity(query_vector, item.vector)
            score = (0.62 * keyword_score) + (0.38 * max(semantic_score, 0.0))
            if score <= 0 and not self._matches_obvious_filter(item.event, query):
                continue
            scored.append(
                EvidenceSpan(
                    run_id=item.event.run_id,
                    event_id=item.event.event_id,
                    seq=item.event.seq,
                    event_type=item.event.event_type,
                    component=item.event.component,
                    text=item.event.searchable_text(),
                    score=round(score, 6),
                    keyword_score=round(keyword_score, 6),
                    semantic_score=round(semantic_score, 6),
                    source="local-hybrid",
                )
            )
        scored.sort(key=lambda evidence: (evidence.score, evidence.seq), reverse=True)
        return scored[:limit]

    @staticmethod
    def _bm25(
        doc_tokens: Counter[str],
        query_tokens: list[str],
        doc_freq: dict[str, int],
        total_docs: int,
        avg_doc_len: float,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        score = 0.0
        doc_len = sum(doc_tokens.values())
        for token in query_tokens:
            frequency = doc_tokens.get(token, 0)
            if frequency == 0:
                continue
            idf = math.log(1 + ((total_docs - doc_freq.get(token, 0) + 0.5) / (doc_freq.get(token, 0) + 0.5)))
            denominator = frequency + k1 * (1 - b + b * (doc_len / max(avg_doc_len, 1)))
            score += idf * ((frequency * (k1 + 1)) / max(denominator, 1e-9))
        return score

    @staticmethod
    def _matches_obvious_filter(event: TraceEvent, query: str) -> bool:
        lowered = query.lower()
        return (
            ("latency" in lowered and event.latency_ms is not None)
            or ("cost" in lowered and event.cost_usd is not None)
            or ("retrieval" in lowered and "retrieval" in event.event_type.value)
            or ("tool" in lowered and event.event_type.value == "tool_call")
        )
