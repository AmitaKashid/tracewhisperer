from __future__ import annotations

from tracewhisperer.agents.router import RouterAgent
from tracewhisperer.agents.specialists import (
    CostSpikeSpecialist,
    HallucinationSpecialist,
    LatencyRegressionSpecialist,
    RetrievalErrorSpecialist,
    ToolFailureSpecialist,
)
from tracewhisperer.config import Settings
from tracewhisperer.domain.enums import FailureCategory
from tracewhisperer.retrieval.local import LocalHybridRetriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def test_router_detects_cost(store: SQLiteTraceStore) -> None:
    decision = RouterAgent().decide("Why was cost so high?", store.get_run("demo-cost-001"))
    assert decision.category == FailureCategory.COST_SPIKE


def test_router_detects_retrieval(store: SQLiteTraceStore) -> None:
    decision = RouterAgent().decide("Was this a retrieval problem?", store.get_run("demo-retrieval-002"))
    assert decision.category == FailureCategory.RETRIEVAL_ERROR


def test_router_detects_hallucination(store: SQLiteTraceStore) -> None:
    decision = RouterAgent().decide("Why is this hallucinated?", store.get_run("demo-hallucination-003"))
    assert decision.category == FailureCategory.HALLUCINATION


def test_cost_specialist_metrics(store: SQLiteTraceStore, settings: Settings) -> None:
    finding = CostSpikeSpecialist(LocalHybridRetriever(store), settings).inspect("cost?", store.get_run("demo-cost-001"))
    assert finding.metrics["total_cost_usd"] > 0
    assert finding.evidence


def test_retrieval_specialist_metrics(store: SQLiteTraceStore, settings: Settings) -> None:
    finding = RetrievalErrorSpecialist(LocalHybridRetriever(store), settings).inspect("retrieval?", store.get_run("demo-retrieval-002"))
    assert finding.metrics["low_score_chunks"] >= 1


def test_hallucination_specialist_metrics(store: SQLiteTraceStore, settings: Settings) -> None:
    finding = HallucinationSpecialist(LocalHybridRetriever(store), settings).inspect("hallucination?", store.get_run("demo-hallucination-003"))
    assert finding.metrics["unsupported_signals"] >= 1


def test_latency_specialist_metrics(store: SQLiteTraceStore, settings: Settings) -> None:
    finding = LatencyRegressionSpecialist(LocalHybridRetriever(store), settings).inspect("slow?", store.get_run("demo-latency-004"))
    assert finding.metrics["max_latency_ms"] >= 5200


def test_tool_specialist_metrics(store: SQLiteTraceStore, settings: Settings) -> None:
    finding = ToolFailureSpecialist(LocalHybridRetriever(store), settings).inspect("tool?", store.get_run("demo-tool-005"))
    assert finding.metrics["error_signals"] >= 1
