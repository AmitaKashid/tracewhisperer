from __future__ import annotations

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.domain.enums import FailureCategory
from tracewhisperer.evaluation.evaluator import TraceWhispererEvaluator
from tracewhisperer.ingestion.demo_data import build_demo_runs
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def test_graph_returns_grounded_report(graph: TraceWhispererGraph) -> None:
    report = graph.invoke("Why did the judge call this hallucinated?", "demo-hallucination-003")
    assert report.category == FailureCategory.HALLUCINATION
    assert report.evidence
    assert "Grounding evidence" in report.answer


def test_graph_handles_latency_question(graph: TraceWhispererGraph) -> None:
    report = graph.invoke("Why was latency slow?", "demo-latency-004")
    assert report.category == FailureCategory.LATENCY_REGRESSION
    assert any(span.seq == 4 for span in report.evidence)


def test_evaluator_computes_metrics(graph: TraceWhispererGraph) -> None:
    _runs, cases = build_demo_runs(12)
    result = TraceWhispererEvaluator(graph).evaluate(cases)
    assert result.total_cases == 12
    assert result.router_accuracy >= 0.9
    assert result.citation_recall > 0


def test_graph_unknown_question_has_safe_answer(graph: TraceWhispererGraph) -> None:
    report = graph.invoke("What happened here?", "demo-cost-001")
    assert report.answer
    assert report.category in set(FailureCategory)


def test_missing_run_raises_keyerror(graph: TraceWhispererGraph) -> None:
    try:
        graph.invoke("Why?", "missing")
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected KeyError")
