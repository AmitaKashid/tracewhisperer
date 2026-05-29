from __future__ import annotations

import logging
from typing import Any, TypedDict

from tracewhisperer.agents.router import RouterAgent
from tracewhisperer.agents.specialists import SpecialistAgent, build_specialists
from tracewhisperer.agents.summarizer import GroundedSummariser
from tracewhisperer.config import Settings
from tracewhisperer.domain.enums import FailureCategory
from tracewhisperer.domain.models import DiagnosisReport, RouterDecision, SpecialistFinding, TraceRun
from tracewhisperer.storage.sqlite import SQLiteTraceStore

logger = logging.getLogger(__name__)


class DiagnosisState(TypedDict, total=False):
    run_id: str
    question: str
    trace_run: TraceRun
    router_decision: RouterDecision
    findings: list[SpecialistFinding]
    report: DiagnosisReport


class TraceWhispererGraph:
    """Multi-agent diagnosis workflow.

    The implementation exposes the same conceptual stages used in LangGraph:
    route -> specialist inspection -> grounded summarisation. When LangGraph is
    installed, `build_langgraph()` can produce a graph object for deployment;
    the deterministic `invoke()` path is kept for tests and offline execution.
    """

    def __init__(self, store: SQLiteTraceStore, retriever: Any, settings: Settings):
        self.store = store
        self.retriever = retriever
        self.settings = settings
        self.router = RouterAgent()
        self.specialists: dict[FailureCategory, SpecialistAgent] = build_specialists(retriever, settings)
        self.summariser = GroundedSummariser()

    def invoke(self, question: str, run_id: str) -> DiagnosisReport:
        trace_run = self.store.get_run(run_id)
        router_decision = self.router.decide(question, trace_run)
        primary_specialist = self.specialists.get(router_decision.category, self.specialists[FailureCategory.UNKNOWN])
        findings = [primary_specialist.inspect(question, trace_run)]

        # Add a secondary view when the route is ambiguous but the trace contains
        # evidence from another common failure mode. This mirrors practical root
        # cause analysis: most bad LLM runs are a mixture, not a single label.
        if router_decision.confidence < self.settings.router_confidence_threshold:
            secondary_category = self._secondary_category(router_decision.category)
            if secondary_category != router_decision.category:
                findings.append(self.specialists[secondary_category].inspect(question, trace_run))

        return self.summariser.compose(run_id, question, router_decision, findings)

    @staticmethod
    def _secondary_category(current: FailureCategory) -> FailureCategory:
        order = [
            FailureCategory.RETRIEVAL_ERROR,
            FailureCategory.HALLUCINATION,
            FailureCategory.LATENCY_REGRESSION,
            FailureCategory.COST_SPIKE,
            FailureCategory.TOOL_FAILURE,
            FailureCategory.EVALUATION_MISMATCH,
        ]
        return next((category for category in order if category != current), FailureCategory.UNKNOWN)

    def build_langgraph(self):  # pragma: no cover - optional dependency path
        try:
            from langgraph.graph import END, StateGraph
        except ImportError as exc:
            raise RuntimeError("langgraph is not installed") from exc

        def load_trace(state: DiagnosisState) -> DiagnosisState:
            state["trace_run"] = self.store.get_run(state["run_id"])
            return state

        def route(state: DiagnosisState) -> DiagnosisState:
            state["router_decision"] = self.router.decide(state["question"], state["trace_run"])
            return state

        def inspect(state: DiagnosisState) -> DiagnosisState:
            decision = state["router_decision"]
            specialist = self.specialists.get(decision.category, self.specialists[FailureCategory.UNKNOWN])
            state["findings"] = [specialist.inspect(state["question"], state["trace_run"])]
            return state

        def summarise(state: DiagnosisState) -> DiagnosisState:
            state["report"] = self.summariser.compose(
                state["run_id"], state["question"], state["router_decision"], state["findings"]
            )
            return state

        graph = StateGraph(DiagnosisState)
        graph.add_node("load_trace", load_trace)
        graph.add_node("router", route)
        graph.add_node("specialist", inspect)
        graph.add_node("summariser", summarise)
        graph.set_entry_point("load_trace")
        graph.add_edge("load_trace", "router")
        graph.add_edge("router", "specialist")
        graph.add_edge("specialist", "summariser")
        graph.add_edge("summariser", END)
        return graph.compile()
