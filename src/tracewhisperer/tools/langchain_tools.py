from __future__ import annotations

from typing import Any, Callable

from tracewhisperer.domain.models import EvidenceSpan
from tracewhisperer.storage.sqlite import SQLiteTraceStore

try:  # pragma: no cover - optional dependency import itself is trivial
    from langchain_core.tools import tool
except ImportError:  # pragma: no cover
    def tool(func: Callable[..., Any]) -> Callable[..., Any]:
        func.name = func.__name__
        func.description = func.__doc__ or ""
        return func


class TraceToolKit:
    """LangChain-compatible tool wrapper around trace storage and retrieval."""

    def __init__(self, store: SQLiteTraceStore, retriever: Any):
        self.store = store
        self.retriever = retriever

    def tools(self) -> list[Callable[..., Any]]:
        store = self.store
        retriever = self.retriever

        @tool
        def search_trace(run_id: str, query: str, limit: int = 6) -> list[dict[str, Any]]:
            """Search trace events and return grounded evidence spans."""
            evidence: list[EvidenceSpan] = retriever.search(run_id, query, limit=limit)
            return [span.model_dump() for span in evidence]

        @tool
        def get_event(run_id: str, seq: int) -> dict[str, Any]:
            """Fetch one trace event by run id and sequence number."""
            for event in store.events_for_run(run_id):
                if event.seq == seq:
                    return event.model_dump(mode="json")
            raise KeyError(f"event seq={seq} not found in run_id={run_id}")

        @tool
        def aggregate_latency(run_id: str) -> dict[str, Any]:
            """Aggregate latency observations by trace component."""
            values: dict[str, list[float]] = {}
            for event in store.events_for_run(run_id):
                if event.latency_ms is not None:
                    values.setdefault(event.component, []).append(float(event.latency_ms))
            return {
                component: {"count": len(items), "max_ms": max(items), "avg_ms": sum(items) / len(items)}
                for component, items in values.items()
            }

        @tool
        def aggregate_cost(run_id: str) -> dict[str, float]:
            """Aggregate model and tool cost observations by component."""
            costs: dict[str, float] = {}
            for event in store.events_for_run(run_id):
                if event.cost_usd is not None:
                    costs[event.component] = costs.get(event.component, 0.0) + float(event.cost_usd)
            return costs

        return [search_trace, get_event, aggregate_latency, aggregate_cost]
