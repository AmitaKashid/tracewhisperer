from __future__ import annotations

from collections import defaultdict
from statistics import median
from typing import Protocol

from tracewhisperer.config import Settings
from tracewhisperer.domain.enums import FailureCategory, Severity, TraceEventType
from tracewhisperer.domain.models import EvidenceSpan, SpecialistFinding, TraceEvent, TraceRun


class Retriever(Protocol):
    def search(self, run_id: str, query: str, limit: int = 8) -> list[EvidenceSpan]: ...


class SpecialistAgent(Protocol):
    category: FailureCategory

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding: ...


class BaseSpecialist:
    category: FailureCategory = FailureCategory.UNKNOWN

    def __init__(self, retriever: Retriever, settings: Settings):
        self.retriever = retriever
        self.settings = settings

    def evidence(self, run_id: str, query: str, limit: int | None = None) -> list[EvidenceSpan]:
        return self.retriever.search(run_id, query, limit=limit or self.settings.max_evidence_spans)

    @staticmethod
    def _severity(score: float) -> Severity:
        if score >= 0.85:
            return Severity.CRITICAL
        if score >= 0.65:
            return Severity.HIGH
        if score >= 0.35:
            return Severity.MEDIUM
        return Severity.LOW


class CostSpikeSpecialist(BaseSpecialist):
    category = FailureCategory.COST_SPIKE

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        costs: dict[str, float] = defaultdict(float)
        tokens: dict[str, int] = defaultdict(int)
        total_cost = 0.0
        for event in trace_run.events:
            key = event.payload.get("model") or event.component
            if event.cost_usd:
                costs[str(key)] += event.cost_usd
                total_cost += event.cost_usd
            tokens[str(key)] += int(event.prompt_tokens or 0) + int(event.completion_tokens or 0)

        sorted_costs = sorted(costs.items(), key=lambda item: item[1], reverse=True)
        top_component = sorted_costs[0][0] if sorted_costs else "unknown"
        top_cost = sorted_costs[0][1] if sorted_costs else 0.0
        threshold = float(trace_run.metadata.get("expected_cost_usd", self.settings.default_cost_spike_threshold_usd))
        ratio = total_cost / max(threshold, 1e-9)
        evidence = self.evidence(trace_run.run_id, f"cost token expensive {question}")
        explanation = (
            f"Total observed cost was ${total_cost:.4f}. The largest contributor was "
            f"{top_component} at ${top_cost:.4f}. Expected budget was ${threshold:.4f}."
        )
        return SpecialistFinding(
            category=self.category,
            title="Cost concentration detected in model/tool usage",
            severity=self._severity(min(ratio / 2, 1.0)),
            explanation=explanation,
            evidence=evidence,
            metrics={"total_cost_usd": round(total_cost, 6), "expected_cost_usd": threshold, "cost_ratio": round(ratio, 3)},
            suggested_next_steps=[
                "Inspect prompts with unusually high prompt_tokens or repeated retrieval context.",
                "Add a budget guardrail before expensive model calls.",
                "Cache stable tool outputs and reused retrieved chunks.",
            ],
        )


class RetrievalErrorSpecialist(BaseSpecialist):
    category = FailureCategory.RETRIEVAL_ERROR

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        retrieval_events = [
            event for event in trace_run.events if event.event_type in {TraceEventType.RETRIEVAL_QUERY, TraceEventType.RETRIEVAL_CHUNK}
        ]
        low_score = []
        empty_hits = []
        for event in retrieval_events:
            score = event.payload.get("score")
            if score is not None and float(score) < 0.45:
                low_score.append(event)
            if event.payload.get("num_results") == 0 or "no results" in event.text.lower():
                empty_hits.append(event)
        evidence = self.evidence(trace_run.run_id, f"retrieval chunk score context wrong missing {question}")
        severity_score = min(1.0, (len(low_score) + len(empty_hits) * 2) / max(len(retrieval_events), 1))
        explanation = (
            f"Found {len(retrieval_events)} retrieval-related events, with {len(low_score)} low-score chunks "
            f"and {len(empty_hits)} empty retrieval responses."
        )
        return SpecialistFinding(
            category=self.category,
            title="Retrieval evidence suggests context quality issue",
            severity=self._severity(severity_score),
            explanation=explanation,
            evidence=evidence,
            metrics={
                "retrieval_events": len(retrieval_events),
                "low_score_chunks": len(low_score),
                "empty_retrievals": len(empty_hits),
            },
            suggested_next_steps=[
                "Compare the retrieved chunk titles with the user query intent.",
                "Raise hybrid-search lexical weight for entity-heavy questions.",
                "Add retrieval evaluation cases for query rewriting and chunk attribution.",
            ],
        )


class HallucinationSpecialist(BaseSpecialist):
    category = FailureCategory.HALLUCINATION

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        output_events = [event for event in trace_run.events if event.event_type == TraceEventType.MODEL_OUTPUT]
        eval_events = [event for event in trace_run.events if event.event_type == TraceEventType.EVALUATION]
        unsupported = [
            event for event in [*output_events, *eval_events]
            if "unsupported" in event.searchable_text().lower()
            or "hallucination" in event.searchable_text().lower()
            or event.payload.get("groundedness") in {"low", "fail", 1, 2}
        ]
        evidence = self.evidence(trace_run.run_id, f"hallucination unsupported groundedness citation output {question}")
        severity_score = min(1.0, len(unsupported) / max(len(output_events) + len(eval_events), 1) + 0.35)
        explanation = (
            f"The trace contains {len(unsupported)} unsupported-output or groundedness-failure signals "
            f"across {len(output_events)} model outputs and {len(eval_events)} evaluation events."
        )
        return SpecialistFinding(
            category=self.category,
            title="Grounding failure or unsupported claim detected",
            severity=self._severity(severity_score if unsupported else 0.25),
            explanation=explanation,
            evidence=evidence,
            metrics={"model_outputs": len(output_events), "evaluation_events": len(eval_events), "unsupported_signals": len(unsupported)},
            suggested_next_steps=[
                "Force answer generation to cite retrieved event ids before finalising.",
                "Fail closed when retrieved evidence is below the groundedness threshold.",
                "Add an evaluator that checks whether every factual claim maps to a retrieved span.",
            ],
        )


class LatencyRegressionSpecialist(BaseSpecialist):
    category = FailureCategory.LATENCY_REGRESSION

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        latency_events = [event for event in trace_run.events if event.latency_ms is not None]
        latencies = [float(event.latency_ms or 0) for event in latency_events]
        threshold = float(trace_run.metadata.get("expected_latency_ms", self.settings.default_latency_regression_threshold_ms))
        slow_events = [event for event in latency_events if float(event.latency_ms or 0) > threshold]
        max_event = max(latency_events, key=lambda event: float(event.latency_ms or 0), default=None)
        median_latency = median(latencies) if latencies else 0.0
        max_latency = float(max_event.latency_ms) if max_event and max_event.latency_ms is not None else 0.0
        evidence = self.evidence(trace_run.run_id, f"latency slow ttft timeout duration regression {question}")
        ratio = max_latency / max(threshold, 1e-9)
        explanation = (
            f"Observed {len(slow_events)} events above the {threshold:.0f} ms threshold. "
            f"Median latency was {median_latency:.0f} ms and the worst event was {max_latency:.0f} ms."
        )
        return SpecialistFinding(
            category=self.category,
            title="Latency regression concentrated in slow pipeline stage",
            severity=self._severity(min(ratio / 2, 1.0)),
            explanation=explanation,
            evidence=evidence,
            metrics={"median_latency_ms": round(median_latency, 3), "max_latency_ms": round(max_latency, 3), "slow_events": len(slow_events)},
            suggested_next_steps=[
                "Split TTFT, retrieval, tool, and generation timing in the trace schema.",
                "Add timeout budgets per stage instead of a single end-to-end timeout.",
                "Cache embeddings and tool calls that appear in repeated failed runs.",
            ],
        )


class ToolFailureSpecialist(BaseSpecialist):
    category = FailureCategory.TOOL_FAILURE

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        tool_events = [event for event in trace_run.events if event.event_type == TraceEventType.TOOL_CALL]
        errors = [
            event for event in trace_run.events
            if event.event_type == TraceEventType.ERROR
            or event.payload.get("status") in {"error", "failed", "timeout"}
            or "exception" in event.searchable_text().lower()
        ]
        evidence = self.evidence(trace_run.run_id, f"tool call api exception failed timeout error {question}")
        explanation = f"Found {len(errors)} tool or API failure signals across {len(tool_events)} tool calls."
        severity = self._severity(min(1.0, len(errors) / max(len(tool_events), 1) + (0.3 if errors else 0)))
        return SpecialistFinding(
            category=self.category,
            title="Tool execution failure affected the run",
            severity=severity,
            explanation=explanation,
            evidence=evidence,
            metrics={"tool_calls": len(tool_events), "error_signals": len(errors)},
            suggested_next_steps=[
                "Add idempotent retries for transient tool failures.",
                "Surface tool error payloads to the summariser instead of hiding them in logs.",
                "Separate user-facing fallback messages from internal exception traces.",
            ],
        )


class EvaluationMismatchSpecialist(BaseSpecialist):
    category = FailureCategory.EVALUATION_MISMATCH

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        eval_events = [event for event in trace_run.events if event.event_type == TraceEventType.EVALUATION]
        mismatches = [
            event for event in eval_events
            if str(event.payload.get("expected", "")).lower() != str(event.payload.get("actual", event.payload.get("predicted", ""))).lower()
            and ("expected" in event.payload or "actual" in event.payload or "predicted" in event.payload)
        ]
        evidence = self.evidence(trace_run.run_id, f"evaluation judge score expected actual mismatch benchmark {question}")
        explanation = f"Found {len(mismatches)} evaluator expectation mismatches across {len(eval_events)} evaluation events."
        return SpecialistFinding(
            category=self.category,
            title="Evaluation signal does not match expected outcome",
            severity=self._severity(min(1.0, len(mismatches) / max(len(eval_events), 1) + (0.2 if mismatches else 0))),
            explanation=explanation,
            evidence=evidence,
            metrics={"evaluation_events": len(eval_events), "mismatches": len(mismatches)},
            suggested_next_steps=[
                "Inspect evaluator prompt and rubric version for this run.",
                "Store expected labels, predicted labels, and judge rationale as separate trace fields.",
                "Replay the run with a frozen evaluator model before changing pipeline logic.",
            ],
        )


class UnknownFailureSpecialist(BaseSpecialist):
    category = FailureCategory.UNKNOWN

    def inspect(self, question: str, trace_run: TraceRun) -> SpecialistFinding:
        evidence = self.evidence(trace_run.run_id, question)
        return SpecialistFinding(
            category=self.category,
            title="No single dominant failure category detected",
            severity=Severity.LOW,
            explanation="The question does not strongly map to cost, retrieval, hallucination, latency, tool, or evaluation specialists.",
            evidence=evidence,
            metrics={"events_examined": len(trace_run.events)},
            suggested_next_steps=["Ask about a concrete symptom such as cost, retrieval, hallucination, latency, tool errors, or evaluation mismatch."],
        )


def build_specialists(retriever: Retriever, settings: Settings) -> dict[FailureCategory, SpecialistAgent]:
    specialists: list[SpecialistAgent] = [
        CostSpikeSpecialist(retriever, settings),
        RetrievalErrorSpecialist(retriever, settings),
        HallucinationSpecialist(retriever, settings),
        LatencyRegressionSpecialist(retriever, settings),
        ToolFailureSpecialist(retriever, settings),
        EvaluationMismatchSpecialist(retriever, settings),
        UnknownFailureSpecialist(retriever, settings),
    ]
    return {specialist.category: specialist for specialist in specialists}
