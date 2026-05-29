from __future__ import annotations

from dataclasses import dataclass

from tracewhisperer.domain.enums import FailureCategory, TraceEventType
from tracewhisperer.domain.models import RouterDecision, TraceRun


@dataclass(frozen=True)
class CategoryRule:
    category: FailureCategory
    keywords: tuple[str, ...]
    trace_signals: tuple[str, ...]


class RouterAgent:
    """Classifies the debugging question into a failure investigation route."""

    RULES: tuple[CategoryRule, ...] = (
        CategoryRule(
            FailureCategory.COST_SPIKE,
            ("cost", "expensive", "token", "billing", "price", "spike", "budget"),
            ("cost_usd", "prompt_tokens", "completion_tokens"),
        ),
        CategoryRule(
            FailureCategory.RETRIEVAL_ERROR,
            ("retrieval", "retrieved", "chunk", "rag", "context", "wrong document", "missing source"),
            ("retrieval_chunk", "retrieval_query", "score"),
        ),
        CategoryRule(
            FailureCategory.HALLUCINATION,
            ("hallucination", "hallucinated", "unsupported", "fabricated", "grounded", "groundedness", "citation", "made up"),
            ("groundedness", "unsupported_claim", "model_output"),
        ),
        CategoryRule(
            FailureCategory.LATENCY_REGRESSION,
            ("latency", "slow", "ttft", "regression", "timeout", "took", "p95"),
            ("latency_ms", "duration", "timeout"),
        ),
        CategoryRule(
            FailureCategory.TOOL_FAILURE,
            ("tool", "api", "function", "error", "exception", "failed call"),
            ("tool_call", "error", "status"),
        ),
        CategoryRule(
            FailureCategory.EVALUATION_MISMATCH,
            ("evaluation", "judge", "score", "benchmark", "metric", "expected"),
            ("evaluation", "score", "label"),
        ),
    )

    def decide(self, question: str, trace_run: TraceRun) -> RouterDecision:
        lowered = question.lower()
        trace_text = "\n".join(event.searchable_text().lower() for event in trace_run.events)
        scores: dict[FailureCategory, float] = {}
        signals: dict[FailureCategory, list[str]] = {}

        for rule in self.RULES:
            keyword_hits = [keyword for keyword in rule.keywords if keyword in lowered]
            trace_hits = [signal for signal in rule.trace_signals if signal in trace_text]
            score = (len(keyword_hits) * 5.0) + (len(trace_hits) * 0.20)
            if score:
                scores[rule.category] = score
                signals[rule.category] = [*keyword_hits, *trace_hits[:4]]

        if not scores:
            return RouterDecision(
                category=FailureCategory.UNKNOWN,
                confidence=0.2,
                rationale="No strong lexical or trace-level signal matched a specialist route.",
                signals=[],
            )

        category, top_score = max(scores.items(), key=lambda item: item[1])
        total = sum(scores.values())
        confidence = min(0.98, max(0.45, top_score / max(total, 1e-6)))
        if self._trace_has_error(trace_run) and category == FailureCategory.UNKNOWN:
            category = FailureCategory.TOOL_FAILURE
            confidence = max(confidence, 0.6)

        rationale = f"Question and trace signals match the {category.value.replace('_', ' ')} route."
        return RouterDecision(
            category=category,
            confidence=round(confidence, 3),
            rationale=rationale,
            signals=signals.get(category, []),
        )

    @staticmethod
    def _trace_has_error(trace_run: TraceRun) -> bool:
        return any(event.event_type == TraceEventType.ERROR for event in trace_run.events)
