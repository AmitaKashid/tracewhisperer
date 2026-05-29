from __future__ import annotations

from tracewhisperer.domain.enums import FailureCategory
from tracewhisperer.domain.models import DiagnosisReport, EvidenceSpan, RouterDecision, SpecialistFinding


class GroundedSummariser:
    """Composes a natural-language diagnosis using only specialist evidence."""

    def compose(
        self,
        run_id: str,
        question: str,
        router_decision: RouterDecision,
        findings: list[SpecialistFinding],
    ) -> DiagnosisReport:
        unique_evidence = self._dedupe_evidence([e for finding in findings for e in finding.evidence])
        answer = self._answer_text(question, router_decision, findings, unique_evidence)
        warnings: list[str] = []
        if not unique_evidence:
            warnings.append("No trace evidence was retrieved; answer is limited to aggregate metrics.")
        return DiagnosisReport(
            run_id=run_id,
            question=question,
            category=router_decision.category,
            confidence=router_decision.confidence,
            answer=answer,
            findings=findings,
            evidence=unique_evidence,
            warnings=warnings,
        )

    @staticmethod
    def _dedupe_evidence(evidence: list[EvidenceSpan]) -> list[EvidenceSpan]:
        by_event: dict[str, EvidenceSpan] = {}
        for span in sorted(evidence, key=lambda item: item.score, reverse=True):
            by_event.setdefault(span.event_id, span)
        return sorted(by_event.values(), key=lambda item: item.seq)

    def _answer_text(
        self,
        question: str,
        router_decision: RouterDecision,
        findings: list[SpecialistFinding],
        evidence: list[EvidenceSpan],
    ) -> str:
        main = findings[0] if findings else None
        lines = [
            f"The run most likely failed due to **{router_decision.category.value.replace('_', ' ')}**.",
            f"Router confidence: **{router_decision.confidence:.2f}**. {router_decision.rationale}",
        ]
        if main:
            lines.append(f"\n**Primary finding:** {main.title} ({main.severity.value}).")
            lines.append(main.explanation)
            if main.metrics:
                metrics = ", ".join(f"{k}={v}" for k, v in main.metrics.items())
                lines.append(f"Observed metrics: {metrics}.")
        if evidence:
            lines.append("\n**Grounding evidence:**")
            for span in evidence[:6]:
                lines.append(f"- {span.citation()} “{span.quote()}”")
        if main and main.suggested_next_steps:
            lines.append("\n**Recommended next steps:**")
            for step in main.suggested_next_steps[:3]:
                lines.append(f"- {step}")
        if router_decision.category == FailureCategory.UNKNOWN:
            lines.append("\nAsk a narrower follow-up such as: 'Was this a retrieval problem?' or 'Why did latency increase?'.")
        return "\n".join(lines)
