from __future__ import annotations

from collections import defaultdict

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.domain.models import BenchmarkCase, BenchmarkResult


class TraceWhispererEvaluator:
    """Evaluates router accuracy and evidence grounding on replayed runs."""

    def __init__(self, graph: TraceWhispererGraph):
        self.graph = graph

    def evaluate(self, cases: list[BenchmarkCase]) -> BenchmarkResult:
        if not cases:
            return BenchmarkResult(total_cases=0, router_accuracy=0, citation_recall=0, grounded_answer_rate=0, category_breakdown={})
        correct = 0
        citation_recall_values: list[float] = []
        grounded_count = 0
        breakdown: dict[str, dict[str, int | float]] = defaultdict(lambda: {"total": 0, "correct": 0})
        for case in cases:
            report = self.graph.invoke(case.question, case.run_id)
            is_correct = report.category == case.expected_category
            correct += int(is_correct)
            row = breakdown[case.expected_category.value]
            row["total"] = int(row["total"]) + 1
            row["correct"] = int(row["correct"]) + int(is_correct)
            cited = {span.seq for span in report.evidence}
            if case.required_event_seqs:
                recall = len(set(case.required_event_seqs) & cited) / len(set(case.required_event_seqs))
            else:
                recall = 1.0 if report.evidence else 0.0
            citation_recall_values.append(recall)
            grounded_count += int(bool(report.evidence) and all("[" in line for line in report.answer.splitlines() if line.strip().startswith("- [")))
        for value in breakdown.values():
            value["accuracy"] = round(int(value["correct"]) / max(int(value["total"]), 1), 4)
        return BenchmarkResult(
            total_cases=len(cases),
            router_accuracy=round(correct / len(cases), 4),
            citation_recall=round(sum(citation_recall_values) / len(citation_recall_values), 4),
            grounded_answer_rate=round(grounded_count / len(cases), 4),
            category_breakdown=dict(breakdown),
        )
