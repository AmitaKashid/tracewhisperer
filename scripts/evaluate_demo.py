from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.config import get_settings
from tracewhisperer.domain.models import BenchmarkCase
from tracewhisperer.evaluation.evaluator import TraceWhispererEvaluator
from tracewhisperer.retrieval.factory import build_retriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TraceWhisperer on benchmark cases")
    parser.add_argument("--db", type=Path, default=Path(".tracewhisperer/tracewhisperer.sqlite3"))
    parser.add_argument("--cases", type=Path, default=Path(".tracewhisperer/benchmark_cases.jsonl"))
    args = parser.parse_args()

    settings = get_settings()
    store = SQLiteTraceStore(args.db)
    graph = TraceWhispererGraph(store, build_retriever(settings, store), settings)
    cases = [BenchmarkCase.model_validate_json(line) for line in args.cases.read_text().splitlines() if line.strip()]
    result = TraceWhispererEvaluator(graph).evaluate(cases)
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
