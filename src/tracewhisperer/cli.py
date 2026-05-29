from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.config import get_settings
from tracewhisperer.ingestion.parser import load_trace_file
from tracewhisperer.retrieval.factory import build_retriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def main() -> None:
    parser = argparse.ArgumentParser(description="TraceWhisperer command line interface")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest trace JSON or JSONL")
    ingest.add_argument("path", type=Path)

    ask = sub.add_parser("ask", help="Ask a question about a run")
    ask.add_argument("run_id")
    ask.add_argument("question")

    args = parser.parse_args()
    settings = get_settings()
    store = SQLiteTraceStore(settings.db_path)

    if args.command == "ingest":
        runs = load_trace_file(args.path)
        for run in runs:
            store.upsert_run(run)
            print(f"ingested {run.run_id}: {len(run.events)} events")
        return

    if args.command == "ask":
        graph = TraceWhispererGraph(store=store, retriever=build_retriever(settings, store), settings=settings)
        report = graph.invoke(question=args.question, run_id=args.run_id)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
