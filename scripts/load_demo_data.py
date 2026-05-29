from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracewhisperer.ingestion.demo_data import build_demo_runs
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Load deterministic demo traces into SQLite")
    parser.add_argument("--db", type=Path, default=Path(".tracewhisperer/tracewhisperer.sqlite3"))
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--write-jsonl", type=Path, default=None)
    args = parser.parse_args()

    store = SQLiteTraceStore(args.db)
    runs, cases = build_demo_runs(args.runs)
    for run in runs:
        store.upsert_run(run)
    if args.write_jsonl:
        args.write_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.write_jsonl.open("w", encoding="utf-8") as handle:
            for run in runs:
                handle.write(json.dumps(run.model_dump(mode="json"), ensure_ascii=False) + "\n")
    benchmark_path = args.db.parent / "benchmark_cases.jsonl"
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    with benchmark_path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case.model_dump(mode="json"), ensure_ascii=False) + "\n")
    print(f"Loaded {len(runs)} runs into {args.db}")
    print(f"Wrote benchmark cases to {benchmark_path}")


if __name__ == "__main__":
    main()
