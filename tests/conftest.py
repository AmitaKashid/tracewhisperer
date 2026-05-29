from __future__ import annotations

from pathlib import Path

import pytest

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.config import Settings
from tracewhisperer.ingestion.demo_data import build_demo_runs
from tracewhisperer.retrieval.local import LocalHybridRetriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(env="test", db_path=tmp_path / "test.sqlite3", retriever="local", llm_provider="heuristic")


@pytest.fixture()
def store(settings: Settings) -> SQLiteTraceStore:
    store = SQLiteTraceStore(settings.db_path)
    runs, _cases = build_demo_runs(12)
    for run in runs:
        store.upsert_run(run)
    return store


@pytest.fixture()
def graph(store: SQLiteTraceStore, settings: Settings) -> TraceWhispererGraph:
    return TraceWhispererGraph(store, LocalHybridRetriever(store), settings)
