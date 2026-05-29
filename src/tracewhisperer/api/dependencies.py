from __future__ import annotations

from functools import lru_cache

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.config import Settings, get_settings
from tracewhisperer.retrieval.factory import build_retriever
from tracewhisperer.storage.sqlite import SQLiteTraceStore


@lru_cache(maxsize=1)
def get_store() -> SQLiteTraceStore:
    settings = get_settings()
    return SQLiteTraceStore(settings.db_path)


@lru_cache(maxsize=1)
def get_graph() -> TraceWhispererGraph:
    settings: Settings = get_settings()
    store = get_store()
    retriever = build_retriever(settings, store)
    return TraceWhispererGraph(store=store, retriever=retriever, settings=settings)
