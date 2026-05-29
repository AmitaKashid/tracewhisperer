from __future__ import annotations

from tracewhisperer.domain.enums import TraceEventType
from tracewhisperer.storage.sqlite import SQLiteTraceStore


def test_store_roundtrip(store: SQLiteTraceStore) -> None:
    run = store.get_run("demo-cost-001")
    assert run.run_id == "demo-cost-001"
    assert len(run.events) >= 5


def test_events_are_sorted(store: SQLiteTraceStore) -> None:
    events = store.events_for_run("demo-retrieval-002")
    assert [event.seq for event in events] == sorted(event.seq for event in events)


def test_event_type_filter(store: SQLiteTraceStore) -> None:
    events = store.events_for_run("demo-latency-004", [TraceEventType.LATENCY])
    assert events
    assert all(event.event_type == TraceEventType.LATENCY for event in events)


def test_fts_search(store: SQLiteTraceStore) -> None:
    hits = store.fts_search("demo-tool-005", "timeout ticket api", limit=3)
    assert hits
    assert any("timeout" in hit.searchable_text().lower() for hit in hits)
