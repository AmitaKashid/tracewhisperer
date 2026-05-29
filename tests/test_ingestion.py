from __future__ import annotations

import json

import pytest

from tracewhisperer.ingestion.parser import TraceParseError, parse_jsonl_events


def test_parse_jsonl_event_lines() -> None:
    lines = [
        json.dumps({"run_id": "r1", "seq": 1, "event_type": "prompt", "component": "gateway", "text": "hello"}),
        json.dumps({"run_id": "r1", "seq": 2, "event_type": "model_output", "component": "model", "text": "world"}),
    ]
    runs = parse_jsonl_events(lines)
    assert len(runs) == 1
    assert runs[0].run_id == "r1"
    assert len(runs[0].events) == 2


def test_parse_full_run_object() -> None:
    obj = {
        "run_id": "r2",
        "events": [{"seq": 1, "event_type": "prompt", "component": "gateway", "text": "x"}],
    }
    runs = parse_jsonl_events([json.dumps(obj)])
    assert runs[0].events[0].component == "gateway"


def test_invalid_event_type_raises() -> None:
    with pytest.raises(TraceParseError):
        parse_jsonl_events([json.dumps({"run_id": "r1", "seq": 1, "event_type": "bad", "component": "x", "text": "x"})])
