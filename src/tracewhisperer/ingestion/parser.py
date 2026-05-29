from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tracewhisperer.domain.enums import TraceEventType
from tracewhisperer.domain.models import TraceEvent, TraceRun


class TraceParseError(ValueError):
    """Raised when a trace file cannot be normalised into TraceRun objects."""


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        normalised = value.replace("Z", "+00:00")
        return datetime.fromisoformat(normalised)
    return datetime.now(timezone.utc)


def _event_type(raw: str | None, payload: dict[str, Any]) -> TraceEventType:
    if raw:
        try:
            return TraceEventType(raw)
        except ValueError as exc:
            raise TraceParseError(f"unknown event_type={raw!r}") from exc
    if "retrieved_chunks" in payload:
        return TraceEventType.RETRIEVAL_CHUNK
    if "latency_ms" in payload:
        return TraceEventType.LATENCY
    if "cost_usd" in payload:
        return TraceEventType.COST
    return TraceEventType.SYSTEM


def parse_jsonl_events(lines: Iterable[str], default_run_id: str | None = None) -> list[TraceRun]:
    """Parse JSONL where each line is either one event or one full run object."""

    runs: dict[str, TraceRun] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceParseError(f"invalid JSON on line {line_number}: {exc}") from exc

        if "events" in obj:
            trace_run = parse_run_object(obj)
            runs[trace_run.run_id] = trace_run
            continue

        run_id = obj.get("run_id") or default_run_id
        if not run_id:
            raise TraceParseError(f"line {line_number} is missing run_id")
        event = parse_event_object(obj, run_id=run_id, fallback_seq=line_number)
        if run_id not in runs:
            runs[run_id] = TraceRun(
                run_id=run_id,
                application=obj.get("application", "unknown"),
                environment=obj.get("environment", "unknown"),
                metadata=obj.get("run_metadata", {}),
            )
        runs[run_id].events.append(event)

    return [TraceRun(**run.model_dump()) for run in runs.values()]


def parse_event_object(obj: dict[str, Any], run_id: str, fallback_seq: int) -> TraceEvent:
    payload = dict(obj.get("payload") or {})
    event_type = _event_type(obj.get("event_type") or obj.get("type"), payload)
    latency = obj.get("latency_ms", payload.get("latency_ms"))
    cost = obj.get("cost_usd", payload.get("cost_usd"))
    return TraceEvent(
        run_id=run_id,
        event_id=obj.get("event_id") or obj.get("id") or f"{run_id}_{fallback_seq}",
        seq=int(obj.get("seq", fallback_seq)),
        timestamp=_parse_timestamp(obj.get("timestamp")),
        event_type=event_type,
        component=obj.get("component", payload.get("component", "unknown")),
        text=obj.get("text", obj.get("message", "")),
        payload=payload,
        latency_ms=float(latency) if latency is not None else None,
        cost_usd=float(cost) if cost is not None else None,
        prompt_tokens=obj.get("prompt_tokens", payload.get("prompt_tokens")),
        completion_tokens=obj.get("completion_tokens", payload.get("completion_tokens")),
        tags=list(obj.get("tags", [])),
    )


def parse_run_object(obj: dict[str, Any]) -> TraceRun:
    run_id = obj.get("run_id")
    if not run_id:
        raise TraceParseError("run object is missing run_id")
    events = [parse_event_object(event, run_id=run_id, fallback_seq=i) for i, event in enumerate(obj["events"], start=1)]
    return TraceRun(
        run_id=run_id,
        application=obj.get("application", "unknown"),
        environment=obj.get("environment", "unknown"),
        created_at=_parse_timestamp(obj.get("created_at")),
        metadata=dict(obj.get("metadata") or {}),
        events=events,
    )


def load_trace_file(path: Path) -> list[TraceRun]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".jsonl":
        return parse_jsonl_events(path.read_text(encoding="utf-8").splitlines())
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [parse_run_object(item) for item in obj]
    return [parse_run_object(obj)]
