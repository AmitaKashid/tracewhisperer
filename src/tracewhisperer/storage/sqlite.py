from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from tracewhisperer.domain.enums import TraceEventType
from tracewhisperer.domain.models import TraceEvent, TraceRun


class SQLiteTraceStore:
    """Small durable store for trace runs and events.

    The store is intentionally implemented with the standard library so the
    local demo and tests are completely self-contained. A production deployment
    can replace this class with Postgres while keeping the repository interface.
    """

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialise()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialise(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    application TEXT NOT NULL,
                    environment TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trace_events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    component TEXT NOT NULL,
                    text TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    latency_ms REAL,
                    cost_usd REAL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    tags_json TEXT NOT NULL,
                    searchable_text TEXT NOT NULL,
                    UNIQUE(run_id, seq)
                );

                CREATE INDEX IF NOT EXISTS idx_trace_events_run_seq
                    ON trace_events(run_id, seq);
                CREATE INDEX IF NOT EXISTS idx_trace_events_type_component
                    ON trace_events(event_type, component);
                CREATE VIRTUAL TABLE IF NOT EXISTS trace_events_fts USING fts5(
                    event_id UNINDEXED,
                    run_id UNINDEXED,
                    searchable_text,
                    tokenize = 'porter'
                );
                """
            )

    def upsert_run(self, trace_run: TraceRun) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs(run_id, application, environment, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    application=excluded.application,
                    environment=excluded.environment,
                    created_at=excluded.created_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    trace_run.run_id,
                    trace_run.application,
                    trace_run.environment,
                    trace_run.created_at.isoformat(),
                    json.dumps(trace_run.metadata, sort_keys=True),
                ),
            )
            for event in trace_run.sorted_events():
                self._upsert_event(conn, event)

    def _upsert_event(self, conn: sqlite3.Connection, event: TraceEvent) -> None:
        conn.execute(
            """
            INSERT INTO trace_events(
                event_id, run_id, seq, timestamp, event_type, component, text,
                payload_json, latency_ms, cost_usd, prompt_tokens, completion_tokens,
                tags_json, searchable_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(event_id) DO UPDATE SET
                seq=excluded.seq,
                timestamp=excluded.timestamp,
                event_type=excluded.event_type,
                component=excluded.component,
                text=excluded.text,
                payload_json=excluded.payload_json,
                latency_ms=excluded.latency_ms,
                cost_usd=excluded.cost_usd,
                prompt_tokens=excluded.prompt_tokens,
                completion_tokens=excluded.completion_tokens,
                tags_json=excluded.tags_json,
                searchable_text=excluded.searchable_text
            """,
            (
                event.event_id,
                event.run_id,
                event.seq,
                event.timestamp.isoformat(),
                event.event_type.value,
                event.component,
                event.text,
                json.dumps(event.payload, sort_keys=True),
                event.latency_ms,
                event.cost_usd,
                event.prompt_tokens,
                event.completion_tokens,
                json.dumps(event.tags),
                event.searchable_text(),
            ),
        )
        conn.execute("DELETE FROM trace_events_fts WHERE event_id = ?", (event.event_id,))
        conn.execute(
            "INSERT INTO trace_events_fts(event_id, run_id, searchable_text) VALUES (?, ?, ?)",
            (event.event_id, event.run_id, event.searchable_text()),
        )

    def list_runs(self) -> list[TraceRun]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [self.get_run(row["run_id"]) for row in rows]

    def get_run(self, run_id: str) -> TraceRun:
        with self.connect() as conn:
            run_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if run_row is None:
                raise KeyError(f"run_id={run_id!r} not found")
            event_rows = conn.execute(
                "SELECT * FROM trace_events WHERE run_id = ? ORDER BY seq ASC", (run_id,)
            ).fetchall()
        events = [self._event_from_row(row) for row in event_rows]
        created_at = datetime.fromisoformat(run_row["created_at"])
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return TraceRun(
            run_id=run_row["run_id"],
            application=run_row["application"],
            environment=run_row["environment"],
            created_at=created_at,
            metadata=json.loads(run_row["metadata_json"]),
            events=events,
        )

    def events_for_run(self, run_id: str, event_types: list[TraceEventType] | None = None) -> list[TraceEvent]:
        query = "SELECT * FROM trace_events WHERE run_id = ?"
        params: list[object] = [run_id]
        if event_types:
            placeholders = ",".join("?" for _ in event_types)
            query += f" AND event_type IN ({placeholders})"
            params.extend(event_type.value for event_type in event_types)
        query += " ORDER BY seq ASC"
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._event_from_row(row) for row in rows]

    def fts_search(self, run_id: str, query: str, limit: int = 12) -> list[TraceEvent]:
        safe_query = " OR ".join(token for token in query.replace('"', "").split() if len(token) > 2)
        if not safe_query:
            return []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.*
                FROM trace_events_fts f
                JOIN trace_events e ON e.event_id = f.event_id
                WHERE f.run_id = ? AND trace_events_fts MATCH ?
                ORDER BY bm25(trace_events_fts)
                LIMIT ?
                """,
                (run_id, safe_query, limit),
            ).fetchall()
        return [self._event_from_row(row) for row in rows]

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> TraceEvent:
        timestamp = datetime.fromisoformat(row["timestamp"])
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return TraceEvent(
            run_id=row["run_id"],
            event_id=row["event_id"],
            seq=row["seq"],
            timestamp=timestamp,
            event_type=TraceEventType(row["event_type"]),
            component=row["component"],
            text=row["text"],
            payload=json.loads(row["payload_json"]),
            latency_ms=row["latency_ms"],
            cost_usd=row["cost_usd"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            tags=json.loads(row["tags_json"]),
        )
