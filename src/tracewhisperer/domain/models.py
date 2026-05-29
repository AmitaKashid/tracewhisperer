from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tracewhisperer.domain.enums import FailureCategory, Severity, TraceEventType


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class TraceEvent(BaseModel):
    """Atomic observable produced by an LLM pipeline run.

    A trace event is deliberately narrow: each prompt, tool call, retrieved
    chunk, output, latency measurement, cost entry, and evaluator result gets a
    monotonically increasing sequence number. Retrieval and diagnosis cite these
    events rather than inventing unsupported explanations.
    """

    model_config = ConfigDict(extra="allow")

    run_id: str
    event_id: str = Field(default_factory=lambda: f"evt_{uuid4().hex}")
    seq: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=utc_now)
    event_type: TraceEventType
    component: str
    text: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    tags: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def ensure_observable_payload(self) -> "TraceEvent":
        if not self.text and not self.payload:
            raise ValueError("trace event must contain either text or payload")
        return self

    def citation_label(self) -> str:
        return f"seq={self.seq} {self.event_type.value}::{self.component}"

    def searchable_text(self) -> str:
        payload_bits = []
        for key in ("query", "document_id", "score", "status", "error", "model", "tool_name"):
            if key in self.payload:
                payload_bits.append(f"{key}: {self.payload[key]}")
        parts = [self.event_type.value, self.component, self.text, " ".join(payload_bits)]
        return " | ".join(part for part in parts if part)


class TraceRun(BaseModel):
    run_id: str
    application: str = "unknown"
    environment: str = "local"
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)
    events: list[TraceEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_sequences(self) -> "TraceRun":
        seqs = [event.seq for event in self.events]
        if len(seqs) != len(set(seqs)):
            raise ValueError("trace run contains duplicate event sequence numbers")
        if any(event.run_id != self.run_id for event in self.events):
            raise ValueError("all events must have the same run_id as the trace run")
        return self

    def sorted_events(self) -> list[TraceEvent]:
        return sorted(self.events, key=lambda event: event.seq)


class EvidenceSpan(BaseModel):
    run_id: str
    event_id: str
    seq: int
    event_type: TraceEventType
    component: str
    text: str
    score: float = 0.0
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    source: str = "local"

    def quote(self, max_chars: int = 220) -> str:
        cleaned = " ".join(self.text.split())
        if len(cleaned) <= max_chars:
            return cleaned
        return f"{cleaned[: max_chars - 1]}…"

    def citation(self) -> str:
        return f"[{self.seq}:{self.event_type.value}:{self.component}]"


class RouterDecision(BaseModel):
    category: FailureCategory
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    signals: list[str] = Field(default_factory=list)


class SpecialistFinding(BaseModel):
    category: FailureCategory
    title: str
    severity: Severity
    explanation: str
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    suggested_next_steps: list[str] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    run_id: str
    question: str
    category: FailureCategory
    confidence: float
    answer: str
    findings: list[SpecialistFinding]
    evidence: list[EvidenceSpan]
    generated_at: datetime = Field(default_factory=utc_now)
    warnings: list[str] = Field(default_factory=list)

    @property
    def citation_count(self) -> int:
        return len({e.event_id for e in self.evidence})


class BenchmarkCase(BaseModel):
    case_id: str
    run_id: str
    question: str
    expected_category: FailureCategory
    required_event_seqs: list[int] = Field(default_factory=list)


class BenchmarkResult(BaseModel):
    total_cases: int
    router_accuracy: float
    citation_recall: float
    grounded_answer_rate: float
    category_breakdown: dict[str, dict[str, int | float]]
