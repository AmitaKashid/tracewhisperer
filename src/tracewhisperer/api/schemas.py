from __future__ import annotations

from pydantic import BaseModel, Field

from tracewhisperer.domain.models import DiagnosisReport, TraceEvent, TraceRun


class IngestTraceRequest(BaseModel):
    run: TraceRun


class IngestTraceResponse(BaseModel):
    run_id: str
    events_ingested: int


class AskRequest(BaseModel):
    run_id: str
    question: str = Field(min_length=3, examples=["Why did this run hallucinate?"])


class AskResponse(BaseModel):
    report: DiagnosisReport


class RunSummary(BaseModel):
    run_id: str
    application: str
    environment: str
    event_count: int
    created_at: str


class EventsResponse(BaseModel):
    run_id: str
    events: list[TraceEvent]
