from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from tracewhisperer.agents.graph import TraceWhispererGraph
from tracewhisperer.api.dependencies import get_graph, get_store
from tracewhisperer.api.schemas import (
    AskRequest,
    AskResponse,
    EventsResponse,
    IngestTraceRequest,
    IngestTraceResponse,
    RunSummary,
)
from tracewhisperer.config import get_settings
from tracewhisperer.ingestion.parser import TraceParseError, parse_jsonl_events
from tracewhisperer.logging_config import configure_logging
from tracewhisperer.storage.sqlite import SQLiteTraceStore

settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title="TraceWhisperer API",
    description="Conversational debugging assistant for LLM pipeline trace logs.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "tracewhisperer"}


@app.post("/traces/ingest", response_model=IngestTraceResponse)
def ingest_trace(
    request: IngestTraceRequest, store: SQLiteTraceStore = Depends(get_store)
) -> IngestTraceResponse:
    store.upsert_run(request.run)
    return IngestTraceResponse(run_id=request.run.run_id, events_ingested=len(request.run.events))


@app.post("/traces/upload", response_model=list[IngestTraceResponse])
async def upload_trace_file(
    file: UploadFile = File(...), store: SQLiteTraceStore = Depends(get_store)
) -> list[IngestTraceResponse]:
    raw = (await file.read()).decode("utf-8")
    try:
        runs = parse_jsonl_events(raw.splitlines())
    except TraceParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    responses: list[IngestTraceResponse] = []
    for run in runs:
        store.upsert_run(run)
        responses.append(IngestTraceResponse(run_id=run.run_id, events_ingested=len(run.events)))
    return responses


@app.get("/runs", response_model=list[RunSummary])
def list_runs(store: SQLiteTraceStore = Depends(get_store)) -> list[RunSummary]:
    summaries = []
    for run in store.list_runs():
        summaries.append(
            RunSummary(
                run_id=run.run_id,
                application=run.application,
                environment=run.environment,
                event_count=len(run.events),
                created_at=run.created_at.isoformat(),
            )
        )
    return summaries


@app.get("/runs/{run_id}/events", response_model=EventsResponse)
def get_events(run_id: str, store: SQLiteTraceStore = Depends(get_store)) -> EventsResponse:
    try:
        events = store.events_for_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return EventsResponse(run_id=run_id, events=events)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, graph: TraceWhispererGraph = Depends(get_graph)) -> AskResponse:
    try:
        report = graph.invoke(question=request.question, run_id=request.run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AskResponse(report=report)


@app.post("/ask/stream")
async def ask_stream(
    request: AskRequest, graph: TraceWhispererGraph = Depends(get_graph)
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        try:
            report = graph.invoke(question=request.question, run_id=request.run_id)
        except KeyError as exc:
            yield _sse("error", {"detail": str(exc)})
            return
        yield _sse("route", {"category": report.category, "confidence": report.confidence})
        await asyncio.sleep(0.02)
        for finding in report.findings:
            yield _sse("finding", finding.model_dump(mode="json"))
            await asyncio.sleep(0.02)
        yield _sse("answer", {"content": report.answer})
        yield _sse("done", report.model_dump(mode="json"))

    return StreamingResponse(events(), media_type="text/event-stream")


def _sse(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


def run() -> None:  # pragma: no cover - CLI convenience
    import uvicorn

    uvicorn.run("tracewhisperer.api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":  # pragma: no cover
    run()
