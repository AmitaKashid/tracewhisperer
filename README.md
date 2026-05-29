# TraceWhisperer

**A conversational debugging assistant for LLM pipeline traces.**

TraceWhisperer ingests logs from LLM applications — prompts, tool calls, retrieved chunks, model outputs, latency records, cost events, and evaluator results — then lets you ask questions such as:

> “Why did this run hallucinate?”  
> “Was this a retrieval failure or a model failure?”  
> “What caused the cost spike?”  
> “Where did latency regress?”

Instead of producing generic explanations, TraceWhisperer grounds every answer in verbatim trace spans. It routes each question to a specialist diagnostic agent, retrieves relevant evidence with hybrid search, and returns a cited explanation that can be used for root-cause analysis of RAG and agent evaluation pipelines.

---

## Why this project exists

LLM evaluation dashboards usually show that a run failed. They rarely explain why.

A bad run may involve a rewritten query that retrieved the wrong chunks, a tool call that timed out, a prompt that duplicated context and increased cost, a model output that introduced unsupported claims, or an evaluator that scored against the wrong expectation. TraceWhisperer treats those events as a structured investigation surface rather than plain logs.

---

## Architecture

```mermaid
flowchart LR
    UI[Streamlit Chat UI] --> API[FastAPI Backend]
    API --> Graph[LangGraph-style Diagnostic Graph]
    Graph --> Router[Router Agent]
    Router --> Cost[Cost Specialist]
    Router --> Retrieval[Retrieval Specialist]
    Router --> Hallucination[Hallucination Specialist]
    Router --> Latency[Latency Specialist]
    Router --> Tool[Tool Failure Specialist]
    Router --> Eval[Evaluation Specialist]
    Cost --> Summary[Grounded Summariser]
    Retrieval --> Summary
    Hallucination --> Summary
    Latency --> Summary
    Tool --> Summary
    Eval --> Summary
    Summary --> API
    API --> UI
    Graph --> Store[(SQLite Trace Store)]
    Graph --> Search[Hybrid Retrieval]
    Search --> Store
    Search -. optional .-> Qdrant[(Qdrant)]
```

---

## What it does

- Ingests trace logs as JSON or JSONL.
- Stores runs and events durably in SQLite.
- Indexes trace events for local hybrid keyword + semantic retrieval.
- Supports optional Qdrant-backed retrieval.
- Routes questions into failure categories:
  - cost spike
  - retrieval error
  - hallucination / grounding failure
  - latency regression
  - tool failure
  - evaluation mismatch
- Uses specialist agents to inspect relevant trace segments.
- Produces grounded answers with cited trace spans.
- Includes a FastAPI backend, Streamlit chat UI, CLI, benchmark evaluator, tests, Docker setup, and demo data generator.

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Load the demo replay set:

```bash
make demo
```

Start the API:

```bash
make api
```

Start the chat UI in another terminal:

```bash
make ui
```

Open Streamlit and ask one of the demo questions:

```text
Why did the run become so expensive?
Was this a retrieval problem?
Why did the judge call this hallucinated?
Why was latency much slower than before?
Did a tool failure cause this answer?
Why did the benchmark score this run wrong?
```

---

## API example

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "demo-hallucination-003",
    "question": "Why did the judge call this hallucinated?"
  }'
```

A response contains the diagnosis, the selected failure category, specialist findings, metrics, and evidence spans.

---

## Trace format

Each event is one observable step in an LLM pipeline run.

```json
{
  "run_id": "run-001",
  "seq": 4,
  "event_type": "model_output",
  "component": "generator",
  "text": "The model claimed rule C is mandatory, but rule C is not present in retrieved evidence.",
  "payload": {
    "unsupported_claim": "rule C is mandatory"
  },
  "latency_ms": 820,
  "cost_usd": 0.012
}
```

Supported event types:

```text
prompt, tool_call, retrieval_query, retrieval_chunk, model_output,
latency, cost, evaluation, error, system
```

---

## Evaluation

TraceWhisperer includes a deterministic 60-run replay set shaped around common LLM-pipeline failure modes.

```bash
make demo
python scripts/evaluate_demo.py
```

The evaluator reports:

- router accuracy
- citation recall
- grounded answer rate
- per-category accuracy

This makes it easy to test whether routing and evidence selection improve as the system evolves.

---

## Project structure

```text
tracewhisperer/
├── src/tracewhisperer/
│   ├── agents/          # Router, specialists, summariser, graph orchestration
│   ├── api/             # FastAPI backend
│   ├── domain/          # Pydantic models and enums
│   ├── evaluation/      # Benchmark evaluation
│   ├── ingestion/       # Trace parsing and demo replay generation
│   ├── llm/             # Optional OpenAI / Anthropic provider adapters
│   ├── retrieval/       # Local hybrid retrieval and Qdrant adapter
│   ├── storage/         # SQLite durable trace store
│   ├── tools/           # LangChain-compatible trace tools
│   └── ui/              # Streamlit chat interface
├── scripts/             # Demo loading and benchmark execution
├── tests/               # Unit and integration tests
├── docs/                # Architecture, API, trace schema, evaluation notes
└── docker-compose.yml
```

---

## Configuration

Copy the example environment file:

```bash
cp .env.example .env
```

Default mode runs fully offline:

```env
TRACEWHISPERER_LLM_PROVIDER=heuristic
TRACEWHISPERER_RETRIEVER=local
```

Optional hosted model providers:

```env
TRACEWHISPERER_LLM_PROVIDER=openai
OPENAI_API_KEY=...
```

or

```env
TRACEWHISPERER_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=...
```

Optional Qdrant retrieval:

```env
TRACEWHISPERER_RETRIEVER=qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=tracewhisperer_events
```

---

## Development

```bash
make test
make lint
```

Run everything with Docker:

```bash
docker compose up --build
```

---

## Design principle

TraceWhisperer does not try to be another chatbot over logs. It behaves like a debugging assistant: classify the failure, inspect the relevant evidence, explain the likely cause, and show exactly which trace spans support the conclusion.
