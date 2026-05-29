# API

Base URL: `http://localhost:8000`

## Health

```http
GET /health
```

## Ingest a run

```http
POST /traces/ingest
Content-Type: application/json
```

```json
{
  "run": {
    "run_id": "run-001",
    "application": "rag-evaluator",
    "environment": "local",
    "events": []
  }
}
```

## Upload JSONL traces

```http
POST /traces/upload
Content-Type: multipart/form-data
```

## List runs

```http
GET /runs
```

## List events for a run

```http
GET /runs/{run_id}/events
```

## Ask a debugging question

```http
POST /ask
Content-Type: application/json
```

```json
{
  "run_id": "demo-hallucination-003",
  "question": "Why did the judge call this hallucinated?"
}
```

## Stream a diagnosis

```http
POST /ask/stream
Content-Type: application/json
```

Returns Server-Sent Events with route, finding, answer, and done events.
