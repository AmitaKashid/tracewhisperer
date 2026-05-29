# Architecture

TraceWhisperer is organised as a diagnostic pipeline. The user asks a question about a run, the system routes the question to a failure category, specialist agents inspect relevant trace segments, and the summariser composes a grounded answer.

## Runtime flow

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant API as FastAPI
    participant Graph as Diagnostic Graph
    participant Router as Router Agent
    participant Specialist as Specialist Agent
    participant Retriever as Hybrid Retriever
    participant Store as SQLite Store

    User->>UI: Ask debugging question
    UI->>API: POST /ask
    API->>Graph: invoke(question, run_id)
    Graph->>Store: load trace run
    Graph->>Router: classify failure category
    Graph->>Specialist: inspect category-specific evidence
    Specialist->>Retriever: search trace events
    Retriever->>Store: keyword + event lookup
    Store-->>Retriever: matching trace events
    Retriever-->>Specialist: evidence spans
    Specialist-->>Graph: finding + metrics
    Graph-->>API: grounded diagnosis report
    API-->>UI: answer with citations
```

## Agents

### Router agent

The router maps natural-language questions to a failure category. It combines question-level signals with trace-level signals so the route is not based only on wording.

### Specialist agents

Each specialist performs category-specific analysis:

- cost specialist: cost totals, token concentration, budget ratio
- retrieval specialist: low-score chunks, empty retrieval, irrelevant context
- hallucination specialist: unsupported claims, groundedness failures, evaluator signals
- latency specialist: slow stages, threshold breaches, max/median latency
- tool specialist: failed tool calls, timeouts, exception events
- evaluation specialist: expected-vs-actual mismatch in benchmark output

### Grounded summariser

The summariser only uses specialist findings and retrieved evidence spans. It does not fabricate causes outside the trace.

## Retrieval

The local retriever combines:

- BM25-style lexical scoring
- deterministic hashing-vector similarity

The Qdrant adapter is isolated behind the same interface, so the retrieval backend can be switched without changing the agent layer.
