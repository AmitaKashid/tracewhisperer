# Trace schema

TraceWhisperer expects every event to represent one observable step in a pipeline run.

Required fields:

- `run_id`
- `seq`
- `event_type`
- `component`
- `text` or `payload`

Optional fields:

- `latency_ms`
- `cost_usd`
- `prompt_tokens`
- `completion_tokens`
- `tags`
- `timestamp`

Supported event types:

- `prompt`
- `tool_call`
- `retrieval_query`
- `retrieval_chunk`
- `model_output`
- `latency`
- `cost`
- `evaluation`
- `error`
- `system`

Good traces make root-cause analysis easier. Prefer explicit component names such as `retriever`, `generator_ttft`, `tool_executor`, `llm_judge`, or `benchmark_runner`.
