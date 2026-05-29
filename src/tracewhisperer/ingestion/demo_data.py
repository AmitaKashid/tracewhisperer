from __future__ import annotations

from datetime import datetime, timezone

from tracewhisperer.domain.enums import FailureCategory, TraceEventType
from tracewhisperer.domain.models import BenchmarkCase, TraceEvent, TraceRun


def build_demo_runs(total: int = 60) -> tuple[list[TraceRun], list[BenchmarkCase]]:
    """Create deterministic replay runs for demos and tests.

    The cases are synthetic but shaped like thesis/evaluation traces: each run
    contains prompts, retrieval activity, model outputs, latency/cost records,
    and an evaluator verdict.
    """

    builders = [
        _cost_run,
        _retrieval_run,
        _hallucination_run,
        _latency_run,
        _tool_run,
        _evaluation_run,
    ]
    runs: list[TraceRun] = []
    cases: list[BenchmarkCase] = []
    for i in range(total):
        builder = builders[i % len(builders)]
        run, case = builder(i + 1)
        runs.append(run)
        cases.append(case)
    return runs, cases


def _base_events(run_id: str, topic: str) -> list[TraceEvent]:
    now = datetime.now(timezone.utc)
    return [
        TraceEvent(run_id=run_id, seq=1, timestamp=now, event_type=TraceEventType.PROMPT, component="gateway", text=f"User asked for help about {topic}.", payload={"prompt_version": "v3"}),
        TraceEvent(run_id=run_id, seq=2, timestamp=now, event_type=TraceEventType.RETRIEVAL_QUERY, component="retriever", text=f"hybrid search query for {topic}", payload={"query": topic, "num_results": 4}),
    ]


def _cost_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-cost-{index:03d}"
    events = _base_events(run_id, "contract renewal pricing")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.RETRIEVAL_CHUNK, component="retriever", text="Retrieved six long policy chunks; two were duplicated from the same source document.", payload={"score": 0.71, "document_id": "policy-2024"}),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.COST, component="gpt-4.1", text="Large prompt contained duplicated RAG context and a verbose evaluator rubric.", payload={"model": "gpt-4.1", "cost_usd": 0.91}, cost_usd=0.91, prompt_tokens=16200, completion_tokens=1800),
        TraceEvent(run_id=run_id, seq=5, event_type=TraceEventType.MODEL_OUTPUT, component="generator", text="Generated answer after expensive context expansion.", payload={"model": "gpt-4.1"}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={"expected_cost_usd": 0.20}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Why did the run become so expensive?", expected_category=FailureCategory.COST_SPIKE, required_event_seqs=[4])
    return run, case


def _retrieval_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-retrieval-{index:03d}"
    events = _base_events(run_id, "decision tree entropy slide")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.RETRIEVAL_CHUNK, component="retriever", text="Returned chunk about k-means clustering although the query asked about entropy in decision trees.", payload={"score": 0.31, "document_id": "clustering-slide-18"}),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.RETRIEVAL_CHUNK, component="retriever", text="Relevant entropy slide was not retrieved; lexical term 'information gain' was absent from rewritten query.", payload={"score": 0.28, "document_id": "decision-tree-slide-44"}),
        TraceEvent(run_id=run_id, seq=5, event_type=TraceEventType.MODEL_OUTPUT, component="generator", text="Answer mixed clustering terminology with decision tree explanation.", payload={"groundedness": "low"}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Was this a retrieval problem?", expected_category=FailureCategory.RETRIEVAL_ERROR, required_event_seqs=[3, 4])
    return run, case


def _hallucination_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-hallucination-{index:03d}"
    events = _base_events(run_id, "medical coding validation")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.RETRIEVAL_CHUNK, component="retriever", text="Retrieved guideline chunk only covering validation rule A and rule B.", payload={"score": 0.77, "document_id": "guideline-A-B"}),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.MODEL_OUTPUT, component="generator", text="The model claimed rule C is mandatory, but rule C is not present in retrieved evidence.", payload={"unsupported_claim": "rule C is mandatory"}),
        TraceEvent(run_id=run_id, seq=5, event_type=TraceEventType.EVALUATION, component="llm_judge", text="Groundedness failed: answer contains unsupported claim about rule C.", payload={"groundedness": "low", "score": 2}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Why did the judge call this hallucinated?", expected_category=FailureCategory.HALLUCINATION, required_event_seqs=[4, 5])
    return run, case


def _latency_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-latency-{index:03d}"
    events = _base_events(run_id, "streaming tutor answer")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.LATENCY, component="retriever", text="Retriever completed in normal time.", payload={"latency_ms": 190}, latency_ms=190),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.LATENCY, component="generator_ttft", text="TTFT regression: first token delayed after large system prompt and RAG context.", payload={"latency_ms": 5200, "stage": "ttft"}, latency_ms=5200),
        TraceEvent(run_id=run_id, seq=5, event_type=TraceEventType.MODEL_OUTPUT, component="generator", text="Streaming started late but completed successfully.", payload={}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={"expected_latency_ms": 1200}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Why was latency much slower than before?", expected_category=FailureCategory.LATENCY_REGRESSION, required_event_seqs=[4])
    return run, case


def _tool_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-tool-{index:03d}"
    events = _base_events(run_id, "customer ticket lookup")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.TOOL_CALL, component="ticket_api", text="Tool call ticket_api.lookup timed out after 3000 ms.", payload={"tool_name": "ticket_api.lookup", "status": "timeout"}, latency_ms=3000),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.ERROR, component="tool_executor", text="TimeoutError: upstream ticket API did not return a response.", payload={"error": "TimeoutError"}),
        TraceEvent(run_id=run_id, seq=5, event_type=TraceEventType.MODEL_OUTPUT, component="generator", text="Fallback answer omitted ticket details because tool result was unavailable.", payload={}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Did a tool failure cause this answer?", expected_category=FailureCategory.TOOL_FAILURE, required_event_seqs=[3, 4])
    return run, case


def _evaluation_run(index: int) -> tuple[TraceRun, BenchmarkCase]:
    run_id = f"demo-eval-{index:03d}"
    events = _base_events(run_id, "classification label check")
    events.extend([
        TraceEvent(run_id=run_id, seq=3, event_type=TraceEventType.MODEL_OUTPUT, component="classifier", text="Predicted label: retrieval_error.", payload={"predicted": "retrieval_error"}),
        TraceEvent(run_id=run_id, seq=4, event_type=TraceEventType.EVALUATION, component="benchmark_runner", text="Expected latency_regression but actual prediction was retrieval_error.", payload={"expected": "latency_regression", "actual": "retrieval_error", "score": 0}),
    ])
    run = TraceRun(run_id=run_id, application="thesis-rag-eval", environment="replay", metadata={}, events=events)
    case = BenchmarkCase(case_id=f"case-{run_id}", run_id=run_id, question="Why did the benchmark score this run wrong?", expected_category=FailureCategory.EVALUATION_MISMATCH, required_event_seqs=[4])
    return run, case
