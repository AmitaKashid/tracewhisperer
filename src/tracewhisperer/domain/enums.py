from __future__ import annotations

from enum import StrEnum


class TraceEventType(StrEnum):
    PROMPT = "prompt"
    TOOL_CALL = "tool_call"
    RETRIEVAL_QUERY = "retrieval_query"
    RETRIEVAL_CHUNK = "retrieval_chunk"
    MODEL_OUTPUT = "model_output"
    LATENCY = "latency"
    COST = "cost"
    EVALUATION = "evaluation"
    ERROR = "error"
    SYSTEM = "system"


class FailureCategory(StrEnum):
    COST_SPIKE = "cost_spike"
    RETRIEVAL_ERROR = "retrieval_error"
    HALLUCINATION = "hallucination"
    LATENCY_REGRESSION = "latency_regression"
    TOOL_FAILURE = "tool_failure"
    EVALUATION_MISMATCH = "evaluation_mismatch"
    UNKNOWN = "unknown"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
