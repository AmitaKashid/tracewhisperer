from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables.

    The defaults intentionally make the project usable without paid APIs or a
    running vector database. External providers can be enabled by changing the
    corresponding mode and API keys in `.env`.
    """

    model_config = SettingsConfigDict(env_prefix="TRACEWHISPERER_", env_file=".env")

    env: Literal["local", "test", "production"] = "local"
    db_path: Path = Field(default=Path(".tracewhisperer/tracewhisperer.sqlite3"))
    log_level: str = "INFO"

    llm_provider: Literal["heuristic", "openai", "anthropic"] = "heuristic"
    openai_model: str = "gpt-4.1-mini"
    anthropic_model: str = "claude-3-5-sonnet-latest"

    retriever: Literal["local", "qdrant"] = "local"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "tracewhisperer_events"

    max_evidence_spans: int = 8
    router_confidence_threshold: float = 0.55
    local_embedding_dim: int = 256
    default_latency_regression_threshold_ms: float = 1500.0
    default_cost_spike_threshold_usd: float = 0.25


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
