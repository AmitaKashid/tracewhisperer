from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from tracewhisperer.config import Settings


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


@dataclass
class HeuristicLLMClient:
    """Offline-safe provider used for tests, demos, and CI."""

    def complete(self, system: str, user: str) -> str:
        return user


class OpenAIClient:
    def __init__(self, model: str):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - external API
        response = self.client.responses.create(
            model=self.model,
            input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return response.output_text


class AnthropicClient:
    def __init__(self, model: str):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system: str, user: str) -> str:  # pragma: no cover - external API
        response = self.client.messages.create(
            model=self.model,
            max_tokens=900,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "\n".join(block.text for block in response.content if hasattr(block, "text"))


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_provider == "openai":
        return OpenAIClient(settings.openai_model)
    if settings.llm_provider == "anthropic":
        return AnthropicClient(settings.anthropic_model)
    return HeuristicLLMClient()
