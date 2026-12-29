"""IRIS — Abstract LLM Provider Interface"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    content: str
    tokens_used: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    provider: str = ""
    cost_usd: float = 0.0
    latency_seconds: float = 0.0


class AbstractLLMProvider(ABC):
    """Common interface for all LLM backends."""

    provider_name: str = "abstract"

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        stop: list[str] | None = None,
    ) -> LLMResponse:
        """Generate a completion for the given prompt."""

    @abstractmethod
    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimate USD cost for given token counts."""

    @abstractmethod
    def model_name(self) -> str:
        """Return the current model identifier."""
