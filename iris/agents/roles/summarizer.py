"""IRIS — Summarizer Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("summarizer")
class SummarizerAgent(BaseAgent):
    """Synthesizes outputs from all agents into a coherent final answer."""

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="summarizer",
            description="Synthesizes and consolidates outputs from multiple agents into a concise, coherent answer.",
            supported_task_types=["research", "web", "general", "math", "code"],
            required_tools=["context_store"],
            preferred_model_tier="fast",
        )
