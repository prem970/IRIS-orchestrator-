"""IRIS — Researcher Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("researcher")
class ResearcherAgent(BaseAgent):
    """Gathers information, performs analysis, and retrieves relevant knowledge."""

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="researcher",
            description="Gathers information, searches knowledge bases, and synthesizes relevant facts.",
            supported_task_types=["research", "web", "general", "math"],
            required_tools=["web_search", "document_reader", "context_store"],
            preferred_model_tier="default",
        )
