"""IRIS — Critic Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("critic")
class CriticAgent(BaseAgent):
    """Adversarially critiques the current plan and outputs to find weaknesses."""

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="critic",
            description=(
                "Adversarially challenges the current solution, identifies logical flaws, "
                "edge cases, and improvement opportunities."
            ),
            supported_task_types=["math", "code", "research", "web", "general"],
            required_tools=["llm_judge", "context_store"],
            preferred_model_tier="strong",
        )
