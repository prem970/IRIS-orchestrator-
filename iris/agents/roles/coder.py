"""IRIS — Coder Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("coder")
class CoderAgent(BaseAgent):
    """Writes, debugs, and refactors code. Executes code when tools are available."""

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="coder",
            description="Implements algorithms, writes clean code, debugs issues, and executes programs.",
            supported_task_types=["code", "general"],
            required_tools=["code_executor", "linter", "context_store"],
            preferred_model_tier="strong",
        )
