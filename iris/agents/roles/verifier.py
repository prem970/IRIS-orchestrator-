"""IRIS — Verifier Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("verifier")
class VerifierAgent(BaseAgent):
    """Independently verifies correctness of outputs from other agents."""

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="verifier",
            description=(
                "Independently checks the correctness, completeness, and quality of other agents' outputs. "
                "Provides confidence scores and specific feedback."
            ),
            supported_task_types=["math", "code", "research", "web", "general"],
            required_tools=["answer_checker", "llm_judge", "context_store"],
            preferred_model_tier="strong",
        )
