"""IRIS — Planner Agent"""
from __future__ import annotations
from iris.agents.base_agent import AgentCapability, BaseAgent
from iris.agents.registry import AgentRegistry


@AgentRegistry.register("planner")
class PlannerAgent(BaseAgent):
    """
    Decomposes the task into sub-tasks and coordinates the overall workflow.
    Acts as the hub in Star and Hierarchical topologies.
    """

    @property
    def capability(self) -> AgentCapability:
        return AgentCapability(
            role="planner",
            description=(
                "Analyzes the task, decomposes it into clear sub-tasks, "
                "assigns responsibilities, and coordinates agent workflow."
            ),
            supported_task_types=["math", "code", "research", "web", "general"],
            required_tools=["task_decomposer", "context_store"],
            preferred_model_tier="strong",
        )
