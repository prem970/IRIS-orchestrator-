"""
IRIS — Experience-Guided Agent Selector
Selects which agents to instantiate for a given task by combining
the policy's role list with the registry and LLM provider injection.
"""
from __future__ import annotations

import logging
from typing import Any

from iris.agents.base_agent import BaseAgent
from iris.agents.registry import AgentRegistry
from iris.core.orchestration import AgentComposition, ModelAllocation, ModelTier

logger = logging.getLogger(__name__)

# Import all role agents so they self-register
import iris.agents.roles.planner       # noqa: F401
import iris.agents.roles.researcher    # noqa: F401
import iris.agents.roles.coder         # noqa: F401
import iris.agents.roles.verifier      # noqa: F401
import iris.agents.roles.summarizer    # noqa: F401
import iris.agents.roles.critic        # noqa: F401


class AgentSelector:
    """
    Instantiates a team of agents from a policy-specified AgentComposition,
    injecting the appropriate LLM provider per model tier.
    """

    def __init__(self, llm_router: Any):
        """
        Args:
            llm_router: ModelRouter that resolves ModelTier → AbstractLLMProvider
        """
        self.llm_router = llm_router

    def build_team(
        self,
        composition: AgentComposition,
        model_allocation: ModelAllocation,
        tool_allocation: Any,  # ToolAllocation
        token_budgets: dict[str, int],
    ) -> list[BaseAgent]:
        """
        Build the agent team from the orchestration action.
        Returns list of instantiated, LLM-injected agents.
        """
        team: list[BaseAgent] = []

        for role, agent_id in zip(composition.roles, composition.agent_ids):
            try:
                AgentClass = AgentRegistry.get(role)
            except KeyError:
                logger.warning("Role '%s' not found in registry, skipping.", role)
                continue

            tier: ModelTier = model_allocation.get(role)
            llm = self.llm_router.get_provider(tier)
            tools = tool_allocation.get(role)
            budget = token_budgets.get(role, 8_000)

            agent = AgentClass(
                role=role,
                agent_id=agent_id,
                llm=llm,
                tools=tools,
                token_budget=budget,
            )
            team.append(agent)
            logger.debug("Instantiated agent: %s (tier=%s tools=%s)", agent_id, tier.value, tools)

        return team
