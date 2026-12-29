"""
IRIS — Agent Registry
Maps role names to agent classes and their capabilities.
"""
from __future__ import annotations

import logging
from typing import Type

from iris.agents.base_agent import AgentCapability, BaseAgent

logger = logging.getLogger(__name__)


class AgentRegistry:
    """
    Singleton registry of all available agent roles.
    Agents register themselves via @AgentRegistry.register().
    """
    _registry: dict[str, Type[BaseAgent]] = {}
    _capabilities: dict[str, AgentCapability] = {}

    @classmethod
    def register(cls, role: str):
        """Class decorator to register an agent implementation."""
        def decorator(agent_cls: Type[BaseAgent]) -> Type[BaseAgent]:
            cls._registry[role] = agent_cls
            # Instantiate capability from a dummy instance (no LLM needed)
            try:
                dummy = agent_cls.__new__(agent_cls)
                dummy.role = role
                dummy.agent_id = "dummy"
                dummy.llm = None
                dummy.tools = []
                dummy.token_budget = 0
                dummy._message_history = []
                cls._capabilities[role] = dummy.capability
            except Exception as exc:
                logger.warning("Could not read capability for %s: %s", role, exc)
            return agent_cls
        return decorator

    @classmethod
    def get(cls, role: str) -> Type[BaseAgent]:
        if role not in cls._registry:
            raise KeyError(f"No agent registered for role '{role}'. "
                           f"Available: {list(cls._registry.keys())}")
        return cls._registry[role]

    @classmethod
    def capability(cls, role: str) -> AgentCapability | None:
        return cls._capabilities.get(role)

    @classmethod
    def all_roles(cls) -> list[str]:
        return list(cls._registry.keys())

    @classmethod
    def all_capabilities(cls) -> list[AgentCapability]:
        return list(cls._capabilities.values())

    @classmethod
    def roles_for_task_type(cls, task_type: str) -> list[str]:
        """Return roles that support the given task type."""
        return [
            role
            for role, cap in cls._capabilities.items()
            if task_type in cap.supported_task_types or "general" in cap.supported_task_types
        ]
