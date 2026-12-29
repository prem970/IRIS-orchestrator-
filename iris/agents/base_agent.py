"""
IRIS — Abstract Base Agent
All IRIS agents implement this interface.
"""
from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from iris.models.base import AbstractLLMProvider
    from iris.communication.message import Message


@dataclass
class AgentCapability:
    """Declares what a role can do — used by selector and registry."""
    role: str
    description: str
    supported_task_types: list[str]
    required_tools: list[str]
    preferred_model_tier: str = "default"   # fast | default | strong


@dataclass
class AgentResult:
    """Output produced by an agent for a given round."""
    agent_id: str
    role: str
    round_num: int
    content: str
    confidence: float = 0.8
    tokens_used: int = 0
    latency_seconds: float = 0.0
    success: bool = True
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class BaseAgent(ABC):
    """Abstract IRIS agent."""

    def __init__(
        self,
        role: str,
        agent_id: str | None = None,
        llm: "AbstractLLMProvider | None" = None,
        tools: list[str] | None = None,
        token_budget: int = 8_000,
    ):
        self.role = role
        self.agent_id = agent_id or f"{role}_{uuid.uuid4().hex[:8]}"
        self.llm = llm
        self.tools = tools or []
        self.token_budget = token_budget
        self._message_history: list[Any] = []

    @property
    @abstractmethod
    def capability(self) -> AgentCapability:
        """Declare this agent's capabilities."""

    @abstractmethod
    async def execute(
        self,
        task: str,
        context: dict[str, Any],
        round_num: int = 0,
    ) -> AgentResult:
        """Execute one round of work."""

    def receive_message(self, message: "Message") -> None:
        self._message_history.append(message)

    def get_system_prompt(self) -> str:
        return (
            f"You are a specialized {self.role} agent in the IRIS multi-agent system.\n"
            f"{self.capability.description}\n"
            "Be concise, accurate, and focused on your specific role.\n"
            "Format your response clearly so other agents can use your output."
        )

    def _build_context_str(self, context: dict[str, Any]) -> str:
        parts = []
        if context.get("previous_results"):
            parts.append("=== Previous Agent Outputs ===")
            for res in context["previous_results"]:
                parts.append(f"[{res['role']}]: {res['content'][:500]}")
        if context.get("task_plan"):
            parts.append(f"=== Task Plan ===\n{context['task_plan']}")
        return "\n\n".join(parts)
