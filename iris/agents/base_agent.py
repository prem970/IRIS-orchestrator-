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


MAX_INPUT_CHARS = 2000

MODE_INSTRUCTIONS = {
    "plan": "Give a short plan (at most 5 lines) for solving the task. Do not solve it.",
    "solve": (
        "Solve the task. Be concise. Follow the task's output format exactly. "
        "For code, reply with one ```python block. For math, end with FINAL_ANSWER: <number>."
    ),
    "review": (
        "Check the current solution. If it is correct, reply with exactly APPROVE. "
        "Otherwise reply with the complete corrected solution in the same output format."
    ),
    "synthesize": "Write the final answer from the current solution and notes. Be complete and concise.",
}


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

    max_output_tokens: int = 4096

    async def execute(
        self,
        task: str,
        context: dict[str, Any],
        round_num: int = 0,
    ) -> AgentResult:
        """
        One LLM call. context keys:
          mode      plan | solve | review | synthesize
          inputs    [(role, content)] delivered by the communication policy
          solution  current candidate answer (review / revise / synthesize)
          feedback  why the previous answer was rejected (revise)
        """
        t0 = time.time()
        mode = context.get("mode", "solve")
        content, tokens, success, error = "", 0, True, None
        if self.llm:
            try:
                resp = await self.llm.complete(
                    self.build_prompt(task, context),
                    max_tokens=min(self.token_budget, self.max_output_tokens),
                    temperature=0.2,
                )
                content, tokens = resp.content or "", resp.tokens_used
                if not content.strip():
                    success, error = False, "empty model response"
            except Exception as exc:
                error, success = str(exc), False
        else:
            content = f"[STUB] {self.role} ({mode}): {task[:80]}"
        return AgentResult(
            agent_id=self.agent_id, role=self.role, round_num=round_num,
            content=content, tokens_used=tokens, latency_seconds=time.time() - t0,
            success=success, error=error,
        )

    def build_prompt(self, task: str, context: dict[str, Any]) -> str:
        mode = context.get("mode", "solve")
        parts = [f"You are the {self.role} agent. {MODE_INSTRUCTIONS[mode]}", f"Task:\n{task}"]
        for role, text in context.get("inputs", []):
            parts.append(f"Notes from {role}:\n{text[:MAX_INPUT_CHARS]}")
        if context.get("solution"):
            parts.append(f"Current solution:\n{context['solution']}")
        if context.get("feedback"):
            parts.append(f"It was rejected because:\n{context['feedback'][:600]}")
        return "\n\n".join(parts)

    def receive_message(self, message: "Message") -> None:
        self._message_history.append(message)
