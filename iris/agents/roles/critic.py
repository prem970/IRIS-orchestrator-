"""IRIS — Critic Agent"""
from __future__ import annotations
import time
from typing import Any
from iris.agents.base_agent import AgentCapability, AgentResult, BaseAgent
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

    async def execute(self, task: str, context: dict[str, Any], round_num: int = 0) -> AgentResult:
        t0 = time.time()
        ctx_str = self._build_context_str(context)
        prompt = (
            f"{self.get_system_prompt()}\n\n"
            f"Original Task:\n{task}\n\n{ctx_str}\n\n"
            f"Round {round_num}: Act as a critical reviewer. Identify:\n"
            "1. Logical errors or faulty assumptions\n"
            "2. Missing edge cases\n"
            "3. Incomplete or incorrect information\n"
            "4. Specific improvements needed\n"
            "Be specific and constructive. Score overall quality (0-10)."
        )
        content, tokens, success, error = "", 0, True, None
        if self.llm:
            try:
                resp = await self.llm.complete(prompt, max_tokens=min(self.token_budget, 800))
                content, tokens = resp.content, resp.tokens_used
            except Exception as exc:
                error, success = str(exc), False
                content = f"[Critic error: {exc}]"
        else:
            content = "[STUB] Critique:\n- No major logical flaws found\n- Consider edge case X\n- Quality score: 7/10"
        return AgentResult(agent_id=self.agent_id, role=self.role, round_num=round_num,
                           content=content, tokens_used=tokens, latency_seconds=time.time() - t0,
                           success=success, error=error)
