"""IRIS — Researcher Agent"""
from __future__ import annotations
import time
from typing import Any
from iris.agents.base_agent import AgentCapability, AgentResult, BaseAgent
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

    async def execute(self, task: str, context: dict[str, Any], round_num: int = 0) -> AgentResult:
        t0 = time.time()
        ctx_str = self._build_context_str(context)
        prompt = (
            f"{self.get_system_prompt()}\n\n"
            f"Task:\n{task}\n\n{ctx_str}\n\n"
            f"Round {round_num}: Research and gather all relevant information. "
            "Provide cited facts, key findings, and structured knowledge relevant to the task."
        )
        content, tokens, success, error = "", 0, True, None
        if self.llm:
            try:
                resp = await self.llm.complete(prompt, max_tokens=min(self.token_budget, 1200))
                content, tokens = resp.content, resp.tokens_used
            except Exception as exc:
                error, success = str(exc), False
                content = f"[Researcher error: {exc}]"
        else:
            content = f"[STUB] Research findings for: '{task[:80]}'\n- Key fact 1\n- Key fact 2\n- Analysis"
        return AgentResult(agent_id=self.agent_id, role=self.role, round_num=round_num,
                           content=content, tokens_used=tokens, latency_seconds=time.time() - t0,
                           success=success, error=error)
