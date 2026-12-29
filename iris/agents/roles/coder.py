"""IRIS — Coder Agent"""
from __future__ import annotations
import time
from typing import Any
from iris.agents.base_agent import AgentCapability, AgentResult, BaseAgent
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

    async def execute(self, task: str, context: dict[str, Any], round_num: int = 0) -> AgentResult:
        t0 = time.time()
        ctx_str = self._build_context_str(context)
        prompt = (
            f"{self.get_system_prompt()}\n\n"
            f"Task:\n{task}\n\n{ctx_str}\n\n"
            f"Round {round_num}: Act as a Senior Production AI Engineer. Write fully functional, complete, production-ready code "
            "(whether it is a CRUD web app, HTML/CSS/JS website, Excel generator, PDF report script, or API backend). "
            "IMPORTANT: Do NOT use placeholders, shortened code snippets, or '# TODO'. Write out full working imports, data schemas, functions, and runnable code."
        )
        content, tokens, success, error = "", 0, True, None
        if self.llm:
            try:
                resp = await self.llm.complete(prompt, max_tokens=min(self.token_budget, 2000))
                content, tokens = resp.content, resp.tokens_used
            except Exception as exc:
                error, success = str(exc), False
                content = f"[Coder error: {exc}]"
        else:
            content = (
                f"[STUB] Code for: '{task[:80]}'\n```python\ndef solution():\n"
                "    # Implementation here\n    pass\n```"
            )
        return AgentResult(agent_id=self.agent_id, role=self.role, round_num=round_num,
                           content=content, tokens_used=tokens, latency_seconds=time.time() - t0,
                           success=success, error=error)
