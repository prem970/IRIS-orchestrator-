"""IRIS — Planner Agent"""
from __future__ import annotations
import time
from typing import Any
from iris.agents.base_agent import AgentCapability, AgentResult, BaseAgent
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

    async def execute(self, task: str, context: dict[str, Any], round_num: int = 0) -> AgentResult:
        t0 = time.time()
        system = self.get_system_prompt()
        ctx_str = self._build_context_str(context)

        prompt = (
            f"{system}\n\n"
            f"Task:\n{task}\n\n"
            f"{ctx_str}\n\n"
            f"Round {round_num}: Decompose the task into numbered sub-tasks. "
            "For each sub-task specify: what needs to be done, which agent role should do it, "
            "and what output is expected. Then provide the initial approach."
        )

        content = ""
        tokens = 0
        success = True
        error = None

        if self.llm:
            try:
                resp = await self.llm.complete(prompt, max_tokens=min(self.token_budget, 1500))
                content = resp.content
                tokens = resp.tokens_used
            except Exception as exc:
                error = str(exc)
                success = False
                content = f"[Planner error: {exc}]"
        else:
            content = (
                f"[STUB] Planner decomposing task: '{task[:100]}'\n"
                "Sub-tasks:\n1. Analyze requirements\n2. Gather information\n"
                "3. Synthesize answer\n4. Verify result"
            )

        return AgentResult(
            agent_id=self.agent_id,
            role=self.role,
            round_num=round_num,
            content=content,
            tokens_used=tokens,
            latency_seconds=time.time() - t0,
            success=success,
            error=error,
        )
