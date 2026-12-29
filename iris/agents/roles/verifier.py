"""IRIS — Verifier Agent"""
from __future__ import annotations
import time
from typing import Any
from iris.agents.base_agent import AgentCapability, AgentResult, BaseAgent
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

    async def execute(self, task: str, context: dict[str, Any], round_num: int = 0) -> AgentResult:
        t0 = time.time()
        ctx_str = self._build_context_str(context)
        prompt = (
            f"{self.get_system_prompt()}\n\n"
            f"Original Task:\n{task}\n\n{ctx_str}\n\n"
            f"Round {round_num}: Verify the above outputs. For each:\n"
            "1. Check correctness and completeness\n"
            "2. Identify any errors or gaps\n"
            "3. Assign a confidence score (0.0–1.0)\n"
            "4. Provide a PASS/FAIL verdict with reasoning"
        )
        content, tokens, success, error = "", 0, True, None
        if self.llm:
            try:
                resp = await self.llm.complete(prompt, max_tokens=min(self.token_budget, 800))
                content, tokens = resp.content, resp.tokens_used
            except Exception as exc:
                error, success = str(exc), False
                content = f"[Verifier error: {exc}]"
        else:
            content = "[STUB] Verification result: PASS | Confidence: 0.85\nNo critical errors found."

        # Extract confidence from response
        confidence = 0.85
        import re
        match = re.search(r"[Cc]onfidence[:\s]+(0?\.\d+|1\.0)", content)
        if match:
            confidence = float(match.group(1))

        return AgentResult(agent_id=self.agent_id, role=self.role, round_num=round_num,
                           content=content, confidence=confidence, tokens_used=tokens,
                           latency_seconds=time.time() - t0, success=success, error=error)
