"""
IRIS — Verification Engine
Implements 3 verification strategies and orchestrates recovery on failure.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from iris.core.orchestration import VerificationPolicy, VerificationStrategy
from iris.models.base import AbstractLLMProvider

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    passed: bool
    confidence: float
    strategy_used: str
    feedback: str
    recovery_needed: bool = False


class VerificationEngine:
    """
    Applies the policy-specified verification strategies to an agent output.
    """

    def __init__(
        self,
        policy: VerificationPolicy,
        judge_llm: AbstractLLMProvider | None = None,
    ):
        self._policy = policy
        self._judge = judge_llm

    async def verify(
        self,
        task: str,
        answer: str,
        context: str = "",
    ) -> VerificationResult:
        if not answer or not answer.strip() or answer.strip() == "No output generated.":
            return VerificationResult(
                passed=False, confidence=0.0,
                strategy_used="empty_check",
                feedback="Empty or missing agent output",
                recovery_needed=True,
            )
        if not self._policy.enabled:
            return VerificationResult(
                passed=True, confidence=0.75,
                strategy_used="none", feedback="Verification disabled"
            )

        best_result: VerificationResult | None = None

        for strategy in self._policy.strategies:
            result = await self._apply_strategy(strategy, task, answer, context)
            if best_result is None or result.confidence > best_result.confidence:
                best_result = result
            if result.passed and result.confidence >= self._policy.confidence_threshold:
                break  # Early exit on confident pass

        if best_result is None:
            best_result = VerificationResult(
                passed=False, confidence=0.0, strategy_used="none", feedback="No strategy ran"
            )

        best_result.recovery_needed = (
            not best_result.passed
            and best_result.confidence < self._policy.confidence_threshold
        )
        return best_result

    async def _apply_strategy(
        self,
        strategy: VerificationStrategy,
        task: str,
        answer: str,
        context: str,
    ) -> VerificationResult:
        if strategy == VerificationStrategy.SELF_CONSISTENCY:
            return await self._self_consistency(task, answer)
        elif strategy == VerificationStrategy.CROSS_AGENT:
            return await self._cross_agent(task, answer, context)
        elif strategy == VerificationStrategy.LLM_JUDGE:
            return await self._llm_judge(task, answer)
        return VerificationResult(passed=True, confidence=0.7,
                                  strategy_used="none", feedback="Unknown strategy")

    async def _self_consistency(self, task: str, answer: str) -> VerificationResult:
        """Check if the answer is internally consistent."""
        if self._judge is None:
            return VerificationResult(passed=True, confidence=0.75,
                                      strategy_used="self_consistency",
                                      feedback="Self-consistency assumed (no LLM)")
        prompt = (
            f"Task: {task}\nAnswer: {answer}\n\n"
            "Is this answer internally consistent and complete? "
            "Reply with: PASS or FAIL, confidence (0.0-1.0), brief reason."
        )
        try:
            resp = await self._judge.complete(prompt, max_tokens=200)
            return self._parse_verdict(resp.content, "self_consistency")
        except Exception as exc:
            return VerificationResult(passed=False, confidence=0.0,
                                      strategy_used="self_consistency",
                                      feedback=f"Verification failed (LLM error): {exc}",
                                      recovery_needed=True)

    async def _cross_agent(self, task: str, answer: str, context: str) -> VerificationResult:
        """Have a verifier agent independently evaluate the answer."""
        if self._judge is None:
            return VerificationResult(passed=True, confidence=0.80,
                                      strategy_used="cross_agent",
                                      feedback="Cross-agent assumed (no LLM)")
        prompt = (
            f"Task: {task}\nContext: {context[:500]}\nAnswer: {answer}\n\n"
            "As an independent reviewer, evaluate this answer for correctness. "
            "Reply: PASS or FAIL, confidence (0.0-1.0), key issues or confirmations."
        )
        try:
            resp = await self._judge.complete(prompt, max_tokens=300)
            return self._parse_verdict(resp.content, "cross_agent")
        except Exception as exc:
            return VerificationResult(passed=False, confidence=0.0,
                                      strategy_used="cross_agent",
                                      feedback=f"Verification failed (LLM error): {exc}",
                                      recovery_needed=True)

    async def _llm_judge(self, task: str, answer: str) -> VerificationResult:
        """LLM-judge evaluation of quality and correctness."""
        if self._judge is None:
            return VerificationResult(passed=True, confidence=0.85,
                                      strategy_used="llm_judge",
                                      feedback="LLM judge assumed (no LLM)")
        prompt = (
            f"You are a rigorous quality judge.\nTask: {task}\nAnswer: {answer}\n\n"
            "Rate this answer:\n1. PASS or FAIL\n2. Confidence (0.0-1.0)\n"
            "3. Quality score (0-10)\n4. Main strengths and weaknesses"
        )
        try:
            resp = await self._judge.complete(prompt, max_tokens=400)
            return self._parse_verdict(resp.content, "llm_judge")
        except Exception as exc:
            return VerificationResult(passed=False, confidence=0.0,
                                      strategy_used="llm_judge",
                                      feedback=f"Verification failed (LLM error): {exc}",
                                      recovery_needed=True)

    @staticmethod
    def _parse_verdict(text: str, strategy: str) -> VerificationResult:
        import re
        passed = "PASS" in text.upper() and "FAIL" not in text.upper()
        conf_match = re.search(r"\b(0?\.\d+|1\.0)\b", text)
        confidence = float(conf_match.group()) if conf_match else 0.75
        return VerificationResult(
            passed=passed,
            confidence=confidence,
            strategy_used=strategy,
            feedback=text[:400],
        )
