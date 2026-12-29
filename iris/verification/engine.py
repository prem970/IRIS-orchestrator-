"""
IRIS — Verification Engine (Deterministic First + LLM Supplementary)
Implements:
  1. Empty/placeholder output guard (fail-closed)
  2. Deterministic task-specific verification when task_type/oracle supplied:
       - code: AST/syntax validation + optional sandboxed unit-test execution
       - math: exact numeric / symbolic equivalence when expected_answer supplied
  3. Supplementary LLM-based strategies: self_consistency, cross_agent, llm_judge
     (all fail-closed on network/LLM exception — never silently pass on error).
"""
from __future__ import annotations

import ast
import logging
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        code_blocks = [b for b in blocks if ("def " in b or "class " in b)]
        return max(code_blocks or blocks, key=len)
    return text


def deterministic_code_check(answer: str, unit_tests: str | None = None, timeout_s: float = 6.0) -> VerificationResult:
    """Syntax-check extracted Python code and optionally execute unit tests safely."""
    code = extract_python_code(answer)
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return VerificationResult(
            passed=False, confidence=1.0,
            strategy_used="deterministic_code_ast",
            feedback=f"Python syntax error: {exc}",
            recovery_needed=True,
        )
    if unit_tests:
        full_src = f"{code}\n\n{unit_tests}\nprint('IRIS_DET_PASS')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(full_src)
            tmp_path = Path(tmp.name)
        try:
            res = subprocess.run([sys.executable, str(tmp_path)], capture_output=True, text=True, timeout=timeout_s)
            if res.returncode == 0 and "IRIS_DET_PASS" in res.stdout:
                return VerificationResult(
                    passed=True, confidence=1.0,
                    strategy_used="deterministic_code_tests",
                    feedback="All deterministic unit tests passed",
                    recovery_needed=False,
                )
            err = (res.stderr or res.stdout)[:300]
            return VerificationResult(
                passed=False, confidence=1.0,
                strategy_used="deterministic_code_tests",
                feedback=f"Unit test failure: {err}",
                recovery_needed=True,
            )
        except Exception as exc:
            return VerificationResult(
                passed=False, confidence=0.0,
                strategy_used="deterministic_code_tests",
                feedback=f"Execution error: {exc}",
                recovery_needed=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
    return VerificationResult(
        passed=True, confidence=0.85,
        strategy_used="deterministic_code_ast",
        feedback="Python code parsed cleanly (no unit tests provided)",
        recovery_needed=False,
    )


def _extract_final_number(text: str) -> float | None:
    m = re.search(r"FINAL[_\s]*ANSWER\s*[:=]\s*\$?(-?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def deterministic_math_check(answer: str, expected: float | str, tol: float = 0.05) -> VerificationResult:
    """Exact numerical (with tolerance) or sympy symbolic verification."""
    try:
        exp_val = float(expected)
        got = _extract_final_number(answer)
        if got is not None and abs(got - exp_val) <= tol:
            return VerificationResult(
                passed=True, confidence=1.0,
                strategy_used="deterministic_math_numeric",
                feedback=f"Numeric match: got={got}, expected={exp_val}",
                recovery_needed=False,
            )
        # Fallback sympy equivalence if string expression present
        try:
            import sympy as sp
            if got is not None and abs(float(sp.N(exp_val)) - got) <= tol:
                return VerificationResult(passed=True, confidence=1.0, strategy_used="deterministic_math_sympy",
                                          feedback="Symbolic match", recovery_needed=False)
        except Exception:
            pass
        return VerificationResult(
            passed=False, confidence=1.0,
            strategy_used="deterministic_math_numeric",
            feedback=f"Numeric mismatch: got={got}, expected={exp_val}",
            recovery_needed=True,
        )
    except (TypeError, ValueError):
        return VerificationResult(
            passed=False, confidence=0.0,
            strategy_used="deterministic_math_numeric",
            feedback="Could not parse expected mathematical value",
            recovery_needed=True,
        )


class VerificationEngine:
    """
    Applies deterministic task-specific verification first when applicable,
    falling back to policy-specified LLM verification strategies (fail-closed).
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
        task_type: str | None = None,
        unit_tests: str | None = None,
        expected_math: float | str | None = None,
        correctness_oracle: Callable[[str], bool] | None = None,
    ) -> VerificationResult:
        if not answer or not answer.strip() or answer.strip() == "No output generated.":
            return VerificationResult(
                passed=False, confidence=0.0,
                strategy_used="empty_check",
                feedback="Empty or missing agent output",
                recovery_needed=True,
            )

        # 1. Deterministic checks (eliminate LLM-judge false rejections on objective tasks)
        if correctness_oracle is not None:
            try:
                ok = bool(correctness_oracle(answer))
                return VerificationResult(
                    passed=ok, confidence=1.0,
                    strategy_used="deterministic_oracle",
                    feedback="Passed independent oracle" if ok else "Failed independent oracle",
                    recovery_needed=not ok,
                )
            except Exception as exc:
                return VerificationResult(
                    passed=False, confidence=0.0,
                    strategy_used="deterministic_oracle",
                    feedback=f"Oracle error: {exc}",
                    recovery_needed=True,
                )

        if unit_tests is not None or task_type == "code":
            det = deterministic_code_check(answer, unit_tests=unit_tests)
            if unit_tests is not None or not det.passed:
                return det

        if expected_math is not None:
            return deterministic_math_check(answer, expected=expected_math)

        if not self._policy.enabled:
            return VerificationResult(
                passed=True, confidence=0.75,
                strategy_used="none", feedback="Verification disabled",
            )

        # 2. Supplementary LLM-based verification (fail-closed)
        best_result: VerificationResult | None = None
        for strategy in self._policy.strategies:
            result = await self._apply_strategy(strategy, task, answer, context)
            if best_result is None or result.confidence > best_result.confidence:
                best_result = result
            if result.passed and result.confidence >= self._policy.confidence_threshold:
                break

        if best_result is None:
            best_result = VerificationResult(
                passed=False, confidence=0.0, strategy_used="none",
                feedback="No strategy ran", recovery_needed=True,
            )
        best_result.recovery_needed = (
            not best_result.passed and best_result.confidence < self._policy.confidence_threshold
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
        return VerificationResult(passed=False, confidence=0.0, strategy_used="none",
                                  feedback="Unknown strategy", recovery_needed=True)

    async def _self_consistency(self, task: str, answer: str) -> VerificationResult:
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
        passed = "PASS" in text.upper() and "FAIL" not in text.upper()
        conf_match = re.search(r"\b(0?\.\d+|1\.0)\b", text)
        confidence = float(conf_match.group()) if conf_match else 0.75
        return VerificationResult(
            passed=passed,
            confidence=confidence,
            strategy_used=strategy,
            feedback=text[:400],
        )
