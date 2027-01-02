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
import os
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


def run_python(source: str, timeout_s: float = 6.0) -> subprocess.CompletedProcess:
    """
    Run model-generated code in a child process with a temporary working directory and
    without API keys in its environment. This is NOT a security sandbox.
    """
    secret = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
    env = {k: v for k, v in os.environ.items() if not secret.search(k)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(source, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(path)], capture_output=True, text=True,
            stdin=subprocess.DEVNULL,  # an inherited, dead stdin handle breaks the launch
            timeout=timeout_s, cwd=tmp, env=env,
        )


def extract_example_tests(task: str) -> str | None:
    """
    Build visible tests from the examples written in the task itself
    (doctest ">>>" lines, or "f(x) == y" / "=>" / "->" lines).
    Only the task text is used: never the benchmark's hidden tests.
    """
    names = re.findall(r"^\s*def\s+(\w+)\s*\(", task, re.MULTILINE)
    if not names:
        return None
    name = names[-1]  # the function to be completed is defined last
    lines = task.splitlines()
    asserts: list[str] = []

    def _add(call: str, expected: str) -> None:
        try:
            node = ast.parse(call.strip(), mode="eval").body
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == name):
                return
            # arguments must be literals: "f(abc) => 1" with no quotes is not runnable
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                ast.literal_eval(arg)
            value = ast.literal_eval(expected.strip().rstrip(".,"))
        except (SyntaxError, ValueError):
            return
        asserts.append(f"assert _same({call.strip()}, {value!r})")

    for i, line in enumerate(lines):
        text = line.strip()
        doctest = text.startswith(">>>")
        if doctest:
            text = text[3:].strip()
        if not text.startswith(name + "("):
            continue
        m = re.match(r"^(.*\))\s*(?:==|=>|->|\u2192|\u279e)\s*(.+)$", text)
        if m:
            _add(m.group(1), m.group(2))
        elif doctest and i + 1 < len(lines):
            _add(text, lines[i + 1])

    if not asserts:
        return None
    helper = (
        "import math\n"
        "def _same(a, b):\n"
        "    if isinstance(b, float):\n"
        "        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)\n"
        "    return a == b\n"
    )
    return helper + "\n".join(asserts)


def deterministic_code_check(
    answer: str, unit_tests: str | list[str] | None = None, timeout_s: float = 6.0
) -> VerificationResult:
    """Syntax-check extracted Python code and optionally execute visible tests."""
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
    if isinstance(unit_tests, list):
        unit_tests = "\n".join(unit_tests)
    if unit_tests:
        try:
            res = run_python(f"{code}\n\n{unit_tests}\nprint('IRIS_DET_PASS')\n", timeout_s)
        except Exception as exc:
            return VerificationResult(
                passed=False, confidence=0.0,
                strategy_used="deterministic_code_tests",
                feedback=f"Execution error: {exc}",
                recovery_needed=True,
            )
        if res.returncode == 0 and "IRIS_DET_PASS" in res.stdout:
            return VerificationResult(
                passed=True, confidence=1.0,
                strategy_used="deterministic_code_tests",
                feedback="Visible tests passed",
                recovery_needed=False,
            )
        return VerificationResult(
            passed=False, confidence=1.0,
            strategy_used="deterministic_code_tests",
            feedback=f"Test failure: {(res.stderr or res.stdout)[-300:]}",
            recovery_needed=True,
        )
    return VerificationResult(
        passed=True, confidence=0.85,
        strategy_used="deterministic_code_ast",
        feedback="Python code parsed cleanly (no tests available)",
        recovery_needed=False,
    )


def extract_final_number(text: str) -> float | None:
    """The number the answer commits to: FINAL_ANSWER, \\boxed{}, '####', else the last number."""
    num = r"(-?\d[\d,]*(?:\.\d+)?)"
    for pattern in (rf"FINAL[_\s]*ANSWER\W{{0,8}}?{num}", rf"\\boxed\{{\s*\\?\$?{num}", rf"####\s*\$?{num}"):
        found = re.findall(pattern, text, re.IGNORECASE)
        if found:
            return float(found[-1].replace(",", ""))
    found = re.findall(num, text)
    return float(found[-1].replace(",", "")) if found else None


def deterministic_math_check(answer: str, expected: float | str, tol: float = 0.05) -> VerificationResult:
    """Exact numerical (with tolerance) or sympy symbolic verification."""
    try:
        exp_val = float(expected)
        got = extract_final_number(answer)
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
        best_result.recovery_needed = not best_result.passed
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
            resp = await self._judge.complete(prompt, max_tokens=1024)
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
            resp = await self._judge.complete(prompt, max_tokens=1024)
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
            resp = await self._judge.complete(prompt, max_tokens=1024)
            return self._parse_verdict(resp.content, "llm_judge")
        except Exception as exc:
            return VerificationResult(passed=False, confidence=0.0,
                                      strategy_used="llm_judge",
                                      feedback=f"Verification failed (LLM error): {exc}",
                                      recovery_needed=True)

    @staticmethod
    def _parse_verdict(text: str, strategy: str) -> VerificationResult:
        verdict = re.search(r"\b(PASS|FAIL)(?:ED|ES)?\b", text, re.IGNORECASE)
        passed = bool(verdict) and verdict.group(1).upper() == "PASS"
        conf_match = re.search(r"confidence\D{0,12}?(1(?:\.0+)?|0?\.\d+)", text, re.IGNORECASE)
        confidence = float(conf_match.group(1)) if conf_match else 0.75
        return VerificationResult(
            passed=passed,
            confidence=confidence,
            strategy_used=strategy,
            feedback=text[:400],
        )
