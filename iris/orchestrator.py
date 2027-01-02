"""
IRIS — Main Orchestrator
Coordinates: Policy -> Agents (topology-ordered) -> Verification / Escalation -> Memory

Execution modes (PolicyConfig.execution_mode):
  cascade : one solver call first; the policy's team runs only if verification fails
  team    : the policy's full team runs, then verification / retry

Validity rule: nothing the runtime uses to verify, retry or choose an answer may come
from the benchmark's ground truth. `correctness_oracle` is called once, on the final
answer, for scoring only.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Callable

from iris.agents.base_agent import AgentResult, BaseAgent

from iris.agents.selector import AgentSelector
from iris.communication.controller import CommunicationController
from iris.communication.message import Message
from iris.core.cost_accounting import CostLedger
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics
from iris.core.orchestration import ModelTier, StoppingMode, TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.memory.reflection import ReflectionEngine
from iris.memory.retriever import ExperienceRetriever
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace
from iris.models.base import AbstractLLMProvider, LLMResponse
from iris.models.router import ModelRouter
from iris.stopping.controller import StoppingController
from iris.topology.graph import AgentGraph
from iris.verification.engine import (
    VerificationEngine,
    VerificationResult,
    deterministic_code_check,
    extract_example_tests,
    extract_final_number,
)
from iris.verification.recovery import RecoveryOrchestrator

logger = logging.getLogger(__name__)


class _MeteredLLM(AbstractLLMProvider):
    """Records the real token usage of every call into the task's CostLedger."""

    def __init__(self, inner: Any, ledger: CostLedger, category: str, actor: str, tier: ModelTier):
        self._inner, self._ledger = inner, ledger
        self.category, self._actor, self._tier = category, actor, tier

    async def complete(self, prompt: str, max_tokens: int = 1024,
                       temperature: float = 0.7, stop: list[str] | None = None) -> LLMResponse:
        t0 = time.time()
        resp = await self._inner.complete(prompt, max_tokens=max_tokens, temperature=temperature, stop=stop)
        pt, ct = resp.prompt_tokens, resp.completion_tokens
        if not pt and not ct:
            pt = int(resp.tokens_used * 0.65)
            ct = resp.tokens_used - pt
        self._ledger.record(self.category, self._actor, self._tier, pt, ct,
                            resp.cost_usd or None, latency_s=time.time() - t0)
        return resp

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return self._inner.estimate_cost(prompt_tokens, completion_tokens)

    def model_name(self) -> str:
        return self._inner.model_name()


def _pick_solver(team: list[BaseAgent], task_type: str) -> BaseAgent:
    """The agent that writes the answer."""
    preferred = {
        "code": ["coder", "planner"],
        "math": ["researcher", "planner"],
    }.get(task_type, ["researcher", "planner"])
    by_role = {a.role: a for a in team}
    return next((by_role[r] for r in preferred if r in by_role), team[0])


def _is_solution(text: str, task_type: str) -> bool:
    if task_type == "code":
        return "```" in text or "def " in text
    if task_type == "math":
        return "FINAL_ANSWER" in text.upper().replace(" ", "_")
    return len(text.strip()) > 40


def _approves(text: str) -> bool:
    return text.lstrip(" *#`>\n").upper().startswith("APPROVE")


class _Run:
    """State of one task: team, communication, call log."""

    def __init__(self, task: str, task_type: str, team: list[BaseAgent],
                 comm: CommunicationController, visible_tests: Any):
        self.task, self.task_type, self.team, self.comm = task, task_type, team, comm
        self.visible_tests = visible_tests
        self.solver = _pick_solver(team, task_type)
        self.results: list[AgentResult] = []
        self.errors: list[str] = []
        self.math_votes: list[tuple[float, str]] = []
        self.passes = 0

    async def call(self, agent: BaseAgent, context: dict[str, Any],
                   category: str = "agent") -> str | None:
        """Run one agent; returns None if the call failed."""
        if isinstance(agent.llm, _MeteredLLM):
            agent.llm.category = category
        res = await agent.execute(self.task, context, self.passes)
        if not res.success:
            self.errors.append(f"{agent.role}: {res.error}")
            logger.error("Agent %s failed: %s", agent.agent_id, res.error)
            return None
        self.results.append(res)
        return res.content

    async def deliver(self, outputs: list[tuple[BaseAgent, str]],
                      recipient: BaseAgent) -> list[tuple[str, str]]:
        """Earlier outputs that the topology + communication policy let `recipient` read."""
        inputs = []
        for sender, content in outputs:
            msg = Message(
                sender_id=sender.agent_id, sender_role=sender.role,
                recipient_id=recipient.agent_id, recipient_role=recipient.role,
                content=content, round_num=self.passes, relevance_score=0.8,
            )
            if await self.comm.send(msg):
                recipient.receive_message(msg)
                inputs.append((sender.role, content))
        return inputs

    async def team_pass(self, solution: str, feedback: str, category: str = "agent") -> tuple[str, bool]:
        """advisors -> solver -> reviewers -> summarizer. Returns (solution, approved)."""
        reviewers = [a for a in self.team if a.role in ("verifier", "critic") and a is not self.solver]
        summarizer = next((a for a in self.team if a.role == "summarizer" and a is not self.solver), None)
        advisors = [a for a in self.team if a is not self.solver and a not in reviewers and a is not summarizer]
        outputs: list[tuple[BaseAgent, str]] = []

        for agent in advisors:
            note = await self.call(agent, {"mode": "plan", "inputs": await self.deliver(outputs, agent)}, category)
            if note:
                outputs.append((agent, note))

        answer = await self.call(self.solver, {
            "mode": "solve", "inputs": await self.deliver(outputs, self.solver),
            "solution": solution if feedback else "", "feedback": feedback,
        }, category)
        if answer:
            solution = answer
            outputs.append((self.solver, answer))

        verdicts: list[bool] = []
        for agent in reviewers:
            if not solution:
                break
            # the solver's output is already passed as `solution`
            notes = [o for o in outputs if o[0] is not self.solver]
            reply = await self.call(agent, {
                "mode": "review", "inputs": await self.deliver(notes, agent), "solution": solution,
            }, category)
            if reply is None:
                continue
            verdicts.append(_approves(reply))
            if not verdicts[-1]:
                if _is_solution(reply, self.task_type) and not self._breaks_tests(solution, reply):
                    solution = reply
                outputs.append((agent, reply))

        if summarizer and solution and self.task_type not in ("code", "math"):
            final = await self.call(summarizer, {
                "mode": "synthesize", "inputs": await self.deliver(
                    [o for o in outputs if o[0] is not self.solver], summarizer),
                "solution": solution,
            }, category)
            solution = final or solution

        self.passes += 1
        return solution, bool(verdicts) and all(verdicts)

    def _breaks_tests(self, current: str, proposed: str) -> bool:
        """True if a reviewer's rewrite fails visible tests that the current code passes."""
        if self.task_type != "code" or not self.visible_tests:
            return False
        return (deterministic_code_check(current, self.visible_tests).passed
                and not deterministic_code_check(proposed, self.visible_tests).passed)

    async def check(self, answer: str, engine: VerificationEngine, enabled: bool) -> tuple[str, VerificationResult]:
        """Verify without ground truth. May return a better-supported answer (math vote)."""
        if not answer.strip():
            return answer, VerificationResult(False, 0.0, "empty_check", "Empty or missing agent output", True)
        if not enabled:
            return answer, VerificationResult(True, 0.0, "none", "Verification disabled")

        if self.task_type == "code" and self.visible_tests:
            return answer, deterministic_code_check(answer, self.visible_tests)

        if self.task_type == "math":
            number = extract_final_number(answer)
            if number is None:
                return answer, VerificationResult(False, 0.0, "self_agreement", "No final number given", True)
            if not self.math_votes:  # one independent second attempt
                second = await self.call(self.solver, {"mode": "solve"}, "verification")
                other = extract_final_number(second) if second else None
                if other is not None:
                    self.math_votes.append((other, second))
            self.math_votes.append((number, answer))
            support = [sum(abs(v - w) <= 1e-6 for w, _ in self.math_votes) for v, _ in self.math_votes]
            best = max(range(len(support)), key=lambda i: (support[i], i))
            agreed = support[best] >= 2
            return self.math_votes[best][1], VerificationResult(
                agreed, support[best] / len(self.math_votes), "self_agreement",
                "Independent attempts agree" if agreed else
                "Independent attempts disagree: " + ", ".join(f"{v:g}" for v, _ in self.math_votes),
                not agreed,
            )

        return answer, await engine.verify(self.task, answer, task_type=self.task_type)


class IRISOrchestrator:
    """
    The main IRIS runtime.
    Coordinates: Policy -> Agent Team -> Communication -> Verification/Recovery -> Stopping -> Memory
    """

    def __init__(
        self,
        model_router: ModelRouter | None = None,
        experience_store: ExperienceStore | None = None,
        policy_config: PolicyConfig | None = None,
        variant: str = "B8-Full-IRIS",
        event_callback: Any = None,
        await_persistence: bool = True,
    ):
        self._router = model_router or ModelRouter()
        self._store = experience_store or ExperienceStore()
        self._retriever = ExperienceRetriever(self._store)
        self._policy_config = policy_config or PolicyConfig()
        self._variant = variant
        self._event_callback = event_callback
        self._await_persistence = await_persistence
        self._persist_lock = asyncio.Lock()
        self._pending_tasks: set[asyncio.Task] = set()

        default_llm = self._router.get_provider(ModelTier.DEFAULT)
        self._policy = IRISPolicy(
            config=self._policy_config,
            experience_retriever=self._retriever,
            llm_provider=default_llm,
        )
        self._scorer = MultiObjectiveScorer()
        # Reflections are never fed back into a prompt, so no LLM tokens are spent on them.
        self._reflection_engine = ReflectionEngine(llm=None)
        self._recovery = RecoveryOrchestrator()

    async def flush_persistence(self) -> None:
        """Await all pending background trace persistence tasks."""
        if self._pending_tasks:
            await asyncio.gather(*list(self._pending_tasks), return_exceptions=True)
            self._pending_tasks.clear()

    async def run(
        self,
        task: str,
        task_type: str = "general",
        constraints: dict[str, Any] | None = None,
        task_id: str | None = None,
        split: str = "train",
        allowed_splits: set[str] | None = None,
        persist_to_memory: bool | None = None,
        correctness_oracle: Callable[[str], bool] | None = None,
        unit_tests: str | list[str] | None = None,
        experiment_id: str = "",
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Execute a task through the full IRIS pipeline with strict leakage controls.

        `unit_tests` are tests the solver is allowed to see (never a benchmark's hidden
        tests). `correctness_oracle` only scores the final answer.
        """
        task_id = task_id or str(uuid.uuid4())
        constraints = constraints or {}
        t_start = time.time()
        ledger = CostLedger()

        # Default leakage-safe split policy: evaluation splits may ONLY retrieve from train
        if allowed_splits is None:
            effective_allowed_splits = {"train"} if split in ("val", "test", "ood_test") else {"train"}
        else:
            effective_allowed_splits = set(allowed_splits)
        # Never persist test / ood_test observations into retrieval store unless caller explicitly opts in
        should_persist = (split == "train") if persist_to_memory is None else bool(persist_to_memory)

        logger.info("IRIS starting task %s [%s | split=%s]", task_id, task_type, split)
        await self._emit("task_started", {"task_id": task_id, "task": task[:200], "split": split})

        state = TaskState(
            task_id=task_id,
            task_description=task,
            task_type=task_type,
            constraints=constraints,
        )

        # ── Policy decides orchestration action (strict split + temporal gate) ──
        action = await self._policy.decide(
            state,
            exclude_task_ids={task_id},
            allowed_splits=effective_allowed_splits,
            before_timestamp=t_start,
        )
        retrieved_ids = list(self._policy.last_retrieved_ids)
        await self._emit("policy_decided", {
            "task_id": task_id,
            "agents": action.agent_composition.roles,
            "topology": action.topology.topology_type.value,
            "rationale": action.rationale,
        })

        selector = AgentSelector(self._router)
        team = selector.build_team(
            composition=action.agent_composition,
            model_allocation=action.model_allocation,
            tool_allocation=action.tool_allocation,
            token_budgets=action.resource_allocation.per_agent_budgets,
        )
        for agent in team:
            agent.llm = _MeteredLLM(agent.llm, ledger, "agent", agent.role,
                                    action.model_allocation.get(agent.role))
            agent.max_output_tokens = (self._policy_config.max_output_tokens
                                       or max(2048, int(4096 * action.resource_allocation.budget_fraction)))

        graph = AgentGraph.from_config(action.topology, [a.agent_id for a in team])
        comm = CommunicationController(action.communication_policy, graph)
        stopper = StoppingController(action.stopping_policy, self._scorer)

        visible_tests = None
        if task_type == "code":
            visible_tests = unit_tests or extract_example_tests(task)
        run = _Run(task, task_type, team, comm, visible_tests)

        policy_v = action.verification_policy
        engine = VerificationEngine(policy_v, judge_llm=_MeteredLLM(
            self._router.get_provider(ModelTier.STRONG), ledger, "verification", "judge", ModelTier.STRONG))
        cascade = self._policy_config.execution_mode == "cascade"

        # ── First attempt ─────────────────────────────────────────────────────
        await self._emit("round_started", {"task_id": task_id, "round": 0})
        if cascade:
            answer = await run.call(run.solver, {"mode": "solve"}) or ""
            run.passes = 1
        else:
            answer, prev_metrics = "", None
            for round_num in range(action.stopping_policy.max_rounds):
                before = ledger.total_tokens
                answer, approved = await run.team_pass(answer, "" if round_num == 0 else "A reviewer did not approve.")
                metrics = TaskMetrics(task_id=task_id, success=bool(answer), total_tokens=ledger.total_tokens,
                                      cost_usd=ledger.total_cost_usd, latency_seconds=time.time() - t_start,
                                      agents_used=len(team), rounds=round_num + 1, variant=self._variant)
                self._scorer.score(metrics)
                if action.stopping_policy.mode != StoppingMode.FIXED:
                    if approved or not any(a.role in ("verifier", "critic") and a is not run.solver for a in team):
                        break
                    if stopper.should_stop(round_num, metrics, prev_metrics, 0.0, ledger.total_tokens - before)[0]:
                        break
                prev_metrics = metrics
        original_answer = answer
        final_answer, verification = await run.check(answer, engine, policy_v.enabled)

        # ── Escalation / recovery ─────────────────────────────────────────────
        recovery_attempts = 0
        recovered = False
        recovery_agent_role = ""
        recovered_answer = ""
        while (
            not verification.passed
            and policy_v.enabled
            and recovery_attempts < policy_v.max_recovery_attempts
        ):
            correction = await self._recovery.attempt_recovery(
                task=task, failed_answer=final_answer, verification_result=verification,
                context={}, attempt=recovery_attempts,
            )
            recovery_attempts += 1
            recovery_agent_role = run.solver.role
            await self._emit("round_started", {"task_id": task_id, "round": run.passes})
            candidate, _ = await run.team_pass(final_answer, correction, category="recovery")
            if not candidate:
                break
            recovered_answer = candidate
            final_answer, verification = await run.check(candidate, engine, policy_v.enabled)
            recovered = verification.passed

        # Ground truth is consulted only here, after the answer is final.
        ground_truth_correct: bool | None = (
            bool(correctness_oracle(final_answer)) if correctness_oracle is not None else None
        )
        task_success = ground_truth_correct if ground_truth_correct is not None else verification.passed
        state.verification_passed = verification.passed
        error_count = len(run.errors)
        agents_ran = len({r.agent_id for r in run.results})
        await self._emit("round_completed", {
            "task_id": task_id, "round": run.passes - 1, "tokens": ledger.total_tokens,
            "agent_results": [{"role": r.role, "content": r.content, "tokens": r.tokens_used} for r in run.results],
        })

        total_latency = time.time() - t_start
        comm_stats = comm.stats()

        final_metrics = TaskMetrics(
            task_id=task_id,
            success=task_success,
            quality_score=verification.confidence,
            total_tokens=ledger.total_tokens,
            prompt_tokens=ledger.total_prompt_tokens,
            completion_tokens=ledger.total_completion_tokens,
            cost_usd=ledger.total_cost_usd,
            latency_seconds=total_latency,
            total_messages=comm_stats["total_messages"],
            redundant_messages=comm_stats["pruned_messages"],
            communication_density=comm_stats["communication_density"],
            agents_used=agents_ran,
            agents_available=6,
            rounds=run.passes,
            verification_passed=verification.passed,
            recovery_attempts=recovery_attempts,
            recovered=recovered,
            error_count=error_count,
            variant=self._variant,
            extra={
                "ground_truth_correct": ground_truth_correct,
                "cost_ledger": ledger.to_summary(),
                "recovery_agent_role": recovery_agent_role,
            },
        )
        self._scorer.score(final_metrics)

        encoder = TaskEncoder()
        features = encoder.encode(task_id, task, constraints)

        trace = OrchestrationTrace(
            task_id=task_id,
            task_description=task,
            task_type=task_type,
            task_features_vector=features.to_vector().tolist(),
            split=split,
            action=action,
            success=final_metrics.success,
            quality_score=final_metrics.quality_score,
            total_tokens=final_metrics.total_tokens,
            prompt_tokens=final_metrics.prompt_tokens,
            completion_tokens=final_metrics.completion_tokens,
            cost_usd=final_metrics.cost_usd,
            latency_seconds=final_metrics.latency_seconds,
            total_messages=final_metrics.total_messages,
            agents_used=action.agent_composition.roles,
            rounds=final_metrics.rounds,
            verification_passed=final_metrics.verification_passed,
            recovery_attempts=recovery_attempts,
            recovered=recovered,
            error_count=error_count,
            composite_score=final_metrics.composite_score,
            experiment_id=experiment_id,
            seed=seed,
            retrieved_trace_ids=retrieved_ids,
            retrieved_splits=list(self._policy.last_retrieved_splits),
            retrieval_scores=list(self._policy.last_retrieval_scores),
            action_before_memory=dict(self._policy.last_action_before_memory),
            action_after_memory=dict(self._policy.last_action_after_memory),
            decision_changed_by_memory=bool(self._policy.last_decision_changed_by_memory),
            ground_truth_correct=ground_truth_correct,
            recovery_agent_role=recovery_agent_role,
            original_answer=original_answer,
            recovered_answer=recovered_answer,
            variant=self._variant,
        )

        if should_persist:
            if self._await_persistence:
                await self._reflect_and_store(trace)
            else:
                bg = asyncio.create_task(self._reflect_and_store(trace))
                self._pending_tasks.add(bg)
                bg.add_done_callback(self._pending_tasks.discard)

        await self._emit("task_completed", {
            "task_id": task_id,
            "success": final_metrics.success,
            "ground_truth_correct": ground_truth_correct,
            "verification_passed": verification.passed,
            "composite_score": final_metrics.composite_score,
            "tokens": ledger.total_tokens,
            "latency": total_latency,
        })

        return {
            "task_id": task_id,
            "answer": final_answer,
            "original_answer": original_answer,
            "recovered_answer": recovered_answer,
            "success": final_metrics.success,
            "ground_truth_correct": ground_truth_correct,
            "metrics": final_metrics,
            "cost_ledger": ledger.to_summary(),
            "verification": {
                "passed": verification.passed,
                "confidence": verification.confidence,
                "strategy": verification.strategy_used,
                "feedback": verification.feedback,
                "recovery_attempts": recovery_attempts,
                "recovery_agent_role": recovery_agent_role,
                "recovered": recovered,
            },
            "orchestration": {
                "agents": action.agent_composition.roles,
                "topology": action.topology.topology_type.value,
                "rounds": final_metrics.rounds,
                "rationale": action.rationale,
            },
            "communication": comm_stats,
            "retrieved_trace_ids": retrieved_ids,
            "retrieved_splits": list(self._policy.last_retrieved_splits),
            "decision_changed_by_memory": bool(self._policy.last_decision_changed_by_memory),
            "trace_id": trace.trace_id,
            "escalated": recovery_attempts > 0,
            "errors": list(run.errors),
            "llm_calls": len(ledger.entries),
        }

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self._event_callback:
            try:
                await self._event_callback(event, data)
            except Exception:
                pass

    async def _reflect_and_store(self, trace: Any) -> None:
        async with self._persist_lock:
            try:
                reflected_trace = await self._reflection_engine.reflect(trace)
                await self._store.add(reflected_trace)
            except Exception as exc:
                logger.warning("Experience reflection/persistence failed: %s", exc)
