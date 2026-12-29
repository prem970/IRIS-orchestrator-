"""
IRIS — Main Orchestrator (Hardened Runtime)
Coordinates: Policy -> Agent Team -> Communication -> Verification/Recovery -> Stopping -> Memory

Corrections applied:
  - End-to-end split/temporal leakage prevention (passes allowed_splits to policy)
  - Shared versioned CostLedger covering agent, verification, and recovery calls
  - Separate ground_truth_correct (via optional correctness_oracle) vs verification_passed
  - Specialist recovery agent selection (no blind team[-1] assignment)
  - Original & recovered answer preservation
  - Safe awaited/barrier persistence with asyncio.Lock
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Callable

from iris.agents.selector import AgentSelector
from iris.communication.controller import CommunicationController
from iris.communication.message import Message
from iris.core.cost_accounting import CostLedger
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics
from iris.core.orchestration import ModelTier, TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.memory.reflection import ReflectionEngine
from iris.memory.retriever import ExperienceRetriever
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace
from iris.models.router import ModelRouter
from iris.stopping.controller import StoppingController
from iris.topology.graph import AgentGraph
from iris.verification.engine import VerificationEngine
from iris.verification.recovery import RecoveryOrchestrator

logger = logging.getLogger(__name__)


def _select_recovery_agent(team: list[Any], task_type: str) -> Any:
    """Choose the best specialist agent for recovery rather than blindly picking team[-1]."""
    preferred_order = {
        "code": ["coder", "verifier", "planner"],
        "math": ["verifier", "critic", "planner"],
        "research": ["researcher", "critic", "summarizer", "planner"],
        "web": ["researcher", "verifier", "planner"],
    }.get(task_type, ["critic", "verifier", "researcher", "planner"])
    role_map = {a.role: a for a in team}
    for role in preferred_order:
        if role in role_map:
            return role_map[role]
    return team[0]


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
        self._reflection_engine = ReflectionEngine(llm=default_llm)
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
        unit_tests: str | None = None,
        expected_math: float | str | None = None,
        experiment_id: str = "",
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Execute a task through the full IRIS pipeline with strict leakage controls.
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

        graph = AgentGraph.from_config(action.topology, [a.agent_id for a in team])
        comm = CommunicationController(action.communication_policy, graph)
        stopper = StoppingController(action.stopping_policy, self._scorer)

        results: list[dict[str, Any]] = []
        prev_metrics: TaskMetrics | None = None
        total_messages = 0
        error_count = 0

        for round_num in range(action.stopping_policy.max_rounds):
            state.current_round = round_num
            round_results = []
            round_tokens = 0
            await self._emit("round_started", {"task_id": task_id, "round": round_num})

            context = {
                "previous_results": results,
                "task_plan": results[0]["content"] if results else "",
            }
            agent_results = await asyncio.gather(
                *[agent.execute(task, context, round_num) for agent in team],
                return_exceptions=True,
            )

            for agent, result in zip(team, agent_results):
                if isinstance(result, Exception):
                    logger.error("Agent %s error: %s", agent.agent_id, result)
                    state.errors.append(str(result))
                    error_count += 1
                    continue

                tier = action.model_allocation.get(agent.role)
                provider = self._router.get_provider(tier)
                prompt_tok = int(result.tokens_used * 0.65)
                comp_tok = int(result.tokens_used - prompt_tok)
                prov_cost = None
                if hasattr(provider, "estimate_cost"):
                    try:
                        c_val = float(provider.estimate_cost(prompt_tok, comp_tok))
                        prov_cost = c_val if c_val > 0 else None
                    except Exception:
                        prov_cost = None
                entry = ledger.record("agent", agent.role, tier, prompt_tok, comp_tok, prov_cost)
                round_tokens += result.tokens_used

                round_results.append({
                    "role": result.role,
                    "agent_id": result.agent_id,
                    "content": result.content,
                    "confidence": result.confidence,
                    "tokens": result.tokens_used,
                    "cost_usd": entry.cost_usd,
                })

                for other_agent in team:
                    if other_agent.agent_id != agent.agent_id:
                        msg = Message(
                            sender_id=agent.agent_id,
                            sender_role=agent.role,
                            recipient_id=other_agent.agent_id,
                            recipient_role=other_agent.role,
                            content=result.content[:300],
                            round_num=round_num,
                            relevance_score=result.confidence,
                        )
                        if await comm.send(msg):
                            total_messages += 1
                            other_agent.receive_message(msg)

            results.extend(round_results)
            await self._emit("round_completed", {
                "task_id": task_id, "round": round_num,
                "agent_results": round_results, "tokens": round_tokens,
            })

            state.token_usage = ledger.total_tokens
            state.elapsed_seconds = time.time() - t_start
            comm_stats = comm.stats()

            current_metrics = TaskMetrics(
                task_id=task_id,
                success=len(round_results) > 0,
                total_tokens=ledger.total_tokens,
                cost_usd=ledger.total_cost_usd,
                latency_seconds=state.elapsed_seconds,
                total_messages=total_messages,
                communication_density=comm_stats["communication_density"],
                agents_used=len(team),
                rounds=round_num + 1,
                error_count=error_count,
                variant=self._variant,
            )
            self._scorer.score(current_metrics)

            avg_confidence = (
                sum(r["confidence"] for r in round_results) / max(len(round_results), 1)
            )
            stop, reason = stopper.should_stop(
                round_num=round_num,
                current_metrics=current_metrics,
                prev_metrics=prev_metrics,
                current_confidence=avg_confidence,
                tokens_this_round=round_tokens,
            )
            prev_metrics = current_metrics
            if stop:
                await self._emit("stopping", {"task_id": task_id, "reason": reason, "round": round_num})
                break

        summarizer_results = [r for r in results if r["role"] == "summarizer"]
        original_answer = (
            summarizer_results[-1]["content"] if summarizer_results
            else (results[-1]["content"] if results else "No output generated.")
        )
        final_answer = original_answer

        # ── Verification & Specialist Recovery Loop ───────────────────────────
        judge_llm = self._router.get_provider(ModelTier.STRONG)
        verifier = VerificationEngine(action.verification_policy, judge_llm=judge_llm)
        t_ver = time.time()
        verification = await verifier.verify(
            task,
            final_answer,
            task_type=task_type,
            unit_tests=unit_tests,
            expected_math=expected_math,
            correctness_oracle=correctness_oracle,
        )
        if action.verification_policy.enabled and verification.strategy_used not in (
            "deterministic_oracle", "deterministic_code_tests", "deterministic_code_ast",
            "deterministic_math_numeric", "deterministic_math_sympy", "empty_check",
        ):
            est_v_tok = max(120, len(task.split()) * 2 + len(final_answer.split()) * 2)
            ledger.record("verification", "verifier", ModelTier.STRONG, est_v_tok, 100, latency_s=time.time() - t_ver)

        recovery_attempts = 0
        recovered = False
        recovery_agent_role = ""
        recovered_answer = ""

        while (
            verification.recovery_needed
            and action.verification_policy.enabled
            and recovery_attempts < action.verification_policy.max_recovery_attempts
            and team
        ):
            correction = await self._recovery.attempt_recovery(
                task=task,
                failed_answer=final_answer,
                verification_result=verification,
                context={"previous_results": results},
                attempt=recovery_attempts,
            )
            recovery_attempts += 1
            recovery_agent = _select_recovery_agent(team, task_type)
            recovery_agent_role = recovery_agent.role
            try:
                t_rec = time.time()
                rec_res = await recovery_agent.execute(
                    f"{task}\n\n{correction}",
                    {"previous_results": results},
                    state.current_round + recovery_attempts,
                )
                r_tier = action.model_allocation.get(recovery_agent.role)
                rp = int(rec_res.tokens_used * 0.65)
                rc = int(rec_res.tokens_used - rp)
                ledger.record("recovery", recovery_agent.role, r_tier, rp, rc, latency_s=time.time() - t_rec)
                recovered_answer = rec_res.content
                final_answer = rec_res.content
                verification = await verifier.verify(
                    task,
                    final_answer,
                    task_type=task_type,
                    unit_tests=unit_tests,
                    expected_math=expected_math,
                    correctness_oracle=correctness_oracle,
                )
                if verification.passed:
                    recovered = True
                    break
            except Exception as exc:
                logger.warning("Recovery attempt %d failed: %s", recovery_attempts, exc)
                error_count += 1

        # Separate ground-truth correctness from verifier approval
        ground_truth_correct: bool | None = (
            bool(correctness_oracle(final_answer)) if correctness_oracle is not None else None
        )
        task_success = ground_truth_correct if ground_truth_correct is not None else verification.passed
        state.verification_passed = verification.passed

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
            agents_used=len(team),
            agents_available=6,
            rounds=state.current_round + 1,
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
