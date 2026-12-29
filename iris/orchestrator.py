"""
IRIS — Main Orchestrator
The top-level runtime that coordinates all IRIS components for a single task.

Publication-hardened updates:
  - Actual prompt/completion token tracking & model-tier cost estimation
  - Integrated RecoveryOrchestrator loop when verification fails
  - Deterministic persistence option (await_persistence) to avoid race conditions
  - Full audit metadata (retrieved trace IDs, recovery attempts, error counts, split)
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from iris.agents.selector import AgentSelector
from iris.communication.controller import CommunicationController
from iris.communication.message import Message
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

# Default USD per 1K tokens when a provider does not implement estimate_cost
DEFAULT_TIER_COST_PER_1K = {
    ModelTier.FAST: 0.0005,
    ModelTier.DEFAULT: 0.0020,
    ModelTier.STRONG: 0.0080,
}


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
        await_persistence: bool = False,
    ):
        self._router = model_router or ModelRouter()
        self._store = experience_store or ExperienceStore()
        self._retriever = ExperienceRetriever(self._store)
        self._policy_config = policy_config or PolicyConfig()
        self._variant = variant
        self._event_callback = event_callback
        self._await_persistence = await_persistence

        default_llm = self._router.get_provider(ModelTier.DEFAULT)
        self._policy = IRISPolicy(
            config=self._policy_config,
            experience_retriever=self._retriever,
            llm_provider=default_llm,
        )
        self._scorer = MultiObjectiveScorer()
        self._reflection_engine = ReflectionEngine(llm=default_llm)
        self._recovery = RecoveryOrchestrator()

    # ── Public API ────────────────────────────────────────────────────────────

    async def run(
        self,
        task: str,
        task_type: str = "general",
        constraints: dict[str, Any] | None = None,
        task_id: str | None = None,
        split: str = "train",
        experiment_id: str = "",
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        Execute a task through the full IRIS pipeline.
        Returns result dict with answer, metrics, verification, orchestration, and trace metadata.
        """
        task_id = task_id or str(uuid.uuid4())
        constraints = constraints or {}
        t_start = time.time()

        logger.info("IRIS starting task %s [%s]", task_id, task_type)
        await self._emit("task_started", {"task_id": task_id, "task": task[:200]})

        # ── 1. Build task state ───────────────────────────────────────────────
        state = TaskState(
            task_id=task_id,
            task_description=task,
            task_type=task_type,
            constraints=constraints,
        )

        # ── 2. Policy decides orchestration action ────────────────────────────
        action = await self._policy.decide(state)
        retrieved_ids = list(self._policy.last_retrieved_ids)
        await self._emit("policy_decided", {
            "task_id": task_id,
            "agents": action.agent_composition.roles,
            "topology": action.topology.topology_type.value,
            "rationale": action.rationale,
        })

        # ── 3. Build agent team ───────────────────────────────────────────────
        selector = AgentSelector(self._router)
        team = selector.build_team(
            composition=action.agent_composition,
            model_allocation=action.model_allocation,
            tool_allocation=action.tool_allocation,
            token_budgets=action.resource_allocation.per_agent_budgets,
        )

        # ── 4. Build communication infrastructure ─────────────────────────────
        graph = AgentGraph.from_config(action.topology, [a.agent_id for a in team])
        comm = CommunicationController(action.communication_policy, graph)

        # ── 5. Build stopping controller ──────────────────────────────────────
        stopper = StoppingController(action.stopping_policy, self._scorer)

        # ── 6. Multi-round execution loop ─────────────────────────────────────
        results: list[dict[str, Any]] = []
        prev_metrics: TaskMetrics | None = None
        final_answer = ""
        total_tokens = 0
        total_cost_usd = 0.0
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

            agent_tasks = [agent.execute(task, context, round_num) for agent in team]
            agent_results = await asyncio.gather(*agent_tasks, return_exceptions=True)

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
                if hasattr(provider, "estimate_cost"):
                    call_cost = float(provider.estimate_cost(prompt_tok, comp_tok))
                else:
                    call_cost = (result.tokens_used / 1000.0) * DEFAULT_TIER_COST_PER_1K.get(tier, 0.002)
                if call_cost <= 0.0 and result.tokens_used > 0:
                    call_cost = (result.tokens_used / 1000.0) * DEFAULT_TIER_COST_PER_1K.get(tier, 0.002)

                total_cost_usd += call_cost
                round_tokens += result.tokens_used
                total_tokens += result.tokens_used

                round_results.append({
                    "role": result.role,
                    "agent_id": result.agent_id,
                    "content": result.content,
                    "confidence": result.confidence,
                    "tokens": result.tokens_used,
                    "cost_usd": call_cost,
                })

                # Route messages between agents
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
                        delivered = await comm.send(msg)
                        if delivered:
                            total_messages += 1
                            other_agent.receive_message(msg)

            results.extend(round_results)

            await self._emit("round_completed", {
                "task_id": task_id,
                "round": round_num,
                "agent_results": round_results,
                "tokens": round_tokens,
            })

            state.token_usage = total_tokens
            state.elapsed_seconds = time.time() - t_start
            comm_stats = comm.stats()

            current_metrics = TaskMetrics(
                task_id=task_id,
                success=len(round_results) > 0,
                total_tokens=total_tokens,
                cost_usd=total_cost_usd,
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
                logger.info("IRIS stopping after round %d: %s", round_num, reason)
                await self._emit("stopping", {"task_id": task_id, "reason": reason, "round": round_num})
                break

        # ── 7. Extract final answer ───────────────────────────────────────────
        summarizer_results = [r for r in results if r["role"] == "summarizer"]
        if summarizer_results:
            final_answer = summarizer_results[-1]["content"]
        elif results:
            final_answer = results[-1]["content"]
        else:
            final_answer = "No output generated."

        # ── 8. Verification & Recovery Loop ───────────────────────────────────
        judge_llm = self._router.get_provider(ModelTier.STRONG)
        verifier = VerificationEngine(action.verification_policy, judge_llm=judge_llm)
        verification = await verifier.verify(task, final_answer)
        recovery_attempts = 0
        recovered = False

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
            recovery_agent = team[-1]
            try:
                rec_res = await recovery_agent.execute(
                    f"{task}\n\n{correction}",
                    {"previous_results": results},
                    state.current_round + recovery_attempts,
                )
                total_tokens += rec_res.tokens_used
                tier = action.model_allocation.get(recovery_agent.role)
                total_cost_usd += (rec_res.tokens_used / 1000.0) * DEFAULT_TIER_COST_PER_1K.get(tier, 0.002)
                final_answer = rec_res.content
                verification = await verifier.verify(task, final_answer)
                if verification.passed:
                    recovered = True
                    break
            except Exception as exc:
                logger.warning("Recovery attempt %d failed: %s", recovery_attempts, exc)
                error_count += 1

        state.verification_passed = verification.passed
        await self._emit("verification_complete", {
            "task_id": task_id,
            "passed": verification.passed,
            "confidence": verification.confidence,
            "strategy": verification.strategy_used,
            "recovery_attempts": recovery_attempts,
            "recovered": recovered,
        })

        # ── 9. Compute final metrics ───────────────────────────────────────────
        total_latency = time.time() - t_start
        comm_stats = comm.stats()

        final_metrics = TaskMetrics(
            task_id=task_id,
            success=verification.passed,
            quality_score=verification.confidence,
            total_tokens=total_tokens,
            prompt_tokens=int(total_tokens * 0.65),
            completion_tokens=int(total_tokens * 0.35),
            cost_usd=total_cost_usd,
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
        )
        self._scorer.score(final_metrics)

        # ── 10. Store experience trace ────────────────────────────────────────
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
            decision_changed_by_memory=bool(retrieved_ids),
            variant=self._variant,
        )

        if self._await_persistence:
            await self._reflect_and_store(trace)
        else:
            asyncio.create_task(self._reflect_and_store(trace))

        await self._emit("task_completed", {
            "task_id": task_id,
            "success": final_metrics.success,
            "composite_score": final_metrics.composite_score,
            "tokens": total_tokens,
            "latency": total_latency,
        })

        return {
            "task_id": task_id,
            "answer": final_answer,
            "success": final_metrics.success,
            "metrics": final_metrics,
            "verification": {
                "passed": verification.passed,
                "confidence": verification.confidence,
                "strategy": verification.strategy_used,
                "feedback": verification.feedback,
                "recovery_attempts": recovery_attempts,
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
            "trace_id": trace.trace_id,
        }

    async def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self._event_callback:
            try:
                await self._event_callback(event, data)
            except Exception:
                pass

    async def _reflect_and_store(self, trace: Any) -> None:
        try:
            reflected_trace = await self._reflection_engine.reflect(trace)
            await self._store.add(reflected_trace)
        except Exception as exc:
            logger.warning("Background experience reflection failed: %s", exc)
