"""
IRIS — Experience Retriever (Config A / B / C)
Supports three auditable retrieval regimes for controlled research evaluation:
  - none          (Config A): No experience memory
  - semantic      (Config B): Ordinary similarity-only retrieval
  - outcome_aware (Config C): Joint retrieval combining similarity, outcome utility,
                              reliability/verification status, and leakage prevention
"""
from __future__ import annotations

import logging
from typing import Any

from iris.core.task_encoder import TaskFeatures
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace

logger = logging.getLogger(__name__)


def precision_at_k(retrieved: list[OrchestrationTrace], target_task_type: str, k: int = 5) -> float:
    """
    Fraction of top-K retrieved experiences that are both task-relevant
    (matching task_type) and successful (positively informative).
    """
    top = retrieved[:k]
    if not top:
        return 0.0
    relevant = sum(1 for t in top if t.task_type == target_task_type and t.success)
    return relevant / len(top)


def recall_at_k(
    retrieved: list[OrchestrationTrace],
    all_traces: list[OrchestrationTrace],
    target_task_type: str,
    exclude_task_ids: set[str] | None = None,
    k: int = 5,
) -> float:
    """
    Fraction of all relevant successful traces captured in the top-K retrieved set.
    """
    excl = exclude_task_ids or set()
    all_relevant = [
        t for t in all_traces
        if t.task_type == target_task_type and t.success and t.task_id not in excl
    ]
    if not all_relevant:
        return 0.0
    retrieved_ids = {t.trace_id for t in retrieved[:k]}
    hits = sum(1 for t in all_relevant if t.trace_id in retrieved_ids)
    return hits / len(all_relevant)


class ExperienceRetriever:
    """
    Leakage-safe experience retriever supporting semantic and outcome-aware modes.
    """

    def __init__(
        self,
        store: ExperienceStore,
        alpha_sim: float = 0.45,
        beta_outcome: float = 0.40,
        gamma_reliability: float = 0.15,
    ):
        self._store = store
        self.alpha_sim = alpha_sim
        self.beta_outcome = beta_outcome
        self.gamma_reliability = gamma_reliability

    async def retrieve(
        self,
        features: TaskFeatures,
        top_k: int = 5,
        threshold: float = 0.65,
        mode: str = "outcome_aware",
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
    ) -> list[OrchestrationTrace]:
        """
        Retrieve the top-K most relevant past experiences above the similarity threshold.
        """
        if mode == "none":
            return []

        excl = set(exclude_task_ids or set())
        excl.add(features.task_id)

        # Fetch candidate pool larger than top_k for outcome-aware re-ranking
        pool_size = top_k * 6 if mode == "outcome_aware" else top_k * 2
        if features.to_vector().sum() > 0:
            results = await self._store.search_by_vector(
                feature_vector=features.to_vector().tolist(),
                top_k=pool_size,
                exclude_task_ids=excl,
                allowed_splits=allowed_splits,
            )
        else:
            raw = await self._store.search_by_text(query=features.raw_text, top_k=pool_size)
            results = [
                (t, s) for t, s in raw
                if t.task_id not in excl
                and (allowed_splits is None or t.split in allowed_splits)
            ]

        # Filter by similarity threshold
        filtered = [(trace, sim) for trace, sim in results if sim >= threshold]
        if not filtered:
            return []

        if mode == "semantic":
            # Config B: Ordinary similarity-only ranking (no outcome awareness)
            filtered.sort(key=lambda pair: pair[1], reverse=True)
            selected = [trace for trace, _ in filtered[:top_k]]
        else:
            # Config C: Outcome-aware joint ranking
            # score = alpha * similarity + beta * outcome_utility + gamma * reliability
            scored: list[tuple[OrchestrationTrace, float]] = []
            for trace, sim in filtered:
                outcome_utility = (
                    0.55 * float(trace.success)
                    + 0.45 * float(trace.composite_score)
                )
                verif_bonus = 1.0 if trace.verification_passed is True else (0.5 if trace.verification_passed is None else 0.0)
                reliability = 0.7 * verif_bonus + 0.3 * (1.0 / (1.0 + trace.error_count))
                joint_score = (
                    self.alpha_sim * sim
                    + self.beta_outcome * outcome_utility
                    + self.gamma_reliability * reliability
                )
                scored.append((trace, joint_score))

            scored.sort(key=lambda pair: pair[1], reverse=True)
            selected = [trace for trace, _ in scored[:top_k]]

        logger.debug(
            "Experience retrieval [%s]: %d candidates -> %d above %.2f -> %d returned",
            mode, len(results), len(filtered), threshold, len(selected),
        )
        return selected

    async def retrieve_with_scores(
        self,
        features: TaskFeatures,
        top_k: int = 5,
        threshold: float = 0.65,
        mode: str = "outcome_aware",
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return retrieved traces together with audit metadata (for logging/figures)."""
        traces = await self.retrieve(
            features=features,
            top_k=top_k,
            threshold=threshold,
            mode=mode,
            exclude_task_ids=exclude_task_ids,
            allowed_splits=allowed_splits,
        )
        return [
            {
                "trace_id": t.trace_id,
                "task_id": t.task_id,
                "task_type": t.task_type,
                "success": t.success,
                "composite_score": round(t.composite_score, 4),
                "agents_used": t.agents_used,
            }
            for t in traces
        ]
