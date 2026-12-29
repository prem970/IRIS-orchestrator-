"""
IRIS — Experience Retriever (Config A / B / C, Leakage-Safe)
Supports three auditable retrieval regimes:
  - none          (Config A): No experience memory (P@K / R@K reported as None / N/A)
  - semantic      (Config B): Similarity-only retrieval
  - outcome_aware (Config C): Joint retrieval combining similarity, outcome utility,
                              verification reliability, error history, task compatibility,
                              and strict split/temporal leakage prevention.
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from iris.core.task_encoder import TaskFeatures
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace

logger = logging.getLogger(__name__)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(va, vb) / denom)


def is_trace_relevant(
    trace: OrchestrationTrace,
    query_features: TaskFeatures | None = None,
    target_task_type: str | None = None,
    sim_threshold: float = 0.60,
) -> bool:
    """
    Documented multi-factor relevance criterion:
      1. Task-family compatibility (matching task_type)
      2. Feature/semantic similarity >= sim_threshold (when query_features given)
      3. Positive outcome usefulness (success and composite_score >= 0.55)
    """
    t_type = target_task_type or (query_features.task_type if query_features else "")
    if trace.task_type != t_type:
        return False
    if query_features is not None and trace.task_features_vector:
        sim = _cosine_sim(query_features.to_vector().tolist(), trace.task_features_vector)
        if sim < sim_threshold:
            return False
    return bool(trace.success and trace.composite_score >= 0.55)


def precision_at_k(
    retrieved: list[OrchestrationTrace],
    target_task_type: str,
    k: int = 5,
    query_features: TaskFeatures | None = None,
    sim_threshold: float = 0.60,
    retrieval_mode: str = "outcome_aware",
) -> float | None:
    """
    Fraction of top-K retrieved experiences satisfying the multi-factor relevance criterion.
    Returns None (N/A) when retrieval_mode == 'none' (no retrieval is NOT 0.0 precision).
    """
    if retrieval_mode == "none":
        return None
    top = retrieved[:k]
    if not top:
        return 0.0
    relevant = sum(
        1 for t in top
        if is_trace_relevant(t, query_features=query_features, target_task_type=target_task_type, sim_threshold=sim_threshold)
    )
    return relevant / len(top)


def recall_at_k(
    retrieved: list[OrchestrationTrace],
    all_traces: list[OrchestrationTrace],
    target_task_type: str,
    exclude_task_ids: set[str] | None = None,
    allowed_splits: set[str] | None = None,
    k: int = 5,
    query_features: TaskFeatures | None = None,
    sim_threshold: float = 0.60,
    retrieval_mode: str = "outcome_aware",
) -> float | None:
    """
    Fraction of eligible relevant traces (strictly respecting allowed_splits & exclusions)
    captured in the top-K retrieved set. Returns None (N/A) for Config A ('none').
    """
    if retrieval_mode == "none":
        return None
    excl = exclude_task_ids or set()
    all_relevant = [
        t for t in all_traces
        if t.task_id not in excl
        and (allowed_splits is None or t.split in allowed_splits)
        and is_trace_relevant(t, query_features=query_features, target_task_type=target_task_type, sim_threshold=sim_threshold)
    ]
    if not all_relevant:
        return None
    retrieved_ids = {t.trace_id for t in retrieved[:k]}
    hits = sum(1 for t in all_relevant if t.trace_id in retrieved_ids)
    return hits / len(all_relevant)


class ExperienceRetriever:
    """
    Leakage-safe experience retriever supporting Config A/B/C with auditable scores.
    """

    def __init__(
        self,
        store: ExperienceStore,
        alpha_sim: float = 0.35,
        beta_outcome: float = 0.30,
        gamma_reliability: float = 0.15,
        delta_compat: float = 0.20,
    ):
        self._store = store
        self.alpha_sim = alpha_sim
        self.beta_outcome = beta_outcome
        self.gamma_reliability = gamma_reliability
        self.delta_compat = delta_compat

    async def retrieve_scored(
        self,
        features: TaskFeatures,
        top_k: int = 5,
        threshold: float = 0.60,
        mode: str = "outcome_aware",
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
        before_timestamp: float | None = None,
        require_same_task_type: bool = False,
        min_composite_score: float = 0.0,
    ) -> list[tuple[OrchestrationTrace, float, float]]:
        """
        Return list of (trace, raw_similarity, ranking_score).
        Strictly enforces exclude_task_ids, allowed_splits, and before_timestamp.
        Supports optional task-family gating (`require_same_task_type`) and
        quality-confidence gating (`min_composite_score`) to reduce negative transfer.
        """
        if mode == "none":
            return []

        excl = set(exclude_task_ids or set())
        excl.add(features.task_id)

        pool_size = top_k * 8 if mode == "outcome_aware" else top_k * 2
        if features.to_vector().sum() > 0:
            results = await self._store.search_by_vector(
                feature_vector=features.to_vector().tolist(),
                top_k=pool_size,
                exclude_task_ids=excl,
                allowed_splits=allowed_splits,
                before_timestamp=before_timestamp,
            )
        else:
            raw = await self._store.search_by_text(query=features.raw_text, top_k=pool_size)
            results = [
                (t, s) for t, s in raw
                if t.task_id not in excl
                and (allowed_splits is None or t.split in allowed_splits)
                and (before_timestamp is None or t.created_at < before_timestamp)
            ]

        filtered = [
            (trace, sim) for trace, sim in results
            if sim >= threshold
            and (not require_same_task_type or trace.task_type == features.task_type)
            and float(getattr(trace, "composite_score", 0.0)) >= min_composite_score
        ]
        if not filtered:
            return []

        if mode == "semantic":
            # Config B: Ordinary similarity-only ranking
            filtered.sort(key=lambda pair: pair[1], reverse=True)
            return [(t, float(sim), float(sim)) for t, sim in filtered[:top_k]]

        # Config C: Outcome-aware joint ranking with task compatibility & error penalty
        scored: list[tuple[OrchestrationTrace, float, float]] = []
        for trace, sim in filtered:
            outcome_utility = 0.55 * float(trace.success) + 0.45 * float(trace.composite_score)
            verif_bonus = (
                1.0 if trace.verification_passed is True
                else (0.5 if trace.verification_passed is None else 0.0)
            )
            error_decay = math.exp(-0.5 * int(getattr(trace, "error_count", 0)))
            reliability = 0.65 * verif_bonus + 0.35 * error_decay
            task_compat = 1.0 if trace.task_type == features.task_type else 0.45

            joint_score = (
                self.alpha_sim * float(sim)
                + self.beta_outcome * outcome_utility
                + self.gamma_reliability * reliability
                + self.delta_compat * task_compat
            )
            scored.append((trace, float(sim), float(joint_score)))

        scored.sort(key=lambda item: item[2], reverse=True)
        return scored[:top_k]

    async def retrieve(
        self,
        features: TaskFeatures,
        top_k: int = 5,
        threshold: float = 0.60,
        mode: str = "outcome_aware",
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
        before_timestamp: float | None = None,
    ) -> list[OrchestrationTrace]:
        """Backward-compatible helper returning only traces."""
        scored = await self.retrieve_scored(
            features=features,
            top_k=top_k,
            threshold=threshold,
            mode=mode,
            exclude_task_ids=exclude_task_ids,
            allowed_splits=allowed_splits,
            before_timestamp=before_timestamp,
        )
        return [t for t, _, _ in scored]
