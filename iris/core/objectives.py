"""
IRIS — Multi-Objective Reward / Scoring Functions
Computes per-task and per-round scores across the 4 IRIS objectives:
  1. Performance   (task success, quality)
  2. Efficiency    (tokens, cost, latency)
  3. Reliability   (verification pass-rate, recovery rate)
  4. Communication (message count, density)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskMetrics:
    """All measurable quantities for one task execution."""
    task_id: str

    # Performance
    success: bool = False
    quality_score: float = 0.0          # [0, 1] — e.g. ROUGE, exact-match, LLM-judge
    accuracy: float = 0.0               # task-type specific accuracy

    # Efficiency
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    rounds: int = 0

    # Communication
    total_messages: int = 0
    communication_density: float = 0.0  # messages / (agents × rounds)
    redundant_messages: int = 0

    # Agent composition
    agents_used: int = 0
    agents_available: int = 0
    agent_efficiency: float = 0.0       # fraction of agents that contributed

    # Reliability
    verification_passed: bool | None = None
    recovery_attempts: int = 0
    recovered: bool = False
    error_count: int = 0

    # Computed composite scores
    performance_score: float = 0.0
    efficiency_score: float = 0.0
    reliability_score: float = 0.0
    communication_score: float = 0.0
    composite_score: float = 0.0

    # Ablation metadata
    variant: str = "B8-Full-IRIS"
    extra: dict[str, Any] = field(default_factory=dict)


# ─── Objective Functions ──────────────────────────────────────────────────────

class MultiObjectiveScorer:
    """
    Computes normalized [0,1] scores for each objective and a weighted composite.
    Weights can be adjusted per-task via the quality_priority constraint.
    """

    def __init__(
        self,
        w_performance: float = 0.35,
        w_efficiency: float = 0.30,
        w_reliability: float = 0.25,
        w_communication: float = 0.10,
    ):
        self.w_performance = w_performance
        self.w_efficiency = w_efficiency
        self.w_reliability = w_reliability
        self.w_communication = w_communication

    def score(
        self,
        metrics: TaskMetrics,
        # Baselines for normalization
        token_baseline: int = 50_000,
        cost_baseline: float = 1.0,
        latency_baseline: float = 120.0,
        message_baseline: int = 50,
    ) -> TaskMetrics:
        """Fill in the composite scores on a TaskMetrics object."""

        # ── 1. Performance ────────────────────────────────────────────────────
        metrics.performance_score = (
            0.5 * float(metrics.success)
            + 0.3 * metrics.quality_score
            + 0.2 * metrics.accuracy
        )

        # ── 2. Efficiency ─────────────────────────────────────────────────────
        token_score = max(0.0, 1.0 - metrics.total_tokens / max(token_baseline, 1))
        cost_score = max(0.0, 1.0 - metrics.cost_usd / max(cost_baseline, 1e-9))
        latency_score = max(0.0, 1.0 - metrics.latency_seconds / max(latency_baseline, 1))
        metrics.efficiency_score = (token_score + cost_score + latency_score) / 3.0

        # ── 3. Reliability ────────────────────────────────────────────────────
        verification_score = (
            1.0 if metrics.verification_passed is True
            else (0.5 if metrics.verification_passed is None else 0.0)
        )
        recovery_score = (
            1.0 if (metrics.recovery_attempts > 0 and metrics.recovered)
            else (1.0 if metrics.recovery_attempts == 0 else 0.0)
        )
        error_penalty = math.exp(-0.5 * metrics.error_count)
        metrics.reliability_score = (
            0.4 * verification_score
            + 0.3 * recovery_score
            + 0.3 * error_penalty
        )

        # ── 4. Communication ──────────────────────────────────────────────────
        msg_score = max(0.0, 1.0 - metrics.total_messages / max(message_baseline, 1))
        redundancy_penalty = 1.0 - (
            metrics.redundant_messages / max(metrics.total_messages, 1)
        )
        density_score = 1.0 - min(metrics.communication_density, 1.0)
        metrics.communication_score = (msg_score + redundancy_penalty + density_score) / 3.0

        # ── Composite ─────────────────────────────────────────────────────────
        metrics.composite_score = (
            self.w_performance * metrics.performance_score
            + self.w_efficiency * metrics.efficiency_score
            + self.w_reliability * metrics.reliability_score
            + self.w_communication * metrics.communication_score
        )

        return metrics

    def marginal_gain(
        self,
        current: TaskMetrics,
        candidate: TaskMetrics,
    ) -> float:
        """
        Estimate the marginal performance gain from running one more round.
        Used by the adaptive stopping controller.
        Returns a value in [-1, 1]; positive means additional work is worthwhile.
        """
        return candidate.composite_score - current.composite_score

    def gain_cost_ratio(
        self,
        gain: float,
        additional_tokens: int,
        token_baseline: int = 5_000,
    ) -> float:
        """
        Gain / (normalized additional cost).
        If this ratio < threshold, IRIS stops.
        """
        normalized_cost = additional_tokens / max(token_baseline, 1)
        if normalized_cost < 1e-9:
            return float("inf")
        return gain / normalized_cost
