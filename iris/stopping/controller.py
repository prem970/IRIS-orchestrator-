"""
IRIS — Adaptive Stopping Controller
Decides whether to stop orchestration or run another round
by estimating the gain-cost ratio of additional computation.
"""
from __future__ import annotations
import logging
from iris.core.orchestration import StoppingPolicy, StoppingMode
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics

logger = logging.getLogger(__name__)


class StoppingController:
    """
    Three stopping modes:
      FIXED       — run until max_rounds
      CONFIDENCE  — stop when confidence > threshold
      IRIS        — stop when gain/cost ratio < threshold
    """

    def __init__(self, policy: StoppingPolicy, scorer: MultiObjectiveScorer | None = None):
        self._policy = policy
        self._scorer = scorer or MultiObjectiveScorer()

    def should_stop(
        self,
        round_num: int,
        current_metrics: TaskMetrics,
        prev_metrics: TaskMetrics | None = None,
        current_confidence: float = 0.0,
        tokens_this_round: int = 2_000,
    ) -> tuple[bool, str]:
        """
        Returns (stop: bool, reason: str).
        """
        # Always stop at max rounds
        if round_num >= self._policy.max_rounds:
            return True, f"max_rounds ({self._policy.max_rounds}) reached"

        if self._policy.mode == StoppingMode.FIXED:
            return False, "fixed mode: continue"

        if self._policy.mode == StoppingMode.CONFIDENCE:
            if current_confidence >= self._policy.confidence_threshold:
                return True, f"confidence threshold met ({current_confidence:.2f})"
            return False, f"confidence {current_confidence:.2f} below threshold"

        # IRIS mode: gain-cost ratio
        if prev_metrics is None:
            return False, "first round: continue"

        gain = self._scorer.marginal_gain(prev_metrics, current_metrics)
        ratio = self._scorer.gain_cost_ratio(gain, tokens_this_round)

        if ratio < self._policy.gain_cost_threshold:
            return True, (
                f"gain/cost ratio {ratio:.3f} < threshold {self._policy.gain_cost_threshold:.3f}"
            )

        if current_confidence >= self._policy.confidence_threshold:
            return True, f"IRIS: confidence {current_confidence:.2f} meets threshold"

        logger.debug("IRIS stopping: gain=%.3f ratio=%.3f → continue", gain, ratio)
        return False, f"gain/cost ratio {ratio:.3f} above threshold: continue"
