"""IRIS — Verification recovery strategy."""
from __future__ import annotations
import logging
from iris.verification.engine import VerificationResult

logger = logging.getLogger(__name__)


class RecoveryOrchestrator:
    """Handles recovery when verification fails."""

    async def attempt_recovery(
        self,
        task: str,
        failed_answer: str,
        verification_result: VerificationResult,
        context: dict,
        attempt: int = 0,
    ) -> str:
        """
        Generate a recovery prompt and request a new attempt.
        Returns a correction hint to be passed back to the agent team.
        """
        logger.info("Recovery attempt %d for task (verification: %s)",
                    attempt + 1, verification_result.strategy_used)
        correction = (
            f"The previous answer was flagged as incorrect by the verification engine.\n"
            f"Strategy: {verification_result.strategy_used}\n"
            f"Feedback: {verification_result.feedback[:300]}\n\n"
            "Please correct the answer addressing the identified issues."
        )
        return correction
