"""IRIS — Orchestration Trace (stored in experience memory)"""
from __future__ import annotations
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from iris.core.orchestration import OrchestrationAction


@dataclass
class OrchestrationTrace:
    """
    Records everything that happened during a task execution.
    Stored in the experience memory for future retrieval.
    Includes full reproducibility and audit fields per publication schema.
    """
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = ""
    task_description: str = ""
    task_type: str = "general"
    task_features_vector: list[float] = field(default_factory=list)
    split: str = "train"  # train | val | test | ood_test (leakage prevention)

    # The orchestration decision made
    action: OrchestrationAction | dict[str, Any] | None = None

    # Execution outcomes
    success: bool = False
    quality_score: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    total_messages: int = 0
    agents_used: list[str] = field(default_factory=list)
    rounds: int = 0
    verification_passed: bool | None = None
    recovery_attempts: int = 0
    recovered: bool = False
    error_count: int = 0

    # Composite score
    composite_score: float = 0.0

    # Reflection notes
    reflection: str = ""
    lessons_learned: list[str] = field(default_factory=list)

    # Reproducibility & Memory audit metadata
    experiment_id: str = ""
    model_provider: str = ""
    model_name: str = ""
    seed: int = 0
    retrieved_trace_ids: list[str] = field(default_factory=list)
    retrieved_splits: list[str] = field(default_factory=list)
    retrieval_scores: list[float] = field(default_factory=list)
    action_before_memory: dict[str, Any] = field(default_factory=dict)
    action_after_memory: dict[str, Any] = field(default_factory=dict)
    decision_changed_by_memory: bool = False
    ground_truth_correct: bool | None = None
    recovery_agent_role: str = ""
    original_answer: str = ""
    recovered_answer: str = ""

    # Metadata
    created_at: float = field(default_factory=time.time)
    variant: str = "B8-Full-IRIS"

    def to_dict(self) -> dict[str, Any]:
        action_dict: dict[str, Any] = {}
        if self.action:
            if isinstance(self.action, dict):
                action_dict = self.action
            elif hasattr(self.action, "to_dict"):
                action_dict = self.action.to_dict()

        return {
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "task_description": self.task_description[:500],
            "task_type": self.task_type,
            "task_features_vector": self.task_features_vector,
            "split": self.split,
            "success": self.success,
            "quality_score": self.quality_score,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "latency_seconds": self.latency_seconds,
            "total_messages": self.total_messages,
            "agents_used": self.agents_used,
            "rounds": self.rounds,
            "verification_passed": self.verification_passed,
            "recovery_attempts": self.recovery_attempts,
            "recovered": self.recovered,
            "error_count": self.error_count,
            "composite_score": self.composite_score,
            "reflection": self.reflection,
            "lessons_learned": self.lessons_learned,
            "experiment_id": self.experiment_id,
            "model_provider": self.model_provider,
            "model_name": self.model_name,
            "seed": self.seed,
            "retrieved_trace_ids": self.retrieved_trace_ids,
            "retrieved_splits": self.retrieved_splits,
            "retrieval_scores": self.retrieval_scores,
            "action_before_memory": self.action_before_memory,
            "action_after_memory": self.action_after_memory,
            "decision_changed_by_memory": self.decision_changed_by_memory,
            "ground_truth_correct": self.ground_truth_correct,
            "recovery_agent_role": self.recovery_agent_role,
            "original_answer": self.original_answer[:500],
            "recovered_answer": self.recovered_answer[:500],
            "created_at": self.created_at,
            "variant": self.variant,
            "action": action_dict,
        }
