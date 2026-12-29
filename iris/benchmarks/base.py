"""IRIS — Benchmark Base Class"""
from __future__ import annotations
from abc import ABC, abstractmethod


class BaseBenchmark(ABC):
    name: str = "base"

    @abstractmethod
    def load(self, n_samples: int = 100) -> list[dict]:
        """Return list of task dicts with keys: task_id, task, task_type, ground_truth."""

    def score(self, prediction: str, ground_truth: str) -> float:
        """Default scoring: exact match (normalized)."""
        return float(prediction.strip().lower() == ground_truth.strip().lower())
