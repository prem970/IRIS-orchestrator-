"""
IRIS — Evaluation Metrics
Collects and aggregates results across multiple task runs.
Includes Quality-Adjusted Cost (QCE), Cost per Successful Task,
Reliability/Recovery, Memory Retrieval, and Communication metrics per roadmap.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from iris.core.objectives import TaskMetrics


@dataclass
class AggregateMetrics:
    """Aggregated metrics across a benchmark run."""
    variant: str
    benchmark: str
    n_tasks: int = 0
    success_rate: float = 0.0
    avg_quality: float = 0.0
    avg_tokens: float = 0.0
    avg_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    qce: float = 0.0                        # Quality-adjusted Cost Efficiency: Successful / Total Cost
    cost_per_successful_task: float = 0.0   # Total Execution Cost / Number of Successful Tasks
    avg_latency_s: float = 0.0
    throughput_tasks_per_min: float = 0.0
    avg_messages: float = 0.0
    avg_agents_per_task: float = 0.0
    avg_rounds: float = 0.0
    avg_communication_density: float = 0.0
    failure_rate: float = 0.0
    recovery_rate: float = 0.0
    retry_efficiency: float = 0.0
    reliability_score: float = 0.0
    avg_composite: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def from_metrics_list(
        cls, metrics: list[TaskMetrics], variant: str, benchmark: str
    ) -> "AggregateMetrics":
        n = len(metrics)
        if n == 0:
            return cls(variant=variant, benchmark=benchmark)

        n_success = sum(1 for m in metrics if m.success)
        total_cost = sum(m.cost_usd for m in metrics)
        total_latency = sum(m.latency_seconds for m in metrics)
        total_retries = sum(m.recovery_attempts for m in metrics)
        n_recovered = sum(1 for m in metrics if m.recovered)
        n_needed_recovery = sum(1 for m in metrics if m.recovery_attempts > 0)

        qce = (n_success / total_cost) if total_cost > 1e-9 else 0.0
        cost_per_success = (total_cost / n_success) if n_success > 0 else float("inf")
        throughput = (n_success / (total_latency / 60.0)) if total_latency > 1e-9 else 0.0

        return cls(
            variant=variant,
            benchmark=benchmark,
            n_tasks=n,
            success_rate=n_success / n,
            avg_quality=sum(m.quality_score for m in metrics) / n,
            avg_tokens=sum(m.total_tokens for m in metrics) / n,
            avg_cost_usd=total_cost / n,
            total_cost_usd=total_cost,
            qce=qce,
            cost_per_successful_task=cost_per_success if cost_per_success != float("inf") else 0.0,
            avg_latency_s=total_latency / n,
            throughput_tasks_per_min=throughput,
            avg_messages=sum(m.total_messages for m in metrics) / n,
            avg_agents_per_task=sum(m.agents_used for m in metrics) / n,
            avg_rounds=sum(m.rounds for m in metrics) / n,
            avg_communication_density=sum(m.communication_density for m in metrics) / n,
            failure_rate=(n - n_success) / n,
            recovery_rate=(n_recovered / n_needed_recovery) if n_needed_recovery > 0 else 1.0,
            retry_efficiency=(n_recovered / total_retries) if total_retries > 0 else 1.0,
            reliability_score=sum(m.reliability_score for m in metrics) / n,
            avg_composite=sum(m.composite_score for m in metrics) / n,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "benchmark": self.benchmark,
            "n_tasks": self.n_tasks,
            "success_rate": round(self.success_rate, 4),
            "avg_quality": round(self.avg_quality, 4),
            "avg_tokens": round(self.avg_tokens, 1),
            "avg_cost_usd": round(self.avg_cost_usd, 6),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "qce": round(self.qce, 2),
            "cost_per_successful_task": round(self.cost_per_successful_task, 6),
            "avg_latency_s": round(self.avg_latency_s, 2),
            "throughput_tasks_per_min": round(self.throughput_tasks_per_min, 2),
            "avg_messages": round(self.avg_messages, 1),
            "avg_agents_per_task": round(self.avg_agents_per_task, 2),
            "avg_rounds": round(self.avg_rounds, 2),
            "avg_communication_density": round(self.avg_communication_density, 4),
            "failure_rate": round(self.failure_rate, 4),
            "recovery_rate": round(self.recovery_rate, 4),
            "retry_efficiency": round(self.retry_efficiency, 4),
            "reliability_score": round(self.reliability_score, 4),
            "avg_composite": round(self.avg_composite, 4),
            "timestamp": self.timestamp,
        }


class MetricsReporter:
    """Saves evaluation results as JSON and CSV."""

    def __init__(self, results_path: str = "./results"):
        self._path = Path(results_path)
        self._path.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        aggregate: AggregateMetrics,
        task_metrics: list[TaskMetrics],
        filename_stem: str | None = None,
    ) -> dict[str, str]:
        stem = filename_stem or f"{aggregate.variant}_{aggregate.benchmark}_{int(time.time())}"

        # JSON
        json_path = self._path / f"{stem}.json"
        data = {
            "aggregate": aggregate.to_dict(),
            "tasks": [
                {
                    "task_id": m.task_id,
                    "success": m.success,
                    "quality_score": m.quality_score,
                    "total_tokens": m.total_tokens,
                    "prompt_tokens": m.prompt_tokens,
                    "completion_tokens": m.completion_tokens,
                    "cost_usd": m.cost_usd,
                    "latency_seconds": m.latency_seconds,
                    "total_messages": m.total_messages,
                    "agents_used": m.agents_used,
                    "rounds": m.rounds,
                    "recovery_attempts": m.recovery_attempts,
                    "recovered": m.recovered,
                    "error_count": m.error_count,
                    "reliability_score": m.reliability_score,
                    "composite_score": m.composite_score,
                    "variant": m.variant,
                }
                for m in task_metrics
            ],
        }
        json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        # CSV
        csv_path = self._path / f"{stem}.csv"
        if task_metrics:
            fieldnames = [
                "task_id", "variant", "success", "quality_score", "total_tokens",
                "prompt_tokens", "completion_tokens", "cost_usd", "latency_seconds",
                "total_messages", "agents_used", "rounds", "recovery_attempts",
                "recovered", "error_count", "reliability_score", "composite_score",
            ]
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for m in task_metrics:
                    writer.writerow({k: getattr(m, k, "") for k in fieldnames})

        return {"json": str(json_path), "csv": str(csv_path)}
