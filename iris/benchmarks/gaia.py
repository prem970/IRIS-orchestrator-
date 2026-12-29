"""IRIS — GAIA-style General Agent Benchmark"""
from __future__ import annotations
import logging
from iris.benchmarks.base import BaseBenchmark

logger = logging.getLogger(__name__)


class GAIABenchmark(BaseBenchmark):
    name = "gaia"

    def load(self, n_samples: int = 50) -> list[dict]:
        try:
            from datasets import load_dataset
            ds = load_dataset("gaia-benchmark/GAIA", "2023_all", split="validation",
                              trust_remote_code=True)
            tasks = []
            for i, item in enumerate(ds):
                if i >= n_samples:
                    break
                tasks.append({
                    "task_id": item.get("task_id", f"gaia_{i:04d}"),
                    "task": item["Question"],
                    "task_type": self._detect_type(item["Question"]),
                    "ground_truth": item.get("Final answer", ""),
                    "level": item.get("Level", 1),
                })
            return tasks
        except Exception as exc:
            logger.warning("GAIA load failed (%s); using synthetic general tasks", exc)
            return self._synthetic(n_samples)

    def _detect_type(self, question: str) -> str:
        q = question.lower()
        if any(w in q for w in ["calculate", "compute", "how many", "what is the value"]):
            return "math"
        if any(w in q for w in ["website", "url", "browse", "download"]):
            return "web"
        return "research"

    def _synthetic(self, n: int) -> list[dict]:
        tasks = [
            {"task": "What is the capital of France and what is its population?",
             "ground_truth": "Paris, approximately 2.1 million", "task_type": "research"},
            {"task": "Find the top 3 programming languages by popularity in 2024.",
             "ground_truth": "Python, JavaScript, Java", "task_type": "research"},
            {"task": "Explain how HTTPS differs from HTTP and why it is more secure.",
             "ground_truth": "HTTPS uses TLS/SSL encryption", "task_type": "research"},
            {"task": "What are the main components of a transformer neural network?",
             "ground_truth": "Self-attention, feed-forward layers, positional encoding",
             "task_type": "research"},
            {"task": "List 3 advantages of using containers (Docker) over virtual machines.",
             "ground_truth": "Lightweight, faster startup, better resource utilization",
             "task_type": "research"},
        ]
        return [
            {**tasks[i % len(tasks)], "task_id": f"gaia_synthetic_{i:04d}"}
            for i in range(n)
        ]
