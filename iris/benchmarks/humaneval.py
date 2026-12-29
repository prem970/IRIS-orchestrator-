"""IRIS — HumanEval Coding Benchmark"""
from __future__ import annotations
import logging, re
from iris.benchmarks.base import BaseBenchmark

logger = logging.getLogger(__name__)


class HumanEvalBenchmark(BaseBenchmark):
    name = "humaneval"

    def load(self, n_samples: int = 50) -> list[dict]:
        try:
            from datasets import load_dataset
            ds = load_dataset("openai/openai_humaneval", split="test")
            tasks = []
            for i, item in enumerate(ds):
                if i >= n_samples:
                    break
                tasks.append({
                    "task_id": item["task_id"],
                    "task": (
                        f"Complete the following Python function:\n\n"
                        f"```python\n{item['prompt']}\n```\n\n"
                        "Write a complete, correct implementation."
                    ),
                    "task_type": "code",
                    "ground_truth": item["canonical_solution"],
                    "test_code": item.get("test", ""),
                    "entry_point": item.get("entry_point", ""),
                })
            return tasks
        except Exception as exc:
            logger.warning("HumanEval load failed (%s); using synthetic coding tasks", exc)
            return self._synthetic(n_samples)

    def _synthetic(self, n: int) -> list[dict]:
        problems = [
            {
                "task": "Write a Python function `is_prime(n)` that returns True if n is prime.",
                "ground_truth": "def is_prime(n):\n    if n < 2: return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0: return False\n    return True",
            },
            {
                "task": "Write a Python function `fibonacci(n)` that returns the nth Fibonacci number.",
                "ground_truth": "def fibonacci(n):\n    if n <= 1: return n\n    a, b = 0, 1\n    for _ in range(2, n+1):\n        a, b = b, a+b\n    return b",
            },
            {
                "task": "Write a Python function `reverse_string(s)` that reverses a string.",
                "ground_truth": "def reverse_string(s):\n    return s[::-1]",
            },
        ]
        return [
            {"task_id": f"humaneval_synthetic_{i:04d}",
             "task": problems[i % len(problems)]["task"],
             "task_type": "code",
             "ground_truth": problems[i % len(problems)]["ground_truth"]}
            for i in range(n)
        ]

    def score(self, prediction: str, ground_truth: str) -> float:
        # Simple: check if prediction contains a function definition
        has_def = bool(re.search(r"def \w+\(", prediction))
        return 0.7 if has_def else 0.1
