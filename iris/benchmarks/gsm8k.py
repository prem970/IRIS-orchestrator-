"""IRIS — GSM8K Benchmark"""
from __future__ import annotations
import logging, re
from iris.benchmarks.base import BaseBenchmark

logger = logging.getLogger(__name__)


class GSM8KBenchmark(BaseBenchmark):
    name = "gsm8k"

    def load(self, n_samples: int = 100) -> list[dict]:
        try:
            from datasets import load_dataset
            ds = load_dataset("openai/gsm8k", "main", split="test")
            tasks = []
            for i, item in enumerate(ds):
                if i >= n_samples:
                    break
                tasks.append({
                    "task_id": f"gsm8k_{i:04d}",
                    "task": item["question"],
                    "task_type": "math",
                    "ground_truth": self._extract_answer(item["answer"]),
                })
            return tasks
        except Exception as exc:
            logger.warning("GSM8K load failed (%s); using synthetic math tasks", exc)
            return self._synthetic(n_samples)

    def _extract_answer(self, answer_text: str) -> str:
        match = re.search(r"####\s*(.+)", answer_text)
        return match.group(1).strip() if match else answer_text.strip()

    def _synthetic(self, n: int) -> list[dict]:
        problems = [
            ("Janet has 16 apples. She gives 3 to her sister and buys 7 more. How many apples does she have?", "20"),
            ("A train travels 60 mph for 2.5 hours. How far does it travel?", "150"),
            ("If 5 workers can build a wall in 8 days, how many days for 10 workers?", "4"),
            ("What is 15% of 840?", "126"),
            ("A rectangle is 12cm by 8cm. What is its area?", "96"),
        ]
        return [
            {"task_id": f"gsm8k_synthetic_{i:04d}",
             "task": problems[i % len(problems)][0],
             "task_type": "math",
             "ground_truth": problems[i % len(problems)][1]}
            for i in range(n)
        ]

    def score(self, prediction: str, ground_truth: str) -> float:
        # Extract numbers from both strings
        pred_nums = re.findall(r"-?\d+\.?\d*", prediction)
        gt_nums = re.findall(r"-?\d+\.?\d*", ground_truth)
        if pred_nums and gt_nums:
            return float(pred_nums[-1] == gt_nums[-1])
        return float(prediction.strip() == ground_truth.strip())
