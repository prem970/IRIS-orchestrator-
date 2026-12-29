"""IRIS — Custom Synthetic Multi-hop Benchmark"""
from __future__ import annotations
import json
from pathlib import Path
from iris.benchmarks.base import BaseBenchmark


SYNTHETIC_TASKS = [
    # Math
    {"task": "A store sells apples for $0.50 each and oranges for $0.75 each. If you buy 12 apples and 8 oranges, what is the total cost?", "task_type": "math", "ground_truth": "12.00"},
    {"task": "Calculate compound interest: Principal $10,000, rate 5% per year, for 4 years (compounded annually).", "task_type": "math", "ground_truth": "12155.06"},
    {"task": "Solve the system: 2x + 3y = 12, x - y = 1. Find x and y.", "task_type": "math", "ground_truth": "x=3, y=2"},
    {"task": "A rectangle has a perimeter of 36cm. If its length is twice its width, what are the dimensions?", "task_type": "math", "ground_truth": "12cm x 6cm"},
    {"task": "What is 15% of 840? Then add the result to 45% of 200.", "task_type": "math", "ground_truth": "216"},
    # Code
    {"task": "Write a Python function that takes a list of integers and returns a new list with only the even numbers, sorted in descending order.", "task_type": "code", "ground_truth": "def even_sorted_desc(nums): return sorted([n for n in nums if n%2==0], reverse=True)"},
    {"task": "Implement a Python decorator that measures and prints the execution time of any function.", "task_type": "code", "ground_truth": "import time; def timer(func): ..."},
    {"task": "Write a Python class Stack with push, pop, peek, and is_empty methods.", "task_type": "code", "ground_truth": "class Stack: def __init__(self): self.items=[]"},
    {"task": "Create a Python function to find all prime numbers up to N using the Sieve of Eratosthenes.", "task_type": "code", "ground_truth": "def sieve(n): ..."},
    {"task": "Write a Python function to check if a string is a palindrome, ignoring spaces and punctuation.", "task_type": "code", "ground_truth": "def is_palindrome(s): ..."},
    # Research
    {"task": "Explain the key differences between supervised, unsupervised, and reinforcement learning with one example each.", "task_type": "research", "ground_truth": "supervised: labeled data (spam detection); unsupervised: unlabeled (clustering); RL: reward-based (game playing)"},
    {"task": "What is the CAP theorem in distributed systems and why does it matter for database design?", "task_type": "research", "ground_truth": "Consistency, Availability, Partition tolerance — cannot have all three simultaneously"},
    {"task": "Compare REST and GraphQL APIs: what are the main trade-offs?", "task_type": "research", "ground_truth": "REST: simple, cacheable; GraphQL: flexible queries, single endpoint, no over/under-fetching"},
    {"task": "Explain how transformer attention mechanisms work at a high level.", "task_type": "research", "ground_truth": "Query, Key, Value matrices; attention weights = softmax(QK^T/sqrt(d_k)) * V"},
    {"task": "What are the main challenges in training large language models and how are they addressed?", "task_type": "research", "ground_truth": "compute cost, data quality, alignment; addressed by distributed training, RLHF, constitutional AI"},
    # Multi-hop
    {"task": "First, calculate the area of a circle with radius 7cm. Then determine what percentage this is of a square with side 15cm.", "task_type": "math", "ground_truth": "153.94 cm² is 68.4% of 225 cm²"},
    {"task": "Write a Python function to merge two sorted lists. Then write a test that verifies it works for [1,3,5] and [2,4,6].", "task_type": "code", "ground_truth": "def merge_sorted(a, b): ..."},
    {"task": "Explain what BERT is, then describe how it differs from GPT architectures, and finally state which is better for text classification and why.", "task_type": "research", "ground_truth": "BERT: bidirectional encoder; GPT: autoregressive decoder; BERT better for classification due to bidirectional context"},
    {"task": "A car travels 120km in 1.5 hours. Then it slows down and travels 80km in 2 hours. What is the average speed for the entire journey?", "task_type": "math", "ground_truth": "57.14 km/h"},
    {"task": "Implement a Python function to validate an email address using regex. Then write 3 test cases: one valid and two invalid emails.", "task_type": "code", "ground_truth": "import re; def validate_email(email): return bool(re.match(r'...', email))"},
]


class CustomBenchmark(BaseBenchmark):
    name = "custom"

    def __init__(self, tasks_file: str | None = None):
        self._tasks_file = tasks_file

    def load(self, n_samples: int = 100) -> list[dict]:
        # Try loading from file first
        if self._tasks_file and Path(self._tasks_file).exists():
            tasks = json.loads(Path(self._tasks_file).read_text(encoding="utf-8"))
            return tasks[:n_samples]

        # Use built-in synthetic tasks
        tasks = []
        for i in range(n_samples):
            t = SYNTHETIC_TASKS[i % len(SYNTHETIC_TASKS)].copy()
            t["task_id"] = f"custom_{i:04d}"
            tasks.append(t)
        return tasks
