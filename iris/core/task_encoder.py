"""
IRIS — Task State Encoder
Converts raw task descriptions into structured feature vectors for
the orchestration policy and experience retriever.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np


# ─── Task Feature Vector ──────────────────────────────────────────────────────

@dataclass
class TaskFeatures:
    """Structured feature representation of a task."""
    task_id: str
    raw_text: str

    # Type features
    task_type: str = "general"         # math | code | research | web | general
    domain: str = "general"

    # Complexity signals
    complexity_estimate: float = 0.5   # [0, 1]
    estimated_steps: int = 3
    requires_search: bool = False
    requires_code: bool = False
    requires_math: bool = False
    requires_verification: bool = True
    multi_hop: bool = False

    # Constraint features
    token_budget: int = 50_000
    latency_budget_s: float = 120.0
    cost_budget_usd: float = 1.0
    quality_priority: float = 0.7      # [0,1] how much to weight quality vs speed

    # Text statistics
    word_count: int = 0
    question_count: int = 0
    sub_task_count: int = 0

    def to_vector(self) -> np.ndarray:
        """
        Return a numerical feature vector for similarity search.
        Shape: (15,)
        """
        type_encoding = {
            "math": [1, 0, 0, 0, 0],
            "code": [0, 1, 0, 0, 0],
            "research": [0, 0, 1, 0, 0],
            "web": [0, 0, 0, 1, 0],
            "general": [0, 0, 0, 0, 1],
        }
        type_vec = type_encoding.get(self.task_type, [0, 0, 0, 0, 1])
        return np.array([
            *type_vec,
            self.complexity_estimate,
            float(self.requires_search),
            float(self.requires_code),
            float(self.requires_math),
            float(self.requires_verification),
            float(self.multi_hop),
            min(self.word_count / 500.0, 1.0),   # normalize
            min(self.sub_task_count / 10.0, 1.0),
            self.quality_priority,
            min(self.estimated_steps / 10.0, 1.0),
        ], dtype=np.float32)


# ─── Encoder ──────────────────────────────────────────────────────────────────

class TaskEncoder:
    """
    Encodes raw task text into TaskFeatures without requiring an LLM call.
    Uses fast heuristics + keyword matching for latency-sensitive policy decisions.
    An optional LLM-enhanced encoding is available for first-time tasks.
    """

    # Keyword patterns for task type detection
    _MATH_KEYWORDS = re.compile(
        r"\b(calculate|compute|solve|equation|integral|derivative|sum|average|"
        r"probability|percent|ratio|algebra|geometry|statistics|proof)\b",
        re.IGNORECASE,
    )
    _CODE_KEYWORDS = re.compile(
        r"\b(write|implement|code|program|function|class|algorithm|debug|"
        r"refactor|test|api|python|javascript|java|sql|bash)\b",
        re.IGNORECASE,
    )
    _RESEARCH_KEYWORDS = re.compile(
        r"\b(research|find|search|explain|analyze|compare|survey|summarize|"
        r"literature|paper|study|investigate|review)\b",
        re.IGNORECASE,
    )
    _WEB_KEYWORDS = re.compile(
        r"\b(browse|navigate|click|fill|form|website|url|scrape|download|"
        r"login|purchase|book|schedule)\b",
        re.IGNORECASE,
    )
    _COMPLEXITY_SIGNALS = re.compile(
        r"\b(multi|several|multiple|complex|comprehensive|detailed|thorough|"
        r"step.by.step|end.to.end|full|complete|entire)\b",
        re.IGNORECASE,
    )
    _MULTI_HOP_SIGNALS = re.compile(
        r"\b(then|after|based on|using the result|next|finally|given that)\b",
        re.IGNORECASE,
    )

    def encode(
        self,
        task_id: str,
        task_text: str,
        constraints: dict[str, Any] | None = None,
    ) -> TaskFeatures:
        constraints = constraints or {}
        text = task_text.strip()

        # Detect task type
        task_type = self._detect_type(text)

        # Detect complexity
        complexity = self._estimate_complexity(text)

        # Word/sentence stats
        words = text.split()
        questions = text.count("?")
        sub_tasks = len(re.findall(r"\d+\.\s|\n[-•]\s", text))

        # Multi-hop
        multi_hop = bool(self._MULTI_HOP_SIGNALS.search(text)) or sub_tasks > 2

        # Estimated steps based on complexity and task type
        estimated_steps = max(2, int(complexity * 8) + (2 if multi_hop else 0))

        return TaskFeatures(
            task_id=task_id,
            raw_text=text,
            task_type=task_type,
            domain=self._detect_domain(text),
            complexity_estimate=complexity,
            estimated_steps=estimated_steps,
            requires_search=bool(self._RESEARCH_KEYWORDS.search(text))
            or bool(self._WEB_KEYWORDS.search(text)),
            requires_code=bool(self._CODE_KEYWORDS.search(text)),
            requires_math=bool(self._MATH_KEYWORDS.search(text)),
            requires_verification=complexity > 0.4,
            multi_hop=multi_hop,
            token_budget=constraints.get("token_budget", 50_000),
            latency_budget_s=constraints.get("latency_budget_s", 120.0),
            cost_budget_usd=constraints.get("cost_budget_usd", 1.0),
            quality_priority=constraints.get("quality_priority", 0.7),
            word_count=len(words),
            question_count=questions,
            sub_task_count=sub_tasks,
        )

    # ── private helpers ────────────────────────────────────────────────────

    def _detect_type(self, text: str) -> str:
        scores = {
            "math": len(self._MATH_KEYWORDS.findall(text)),
            "code": len(self._CODE_KEYWORDS.findall(text)),
            "research": len(self._RESEARCH_KEYWORDS.findall(text)),
            "web": len(self._WEB_KEYWORDS.findall(text)),
        }
        best = max(scores, key=lambda k: scores[k])
        return best if scores[best] > 0 else "general"

    def _estimate_complexity(self, text: str) -> float:
        """Heuristic complexity estimate in [0, 1]."""
        score = 0.0
        word_count = len(text.split())
        # Length signal
        score += min(word_count / 300, 0.3)
        # Complexity keywords
        complexity_hits = len(self._COMPLEXITY_SIGNALS.findall(text))
        score += min(complexity_hits * 0.08, 0.3)
        # Multi-hop signal
        multi_hop_hits = len(self._MULTI_HOP_SIGNALS.findall(text))
        score += min(multi_hop_hits * 0.06, 0.2)
        # Sub-task count
        sub_tasks = len(re.findall(r"\d+\.\s|\n[-•]\s", text))
        score += min(sub_tasks * 0.05, 0.2)
        return min(score, 1.0)

    def _detect_domain(self, text: str) -> str:
        domains = {
            "science": r"\b(physics|chemistry|biology|astronomy|medicine)\b",
            "technology": r"\b(software|hardware|network|cloud|AI|ML|data)\b",
            "finance": r"\b(stock|finance|investment|budget|revenue|profit)\b",
            "education": r"\b(teach|learn|study|student|course|curriculum)\b",
        }
        for domain, pattern in domains.items():
            if re.search(pattern, text, re.IGNORECASE):
                return domain
        return "general"
