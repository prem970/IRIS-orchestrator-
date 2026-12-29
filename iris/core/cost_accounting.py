"""
IRIS — Shared Versioned Cost Accounting Module
Single source of truth for token & USD cost accounting across:
  - agent execution calls
  - verification / LLM-judge calls
  - recovery / retry calls
  - reflection / embedding / tool calls

Clearly distinguishes `actual_billed` vs `estimated` costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from iris.core.orchestration import ModelTier

PRICING_VERSION = "2026-12-v1"
PRICING_CURRENCY = "USD"

# Indicative per-1K-token rates (prompt, completion) used ONLY when provider
# does not return billed usage cost. Marked explicitly as `estimated`.
DEFAULT_TIER_PRICING_PER_1K: dict[ModelTier, tuple[float, float]] = {
    ModelTier.FAST: (0.0004, 0.0006),
    ModelTier.DEFAULT: (0.0015, 0.0025),
    ModelTier.STRONG: (0.0060, 0.0090),
}


@dataclass
class CostEntry:
    category: str             # agent | verification | recovery | reflection | tool
    actor: str
    tier: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    is_estimated: bool = True
    latency_s: float = 0.0


@dataclass
class CostLedger:
    """Accumulates all token, cost, and latency entries for one task run."""
    pricing_version: str = PRICING_VERSION
    currency: str = PRICING_CURRENCY
    entries: list[CostEntry] = field(default_factory=list)

    def record(
        self,
        category: str,
        actor: str,
        tier: ModelTier,
        prompt_tokens: int,
        completion_tokens: int,
        provider_cost_usd: float | None = None,
        latency_s: float = 0.0,
    ) -> CostEntry:
        if provider_cost_usd is not None and provider_cost_usd > 0.0:
            cost = float(provider_cost_usd)
            is_est = False
        else:
            p_rate, c_rate = DEFAULT_TIER_PRICING_PER_1K.get(tier, (0.0015, 0.0025))
            cost = (prompt_tokens / 1000.0) * p_rate + (completion_tokens / 1000.0) * c_rate
            is_est = True

        entry = CostEntry(
            category=category,
            actor=actor,
            tier=tier.value,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            cost_usd=float(cost),
            is_estimated=is_est,
            latency_s=float(latency_s),
        )
        self.entries.append(entry)
        return entry

    def record_tool_cost(self, tool_name: str, cost_usd: float, latency_s: float = 0.0) -> CostEntry:
        entry = CostEntry(
            category="tool",
            actor=tool_name,
            tier="tool",
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=float(cost_usd),
            is_estimated=True,
            latency_s=float(latency_s),
        )
        self.entries.append(entry)
        return entry

    @property
    def total_prompt_tokens(self) -> int:
        return sum(e.prompt_tokens for e in self.entries)

    @property
    def total_completion_tokens(self) -> int:
        return sum(e.completion_tokens for e in self.entries)

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(e.cost_usd for e in self.entries)

    @property
    def recovery_cost_usd(self) -> float:
        return sum(e.cost_usd for e in self.entries if e.category == "recovery")

    @property
    def recovery_tokens(self) -> int:
        return sum(e.prompt_tokens + e.completion_tokens for e in self.entries if e.category == "recovery")

    @property
    def verification_cost_usd(self) -> float:
        return sum(e.cost_usd for e in self.entries if e.category == "verification")

    @property
    def any_estimated(self) -> bool:
        return any(e.is_estimated for e in self.entries)

    def to_summary(self) -> dict[str, Any]:
        return {
            "pricing_version": self.pricing_version,
            "currency": self.currency,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "recovery_tokens": self.recovery_tokens,
            "recovery_cost_usd": round(self.recovery_cost_usd, 6),
            "verification_cost_usd": round(self.verification_cost_usd, 6),
            "cost_basis": "estimated" if self.any_estimated else "actual_billed",
            "n_entries": len(self.entries),
        }
