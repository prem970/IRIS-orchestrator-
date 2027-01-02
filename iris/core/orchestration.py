"""
IRIS — Core Orchestration Action Dataclasses
Defines the 8-tuple orchestration action O_t = (A,T,M,C,U,R,V,Z)
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ─── Enumerations ────────────────────────────────────────────────────────────

class TopologyType(str, Enum):
    STAR = "star"
    CHAIN = "chain"
    MESH = "mesh"
    HIERARCHICAL = "hierarchical"


class CommunicationMode(str, Enum):
    FULL = "full"
    STATIC = "static"
    IRIS = "iris"


class StoppingMode(str, Enum):
    FIXED = "fixed"
    CONFIDENCE = "confidence"
    IRIS = "iris"


class VerificationStrategy(str, Enum):
    SELF_CONSISTENCY = "self_consistency"
    CROSS_AGENT = "cross_agent"
    LLM_JUDGE = "llm_judge"
    NONE = "none"


class ModelTier(str, Enum):
    FAST = "fast"          # cheap / small
    DEFAULT = "default"    # balanced
    STRONG = "strong"      # high-capability


# ─── Sub-components of the orchestration action ──────────────────────────────

@dataclass
class AgentComposition:
    """A_t — which agents to activate and their roles."""
    roles: list[str] = field(default_factory=list)
    agent_ids: list[str] = field(default_factory=list)
    count: int = 0

    def __post_init__(self):
        self.count = len(self.roles)


@dataclass
class TopologyConfig:
    """T_t — coordination topology."""
    topology_type: TopologyType = TopologyType.STAR
    edges: list[tuple[str, str]] = field(default_factory=list)
    hub_agent: str | None = None


@dataclass
class ModelAllocation:
    """M_t — which model tier each agent uses."""
    assignments: dict[str, ModelTier] = field(default_factory=dict)
    # role → model_tier

    def assign(self, role: str, tier: ModelTier) -> None:
        self.assignments[role] = tier

    def get(self, role: str) -> ModelTier:
        return self.assignments.get(role, ModelTier.DEFAULT)


@dataclass
class CommunicationPolicy:
    """C_t — inter-agent communication control."""
    mode: CommunicationMode = CommunicationMode.IRIS
    allowed_pairs: list[tuple[str, str]] = field(default_factory=list)
    max_messages_per_round: int = 20
    relevance_threshold: float = 0.60
    prune_redundant: bool = True


@dataclass
class ToolAllocation:
    """U_t — which tools each agent can access."""
    assignments: dict[str, list[str]] = field(default_factory=dict)
    # role → list[tool_name]

    def assign(self, role: str, tools: list[str]) -> None:
        self.assignments[role] = tools

    def get(self, role: str) -> list[str]:
        return self.assignments.get(role, [])


@dataclass
class ResourceAllocation:
    """R_t — compute / token budget per agent."""
    total_token_budget: int = 50_000
    per_agent_budgets: dict[str, int] = field(default_factory=dict)
    max_latency_seconds: float = 120.0
    cost_limit_usd: float = 1.0
    budget_fraction: float = 1.0   # scales each agent's output-token cap


@dataclass
class VerificationPolicy:
    """V_t — verification strategy and thresholds."""
    strategies: list[VerificationStrategy] = field(
        default_factory=lambda: [VerificationStrategy.SELF_CONSISTENCY]
    )
    confidence_threshold: float = 0.80
    max_recovery_attempts: int = 2
    enabled: bool = True


@dataclass
class StoppingPolicy:
    """Z_t — when to stop orchestration."""
    mode: StoppingMode = StoppingMode.IRIS
    gain_cost_threshold: float = 0.15
    confidence_threshold: float = 0.85
    max_rounds: int = 10


# ─── Full Orchestration Action ────────────────────────────────────────────────

@dataclass
class OrchestrationAction:
    """
    The complete IRIS orchestration action O_t = (A, T, M, C, U, R, V, Z).
    This is what IRIS Policy outputs at each decision step.
    """
    # 8 components
    agent_composition: AgentComposition = field(default_factory=AgentComposition)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    model_allocation: ModelAllocation = field(default_factory=ModelAllocation)
    communication_policy: CommunicationPolicy = field(default_factory=CommunicationPolicy)
    tool_allocation: ToolAllocation = field(default_factory=ToolAllocation)
    resource_allocation: ResourceAllocation = field(default_factory=ResourceAllocation)
    verification_policy: VerificationPolicy = field(default_factory=VerificationPolicy)
    stopping_policy: StoppingPolicy = field(default_factory=StoppingPolicy)

    # Metadata
    action_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    rationale: str = ""  # human-readable explanation from the policy

    def to_dict(self) -> dict[str, Any]:
        """Serialize for storage in experience memory."""
        return {
            "action_id": self.action_id,
            "created_at": self.created_at,
            "rationale": self.rationale,
            "agent_composition": {
                "roles": self.agent_composition.roles,
                "count": self.agent_composition.count,
            },
            "topology": {
                "type": self.topology.topology_type.value,
                "hub_agent": self.topology.hub_agent,
                "edge_count": len(self.topology.edges),
            },
            "model_allocation": {
                r: t.value for r, t in self.model_allocation.assignments.items()
            },
            "communication_policy": {
                "mode": self.communication_policy.mode.value,
                "max_messages": self.communication_policy.max_messages_per_round,
                "relevance_threshold": self.communication_policy.relevance_threshold,
            },
            "tool_allocation": self.tool_allocation.assignments,
            "resource_allocation": {
                "total_token_budget": self.resource_allocation.total_token_budget,
                "max_latency_seconds": self.resource_allocation.max_latency_seconds,
                "cost_limit_usd": self.resource_allocation.cost_limit_usd,
            },
            "verification_policy": {
                "strategies": [s.value for s in self.verification_policy.strategies],
                "confidence_threshold": self.verification_policy.confidence_threshold,
                "enabled": self.verification_policy.enabled,
            },
            "stopping_policy": {
                "mode": self.stopping_policy.mode.value,
                "gain_cost_threshold": self.stopping_policy.gain_cost_threshold,
                "max_rounds": self.stopping_policy.max_rounds,
            },
        }


# ─── Task State ───────────────────────────────────────────────────────────────

@dataclass
class TaskState:
    """Current task execution state passed into the IRIS policy."""
    task_id: str
    task_description: str
    task_type: str = "general"          # math | code | research | web | general
    complexity_estimate: float = 0.5    # [0, 1]
    domain: str = "general"
    constraints: dict[str, Any] = field(default_factory=dict)
    current_round: int = 0
    partial_results: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    token_usage: int = 0
    elapsed_seconds: float = 0.0
    verification_passed: bool | None = None
