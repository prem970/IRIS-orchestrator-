"""
IRIS — Multi-Objective Orchestration Optimizer (Corrected Discrete NSGA-II)

Formal multi-objective problem over ALL 8 orchestration dimensions:
    x = (A, T, M_tier, C_comm, U_tools, R_budget, V_verif, Z_stop) in X

    Maximize F(x) = [Q(x), S(x), R(x)]   (quality, task success, reliability/recovery)
    Minimize G(x) = [C(x), L(x), M(x)]   (normalized cost, latency, communication)

Key scientific corrections:
  1. All 8 documented decision variables are explicitly encoded in CandidateConfig.
  2. Genuine discrete NSGA-II: initializes a random feasible population (does NOT
     pre-evaluate the entire space), applies binary tournament selection, uniform
     crossover, valid discrete mutation, feasibility repair, duplicate prevention,
     elitist (P + Q) non-dominated sorting + crowding distance, and maintains a
     monotonic external Pareto archive.
  3. Consistent ObjectiveNormalizer fitted strictly on TRAIN observations prevents
     mixing raw USD/seconds with normalized [0, 1] priors.
  4. Analytical priors are explicitly separated from empirical calibration;
     reliability R(x) is also calibrated from historical verification/error traces.
  5. Explicit separation of 6D full-space Pareto/HV vs 3D projected [1-Q, C, L] HV,
     with Monte-Carlo standard error estimates and documented reference points.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from iris.core.orchestration import (
    CommunicationMode,
    StoppingMode,
    TopologyType,
    VerificationStrategy,
)
from iris.core.task_encoder import TaskFeatures


# ─── Normalization (Fitted on TRAIN Only) ────────────────────────────────────

@dataclass
class ObjectiveNormalizer:
    """
    Stores objective scaling parameters fitted strictly on TRAIN observations.
    Never fit on validation, test, or OOD splits.
    """
    cost_max_usd: float = 0.15
    latency_max_s: float = 45.0
    messages_max: float = 45.0
    fitted_on_split: str = "default_prior"
    n_train_samples: int = 0

    def normalize_cost(self, cost_usd: float) -> float:
        return float(np.clip(cost_usd / max(self.cost_max_usd, 1e-9), 0.0, 1.0))

    def normalize_latency(self, latency_s: float) -> float:
        return float(np.clip(latency_s / max(self.latency_max_s, 1e-9), 0.0, 1.0))

    def normalize_messages(self, messages: float) -> float:
        return float(np.clip(messages / max(self.messages_max, 1e-9), 0.0, 1.0))

    @classmethod
    def fit_from_traces(cls, traces: list[Any], split_label: str = "train") -> "ObjectiveNormalizer":
        """Fit normalization upper bounds using the 98th percentile of TRAIN traces."""
        if not traces:
            return cls(fitted_on_split=split_label, n_train_samples=0)
        costs = [float(getattr(t, "cost_usd", 0.0)) for t in traces if float(getattr(t, "cost_usd", 0.0)) > 0]
        lats = [float(getattr(t, "latency_seconds", 0.0)) for t in traces if float(getattr(t, "latency_seconds", 0.0)) > 0]
        msgs = [float(getattr(t, "total_messages", 0.0)) for t in traces]
        c_max = max(0.05, float(np.percentile(costs, 98)) * 1.15) if costs else 0.15
        l_max = max(10.0, float(np.percentile(lats, 98)) * 1.15) if lats else 45.0
        m_max = max(10.0, float(np.percentile(msgs, 98)) * 1.15) if msgs else 45.0
        return cls(
            cost_max_usd=round(c_max, 6),
            latency_max_s=round(l_max, 3),
            messages_max=round(m_max, 2),
            fitted_on_split=split_label,
            n_train_samples=len(traces),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost_max_usd": self.cost_max_usd,
            "latency_max_s": self.latency_max_s,
            "messages_max": self.messages_max,
            "fitted_on_split": self.fitted_on_split,
            "n_train_samples": self.n_train_samples,
        }


# ─── Objective Vector & Weights ──────────────────────────────────────────────

@dataclass
class ObjectiveVector:
    """
    6-dimensional normalized multi-objective vector in [0, 1].
    Maximize: quality, success, reliability
    Minimize: cost, latency, communication
    """
    quality: float
    success: float
    reliability: float
    cost: float
    latency: float
    communication: float
    uncertainty: float = 0.0
    n_empirical_support: int = 0

    def as_min_array_6d(self) -> np.ndarray:
        """Full 6D minimization vector [1-Q, 1-S, 1-R, C, L, M]."""
        return np.array([
            1.0 - self.quality,
            1.0 - self.success,
            1.0 - self.reliability,
            self.cost,
            self.latency,
            self.communication,
        ], dtype=np.float64)

    def as_min_array(self) -> np.ndarray:
        """Alias for full 6D minimization vector."""
        return self.as_min_array_6d()

    def as_qcl_min_array(self) -> np.ndarray:
        """Projected 3D minimization vector [1-Q, C, L] (clearly separated from 6D)."""
        return np.array([1.0 - self.quality, self.cost, self.latency], dtype=np.float64)

    def scalarize(self, weights: ObjectiveWeights) -> float:
        """Weighted linear utility (higher is better)."""
        return (
            weights.w_quality * self.quality
            + weights.w_success * self.success
            + weights.w_reliability * self.reliability
            - weights.w_cost * self.cost
            - weights.w_latency * self.latency
            - weights.w_communication * self.communication
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality": round(self.quality, 4),
            "success": round(self.success, 4),
            "reliability": round(self.reliability, 4),
            "cost": round(self.cost, 4),
            "latency": round(self.latency, 4),
            "communication": round(self.communication, 4),
            "uncertainty": round(self.uncertainty, 4),
            "n_empirical_support": self.n_empirical_support,
        }


@dataclass
class ObjectiveWeights:
    """Preference weights over the 6 objectives."""
    w_quality: float = 0.30
    w_success: float = 0.25
    w_reliability: float = 0.15
    w_cost: float = 0.12
    w_latency: float = 0.10
    w_communication: float = 0.08


# ─── 8-Tuple Candidate Representation ────────────────────────────────────────

@dataclass
class CandidateConfig:
    """
    Discrete encoding of all 8 orchestration dimensions:
      x = (A=roles, T=topology, M=model_profile, C=comm_mode,
           U=tool_profile, R=budget_fraction, V=verification_strategies, Z=stopping_mode)
    """
    roles: list[str]
    topology: TopologyType
    model_profile: str                         # "fast" | "balanced" | "strong"
    comm_mode: CommunicationMode               # full | static | iris
    verification_strategies: list[VerificationStrategy]
    stopping_mode: StoppingMode                # fixed | confidence | iris
    tool_profile: str = "standard"             # "minimal" | "standard" | "extended"
    budget_fraction: float = 1.0               # 0.5 | 0.75 | 1.0
    objective: ObjectiveVector | None = None
    rank: int = 0
    crowding_distance: float = 0.0
    experience_support: float = 0.0

    @property
    def signature(self) -> tuple:
        return (
            tuple(sorted(self.roles)),
            self.topology.value,
            self.model_profile,
            self.comm_mode.value,
            self.tool_profile,
            round(self.budget_fraction, 2),
            tuple(sorted(s.value for s in self.verification_strategies)),
            self.stopping_mode.value,
        )

    def copy(self) -> "CandidateConfig":
        return CandidateConfig(
            roles=list(self.roles),
            topology=self.topology,
            model_profile=self.model_profile,
            comm_mode=self.comm_mode,
            verification_strategies=list(self.verification_strategies),
            stopping_mode=self.stopping_mode,
            tool_profile=self.tool_profile,
            budget_fraction=self.budget_fraction,
        )


@dataclass
class HypervolumeResult:
    value: float
    std_error: float
    dimension: int
    method: str
    n_samples: int
    ref_point: list[float]


@dataclass
class OptimizationResult:
    """Full auditable output of an optimization run."""
    selected: CandidateConfig
    pareto_front: list[CandidateConfig]          # 6D non-dominated archive
    all_candidates: list[CandidateConfig]        # Only actually evaluated candidates
    n_evaluated: int
    n_generations: int
    experience_influence: float
    hypervolume: float                           # 3D projected HV (backward compat)
    hypervolume_6d: float                        # Full 6D HV
    hypervolume_3d: float                        # Projected 3D [1-Q, C, L] HV
    hypervolume_3d_se: float                     # Monte-Carlo SE
    mode: str
    convergence_history: list[float] = field(default_factory=list)
    convergence_history_6d: list[float] = field(default_factory=list)
    n_duplicates_skipped: int = 0
    normalizer: dict[str, Any] = field(default_factory=dict)


# ─── Pareto Dominance, Sorting & Indicators ──────────────────────────────────

def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if minimization vector a Pareto-dominates b."""
    return bool(np.all(a <= b) and np.any(a < b))


def extract_non_dominated(points: np.ndarray) -> np.ndarray:
    """Return subset of rows in `points` that are mutually non-dominated (minimization)."""
    if len(points) == 0:
        return points
    fronts = fast_non_dominated_sort(points)
    return points[fronts[0]] if fronts else points[:1]


def fast_non_dominated_sort(points: np.ndarray) -> list[list[int]]:
    """NSGA-II fast non-dominated sorting on minimization matrix (N, D)."""
    n = len(points)
    if n == 0:
        return []
    domination_count = np.zeros(n, dtype=int)
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(points[i], points[j]):
                dominated_sets[i].append(j)
                domination_count[j] += 1
            elif dominates(points[j], points[i]):
                dominated_sets[j].append(i)
                domination_count[i] += 1

    for i in range(n):
        if domination_count[i] == 0:
            fronts[0].append(i)

    curr = 0
    while curr < len(fronts) and fronts[curr]:
        next_front: list[int] = []
        for i in fronts[curr]:
            for j in dominated_sets[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        curr += 1

    return fronts


def crowding_distance(points: np.ndarray, front_indices: list[int]) -> dict[int, float]:
    """Compute NSGA-II crowding distance for indices belonging to one front."""
    m = len(front_indices)
    if m == 0:
        return {}
    if m <= 2:
        return {idx: float("inf") for idx in front_indices}

    distances = {idx: 0.0 for idx in front_indices}
    n_obj = points.shape[1]

    for obj in range(n_obj):
        sorted_idx = sorted(front_indices, key=lambda idx: points[idx, obj])
        distances[sorted_idx[0]] = float("inf")
        distances[sorted_idx[-1]] = float("inf")
        obj_min = points[sorted_idx[0], obj]
        obj_max = points[sorted_idx[-1], obj]
        span = obj_max - obj_min
        if span < 1e-12:
            continue
        for k in range(1, m - 1):
            distances[sorted_idx[k]] += (
                points[sorted_idx[k + 1], obj] - points[sorted_idx[k - 1], obj]
            ) / span

    return distances


def compute_hypervolume_detailed(
    front: np.ndarray,
    ref_point: np.ndarray | None = None,
    n_samples: int = 4000,
    seed: int = 42,
) -> HypervolumeResult:
    """
    Compute hypervolume indicator for a minimization front with documented method and SE.
    - 2D: exact sweep-line area
    - >=3D: deterministic Monte-Carlo Lebesgue integration with binomial SE
    """
    if len(front) == 0:
        d = 0 if front.ndim < 2 else front.shape[1]
        return HypervolumeResult(0.0, 0.0, d, "empty", 0, [])

    d = front.shape[1]
    if ref_point is None:
        ref_point = np.ones(d, dtype=np.float64) * 1.05

    valid_mask = np.all(front < ref_point, axis=1)
    pts = np.clip(front[valid_mask], 0.0, ref_point)
    if len(pts) == 0:
        return HypervolumeResult(0.0, 0.0, d, "exact_2d" if d == 2 else "monte_carlo", n_samples, ref_point.tolist())

    if d == 2:
        order = np.argsort(pts[:, 0])
        pts = pts[order]
        hv = 0.0
        prev_y = ref_point[1]
        for x, y in pts:
            if y < prev_y:
                hv += (ref_point[0] - x) * (prev_y - y)
                prev_y = y
        return HypervolumeResult(float(hv), 0.0, 2, "exact_2d", 0, ref_point.tolist())

    rng = np.random.default_rng(seed)
    box_vol = float(np.prod(ref_point))
    samples = rng.uniform(0.0, ref_point, size=(n_samples, d))
    dominated = np.zeros(n_samples, dtype=bool)
    for p in pts:
        dominated |= np.all(p <= samples, axis=1)
    p_hat = float(np.mean(dominated))
    se = box_vol * math.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / max(n_samples, 1))
    return HypervolumeResult(
        value=float(box_vol * p_hat),
        std_error=float(se),
        dimension=d,
        method="monte_carlo",
        n_samples=n_samples,
        ref_point=ref_point.tolist(),
    )


def compute_hypervolume(
    front: np.ndarray,
    ref_point: np.ndarray | None = None,
    n_samples: int = 4000,
    seed: int = 42,
) -> float:
    """Backward-compatible helper returning hypervolume scalar value."""
    return compute_hypervolume_detailed(front, ref_point=ref_point, n_samples=n_samples, seed=seed).value


def compute_igd(front: np.ndarray, reference_front: np.ndarray) -> float:
    """
    Inverted Generational Distance (lower is better).
    Caller must supply an independently constructed reference_front
    (e.g., union of non-dominated solutions across all compared methods & seeds).
    """
    if len(front) == 0 or len(reference_front) == 0:
        return float("inf")
    dists = [float(np.min(np.linalg.norm(front - ref, axis=1))) for ref in reference_front]
    return float(np.mean(dists))


# ─── Discrete NSGA-II Multi-Objective Optimizer ──────────────────────────────

class MultiObjectiveOptimizer:
    """
    Genuine discrete NSGA-II optimizer over all 8 orchestration dimensions:
      (A=roles, T=topology, M=model_profile, C=comm_mode,
       U=tool_profile, R=budget_fraction, V=verification_strategies, Z=stopping_mode).
    """

    def __init__(
        self,
        max_agents: int = 6,
        min_agents: int = 1,
        population_size: int = 20,
        n_generations: int = 10,
        crossover_rate: float = 0.80,
        mutation_rate: float = 0.30,
        seed: int = 42,
        normalizer: ObjectiveNormalizer | None = None,
    ):
        self.max_agents = max_agents
        self.min_agents = min_agents
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.seed = seed
        self.normalizer = normalizer or ObjectiveNormalizer()

    # ── Gene Domains ──────────────────────────────────────────────────────────

    def _gene_domains(
        self,
        features: TaskFeatures,
        use_dynamic_topology: bool,
        use_comm_control: bool,
        use_resource_optimization: bool,
        use_verification: bool,
        stopping_mode: StoppingMode,
        comm_mode: CommunicationMode,
    ) -> dict[str, list[Any]]:
        primary_role = {
            "math": "verifier",
            "code": "coder",
            "research": "researcher",
            "web": "researcher",
            "tool": "coder",
        }.get(features.task_type, "researcher")

        role_sets = [
            ["planner"],
            ["planner", primary_role],
            ["planner", primary_role, "verifier" if primary_role != "verifier" else "researcher"],
            ["planner", "researcher", "summarizer"],
            ["planner", primary_role, "verifier", "critic"] if primary_role != "verifier"
            else ["planner", "researcher", "verifier", "critic"],
            ["planner", "researcher", "coder", "verifier", "critic"],
            ["planner", "researcher", "coder", "verifier", "summarizer", "critic"],
        ]
        role_sets = [
            list(dict.fromkeys(rs))[: self.max_agents]
            for rs in role_sets
            if self.min_agents <= len(rs) <= self.max_agents
        ] or [["planner"][: self.max_agents]]
        uniq_rs: list[list[str]] = []
        seen = set()
        for rs in role_sets:
            key = tuple(rs)
            if key not in seen:
                seen.add(key)
                uniq_rs.append(rs)

        return {
            "roles": uniq_rs,
            "topology": (
                [TopologyType.CHAIN, TopologyType.STAR, TopologyType.HIERARCHICAL, TopologyType.MESH]
                if use_dynamic_topology else [TopologyType.STAR]
            ),
            "model_profile": ["fast", "balanced", "strong"] if use_resource_optimization else ["balanced"],
            "comm_mode": (
                [CommunicationMode.IRIS, CommunicationMode.STATIC]
                if use_comm_control else [comm_mode]
            ),
            "tool_profile": ["minimal", "standard", "extended"] if use_resource_optimization else ["standard"],
            "budget_fraction": [0.5, 0.75, 1.0] if use_resource_optimization else [1.0],
            "verification_strategies": (
                [
                    [VerificationStrategy.SELF_CONSISTENCY],
                    [VerificationStrategy.SELF_CONSISTENCY, VerificationStrategy.CROSS_AGENT],
                    [VerificationStrategy.SELF_CONSISTENCY, VerificationStrategy.CROSS_AGENT, VerificationStrategy.LLM_JUDGE],
                ]
                if use_verification else [[]]
            ),
            "stopping_mode": (
                [StoppingMode.FIXED, StoppingMode.CONFIDENCE, StoppingMode.IRIS]
                if stopping_mode == StoppingMode.IRIS else [stopping_mode]
            ),
        }

    def _repair(self, cand: CandidateConfig) -> CandidateConfig:
        """Enforce feasibility constraints on candidate genes."""
        cand.roles = list(dict.fromkeys(cand.roles))[: self.max_agents]
        if len(cand.roles) < self.min_agents:
            cand.roles = ["planner"]
        if len(cand.roles) <= 2 and cand.topology in (TopologyType.HIERARCHICAL, TopologyType.MESH):
            cand.topology = TopologyType.STAR
        return cand

    def _random_candidate(self, rng: np.random.Generator, domains: dict[str, list[Any]]) -> CandidateConfig:
        cand = CandidateConfig(
            roles=list(domains["roles"][int(rng.integers(len(domains["roles"])))]),
            topology=domains["topology"][int(rng.integers(len(domains["topology"])))],
            model_profile=domains["model_profile"][int(rng.integers(len(domains["model_profile"])))],
            comm_mode=domains["comm_mode"][int(rng.integers(len(domains["comm_mode"])))],
            tool_profile=domains["tool_profile"][int(rng.integers(len(domains["tool_profile"])))],
            budget_fraction=float(domains["budget_fraction"][int(rng.integers(len(domains["budget_fraction"])))]),
            verification_strategies=list(
                domains["verification_strategies"][int(rng.integers(len(domains["verification_strategies"])))]
            ),
            stopping_mode=domains["stopping_mode"][int(rng.integers(len(domains["stopping_mode"])))],
        )
        return self._repair(cand)

    def crossover(self, p1: CandidateConfig, p2: CandidateConfig, rng: np.random.Generator) -> CandidateConfig:
        """Representation-aware uniform crossover over all 8 orchestration genes."""
        child = CandidateConfig(
            roles=list(p1.roles if rng.random() < 0.5 else p2.roles),
            topology=p1.topology if rng.random() < 0.5 else p2.topology,
            model_profile=p1.model_profile if rng.random() < 0.5 else p2.model_profile,
            comm_mode=p1.comm_mode if rng.random() < 0.5 else p2.comm_mode,
            tool_profile=p1.tool_profile if rng.random() < 0.5 else p2.tool_profile,
            budget_fraction=p1.budget_fraction if rng.random() < 0.5 else p2.budget_fraction,
            verification_strategies=list(
                p1.verification_strategies if rng.random() < 0.5 else p2.verification_strategies
            ),
            stopping_mode=p1.stopping_mode if rng.random() < 0.5 else p2.stopping_mode,
        )
        return self._repair(child)

    def mutate(self, cand: CandidateConfig, domains: dict[str, list[Any]], rng: np.random.Generator) -> CandidateConfig:
        """Valid discrete mutation across randomly selected gene positions."""
        c = cand.copy()
        gene_keys = list(domains.keys())
        n_mut = 1 if rng.random() < 0.75 else 2
        for k in rng.choice(gene_keys, size=min(n_mut, len(gene_keys)), replace=False):
            opts = domains[k]
            if len(opts) <= 1:
                continue
            val = opts[int(rng.integers(len(opts)))]
            if k == "roles":
                c.roles = list(val)
            elif k == "verification_strategies":
                c.verification_strategies = list(val)
            else:
                setattr(c, k, val)
        return self._repair(c)

    def _tournament_select(self, pop: list[CandidateConfig], rng: np.random.Generator) -> CandidateConfig:
        """Binary tournament using NSGA-II crowded-comparison operator."""
        i, j = rng.integers(len(pop), size=2)
        a, b = pop[int(i)], pop[int(j)]
        if a.rank < b.rank:
            return a
        if b.rank < a.rank:
            return b
        return a if a.crowding_distance >= b.crowding_distance else b

    # ── Objective Estimator (Analytical Prior + Empirical Calibration) ───────

    def estimate_objectives(
        self,
        cand: CandidateConfig,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> ObjectiveVector:
        """
        Estimate [Q, S, R, C, L, M] using analytical priors explicitly blended
        with NORMALIZED historical experience observations (including reliability).
        """
        c = features.complexity_estimate
        n = len(cand.roles)
        role_set = set(cand.roles)

        match = 0.0
        if features.task_type == "code" and "coder" in role_set:
            match += 0.14
        if features.task_type == "math" and "verifier" in role_set:
            match += 0.12
        if features.task_type in ("research", "web") and "researcher" in role_set:
            match += 0.10
        if features.task_type in ("research", "web") and "summarizer" in role_set:
            match += 0.05
        if c > 0.60 and "critic" in role_set:
            match += 0.08

        mp_q = {"fast": -0.06, "balanced": 0.03, "strong": 0.10}[cand.model_profile]
        mp_cost = {"fast": 0.18, "balanced": 0.42, "strong": 0.78}[cand.model_profile]
        mp_lat = {"fast": 0.18, "balanced": 0.40, "strong": 0.68}[cand.model_profile]

        tool_q = {"minimal": -0.03, "standard": 0.00, "extended": 0.04}[cand.tool_profile]
        tool_cost = {"minimal": -0.02, "standard": 0.00, "extended": 0.05}[cand.tool_profile]
        tool_lat = {"minimal": -0.02, "standard": 0.00, "extended": 0.04}[cand.tool_profile]

        topo_q = {
            TopologyType.CHAIN: 0.00,
            TopologyType.STAR: 0.035,
            TopologyType.HIERARCHICAL: 0.065 if (n >= 4 and c > 0.55) else 0.02,
            TopologyType.MESH: 0.04 if c > 0.75 else -0.015,
        }[cand.topology]
        raw_edges = {
            TopologyType.CHAIN: max(0, n - 1),
            TopologyType.STAR: max(0, n - 1),
            TopologyType.HIERARCHICAL: max(0, n),
            TopologyType.MESH: n * (n - 1) // 2,
        }[cand.topology]

        comm_factor = {
            CommunicationMode.IRIS: 0.62,
            CommunicationMode.STATIC: 0.85,
            CommunicationMode.FULL: 1.00,
        }[cand.comm_mode]
        raw_msgs = raw_edges * 2 * (3 if cand.stopping_mode == StoppingMode.FIXED else 2) * comm_factor
        comm_prior = self.normalizer.normalize_messages(raw_msgs)

        n_verif = len(cand.verification_strategies)
        verif_bonus = 0.055 * min(n_verif, 3) * (0.6 + 0.4 * c)
        verif_cost = 0.065 * n_verif
        verif_lat = 0.075 * n_verif

        # Budget fraction trades cost/latency cap vs capacity
        bf = cand.budget_fraction
        bf_q_pen = 0.08 * (1.0 - bf)
        capacity = min(1.0, 0.35 + 0.14 * n + match + mp_q + topo_q + tool_q)
        complexity_penalty = max(0.0, (c - capacity) * 0.45)

        q_prior = float(np.clip(0.54 + 0.22 * (n / 6.0) + match + mp_q + tool_q + topo_q + verif_bonus - complexity_penalty - bf_q_pen, 0.05, 0.99))
        s_prior = float(np.clip(q_prior * 0.95 + (0.04 if "verifier" in role_set else -0.04) - 0.10 * max(0.0, c - 0.55) * (1.0 - n / 6.0), 0.05, 0.99))
        r_prior = float(np.clip(0.45 + 0.15 * n_verif + (0.10 if "critic" in role_set else 0.0) + (0.08 if "verifier" in role_set else 0.0), 0.05, 0.99))

        cost_prior = float(np.clip((0.05 + (n / 6.0) * 0.45 * mp_cost + verif_cost + tool_cost + 0.12 * comm_prior) * (0.65 + 0.35 * bf), 0.02, 1.0))
        lat_prior = float(np.clip((0.05 + (n / 6.0) * 0.42 * mp_lat + verif_lat + tool_lat + 0.18 * comm_prior) * (0.70 + 0.30 * bf), 0.02, 1.0))

        if cand.stopping_mode == StoppingMode.IRIS:
            cost_prior = max(0.02, cost_prior * 0.86)
            lat_prior = max(0.02, lat_prior * 0.84)
        elif cand.stopping_mode == StoppingMode.CONFIDENCE:
            cost_prior = max(0.02, cost_prior * 0.92)
            lat_prior = max(0.02, lat_prior * 0.91)

        # ── Empirical Calibration (Normalized consistently via ObjectiveNormalizer) ──
        exp_support = 0.0
        n_support = 0
        uncertainty = 0.25  # Prior epistemic uncertainty without empirical traces

        if experiences:
            sim_weights = []
            q_obs, s_obs, r_obs, c_obs, l_obs, m_obs = [], [], [], [], [], []
            for trace in experiences:
                action = getattr(trace, "action", None)
                if action is None:
                    continue
                if isinstance(action, dict):
                    t_roles = set(action.get("agent_composition", {}).get("roles", []))
                    t_topo = action.get("topology", {}).get("type", "")
                    t_comm = action.get("communication_policy", {}).get("mode", "")
                else:
                    t_roles = set(action.agent_composition.roles)
                    t_topo = action.topology.topology_type.value
                    t_comm = action.communication_policy.mode.value

                union = max(len(role_set | t_roles), 1)
                role_sim = len(role_set & t_roles) / union
                topo_sim = 1.0 if t_topo == cand.topology.value else 0.0
                comm_sim = 1.0 if t_comm == cand.comm_mode.value else 0.0
                act_sim = 0.55 * role_sim + 0.30 * topo_sim + 0.15 * comm_sim
                if act_sim < 0.25:
                    continue

                w = act_sim ** 2
                sim_weights.append(w)
                q_obs.append(float(getattr(trace, "quality_score", q_prior)))
                s_obs.append(1.0 if getattr(trace, "success", False) else 0.0)
                vp = getattr(trace, "verification_passed", None)
                errs = int(getattr(trace, "error_count", 0))
                rec = bool(getattr(trace, "recovered", False))
                r_val = (0.6 if vp is True else (0.3 if vp is None else 0.0)) + (0.2 if (errs == 0 or rec) else 0.0) + 0.2 * math.exp(-0.5 * errs)
                r_obs.append(float(np.clip(r_val, 0.0, 1.0)))
                c_obs.append(self.normalizer.normalize_cost(float(getattr(trace, "cost_usd", 0.0))))
                l_obs.append(self.normalizer.normalize_latency(float(getattr(trace, "latency_seconds", 0.0))))
                m_obs.append(self.normalizer.normalize_messages(float(getattr(trace, "total_messages", 0.0))))

            if sim_weights:
                w_arr = np.array(sim_weights, dtype=np.float64)
                total_w = float(np.sum(w_arr))
                w_norm = w_arr / max(total_w, 1e-9)
                alpha = min(0.65, total_w / (total_w + 1.5))
                exp_support = alpha
                n_support = len(sim_weights)
                uncertainty = float(np.clip(0.25 * (1.0 - alpha) + (float(np.std(q_obs)) if len(q_obs) > 1 else 0.08), 0.02, 0.5))

                q_prior = float((1 - alpha) * q_prior + alpha * np.dot(w_norm, q_obs))
                s_prior = float((1 - alpha) * s_prior + alpha * np.dot(w_norm, s_obs))
                r_prior = float((1 - alpha) * r_prior + alpha * np.dot(w_norm, r_obs))
                cost_prior = float((1 - alpha) * cost_prior + alpha * np.dot(w_norm, c_obs))
                lat_prior = float((1 - alpha) * lat_prior + alpha * np.dot(w_norm, l_obs))
                comm_prior = float((1 - alpha) * comm_prior + alpha * np.dot(w_norm, m_obs))

        cand.experience_support = exp_support
        return ObjectiveVector(
            quality=float(np.clip(q_prior, 0.0, 1.0)),
            success=float(np.clip(s_prior, 0.0, 1.0)),
            reliability=float(np.clip(r_prior, 0.0, 1.0)),
            cost=float(np.clip(cost_prior, 0.0, 1.0)),
            latency=float(np.clip(lat_prior, 0.0, 1.0)),
            communication=float(np.clip(comm_prior, 0.0, 1.0)),
            uncertainty=uncertainty,
            n_empirical_support=n_support,
        )

    # ── Archive Maintenance ───────────────────────────────────────────────────

    def _update_archive(
        self,
        archive: dict[tuple, CandidateConfig],
        new_candidates: list[CandidateConfig],
    ) -> list[CandidateConfig]:
        for c in new_candidates:
            archive[c.signature] = c
        items = list(archive.values())
        if not items:
            return []
        mat = np.vstack([c.objective.as_min_array_6d() for c in items])
        fronts = fast_non_dominated_sort(mat)
        nd_items = [items[i] for i in fronts[0]] if fronts else items
        archive.clear()
        for c in nd_items:
            archive[c.signature] = c
        return nd_items

    # ── Main Optimization Entrypoint ──────────────────────────────────────────

    def optimize(
        self,
        features: TaskFeatures,
        experiences: list[Any],
        weights: ObjectiveWeights | None = None,
        mode: str = "pareto_nsga2",
        use_dynamic_topology: bool = True,
        use_comm_control: bool = True,
        use_resource_optimization: bool = True,
        use_verification: bool = True,
        stopping_mode: StoppingMode = StoppingMode.IRIS,
        comm_mode: CommunicationMode = CommunicationMode.IRIS,
        track_convergence: bool = True,
        eval_budget: int | None = None,
        seed: int | None = None,
    ) -> OptimizationResult:
        """
        Execute genuine discrete search within a fixed evaluation budget.
        Modes:
          - pareto_nsga2:           Genuine discrete NSGA-II with crossover, mutation, archive
          - weighted_scalarization: Equal-budget random search scored by linear scalarization
          - random_search:          Equal-budget random search maintaining Pareto archive
        """
        weights = weights or ObjectiveWeights()
        run_seed = self.seed if seed is None else seed
        rng = np.random.default_rng(run_seed)

        domains = self._gene_domains(
            features=features,
            use_dynamic_topology=use_dynamic_topology,
            use_comm_control=use_comm_control,
            use_resource_optimization=use_resource_optimization,
            use_verification=use_verification,
            stopping_mode=stopping_mode,
            comm_mode=comm_mode,
        )

        # Equal evaluation budget for fair algorithm comparison
        pop_size = self.population_size
        budget = eval_budget if eval_budget is not None else pop_size * (1 + self.n_generations // 2)
        seen_sigs: set[tuple] = set()
        evaluated: list[CandidateConfig] = []
        archive: dict[tuple, CandidateConfig] = {}
        dups_skipped = 0
        conv_3d: list[float] = []
        conv_6d: list[float] = []

        def _eval_and_record(c: CandidateConfig) -> bool:
            nonlocal dups_skipped
            if c.signature in seen_sigs:
                dups_skipped += 1
                return False
            seen_sigs.add(c.signature)
            c.objective = self.estimate_objectives(c, features, experiences)
            evaluated.append(c)
            return True

        # Initialize random unique population (no full-space pre-evaluation)
        attempts = 0
        pop: list[CandidateConfig] = []
        while len(pop) < pop_size and len(evaluated) < budget and attempts < pop_size * 10:
            attempts += 1
            cand = self._random_candidate(rng, domains)
            if _eval_and_record(cand):
                pop.append(cand)

        if not pop:
            cand = self._random_candidate(rng, domains)
            cand.objective = self.estimate_objectives(cand, features, experiences)
            pop = [cand]
            evaluated = [cand]

        def _rank_population(items: list[CandidateConfig]) -> None:
            mat = np.vstack([c.objective.as_min_array_6d() for c in items])
            fronts = fast_non_dominated_sort(mat)
            for r, f in enumerate(fronts):
                cd = crowding_distance(mat, f)
                for idx in f:
                    items[idx].rank = r
                    items[idx].crowding_distance = cd[idx]

        _rank_population(pop)
        pareto_archive = self._update_archive(archive, pop)
        n_gens_done = 1

        ref_3d = np.array([1.05, 1.05, 1.05])
        ref_6d = np.array([1.05] * 6)

        if mode == "pareto_nsga2":
            for gen in range(self.n_generations):
                if len(evaluated) >= budget:
                    break
                n_off = max(4, pop_size // 2)
                offspring: list[CandidateConfig] = []
                tries = 0
                while len(offspring) < n_off and len(evaluated) < budget and tries < n_off * 12:
                    tries += 1
                    p1 = self._tournament_select(pop, rng)
                    p2 = self._tournament_select(pop, rng)
                    child = self.crossover(p1, p2, rng) if rng.random() < self.crossover_rate else p1.copy()
                    if rng.random() < self.mutation_rate:
                        child = self.mutate(child, domains, rng)
                    if _eval_and_record(child):
                        offspring.append(child)

                if offspring:
                    combined = pop + offspring
                    _rank_population(combined)
                    combined.sort(key=lambda c: (c.rank, -c.crowding_distance))
                    pop = combined[:pop_size]
                    pareto_archive = self._update_archive(archive, offspring)

                n_gens_done = gen + 1
                if track_convergence:
                    qcl_mat = np.vstack([c.objective.as_qcl_min_array() for c in pareto_archive])
                    hv3 = compute_hypervolume(qcl_mat, ref_point=ref_3d, n_samples=1200, seed=run_seed)
                    # Enforce monotonic archive tracking (guard MC sampling variance)
                    conv_3d.append(max(conv_3d[-1], hv3) if conv_3d else hv3)
                    m6 = np.vstack([c.objective.as_min_array_6d() for c in pareto_archive])
                    hv6 = compute_hypervolume(m6, ref_point=ref_6d, n_samples=1200, seed=run_seed)
                    conv_6d.append(max(conv_6d[-1], hv6) if conv_6d else hv6)
        elif mode == "weighted_scalarization":
            # Distinct multi-weight greedy scalarization search (same eval budget, NOT random search)
            weight_sweep = [
                ObjectiveWeights(0.15 + 0.40 * t, 0.15 + 0.15 * t, 0.15, 0.30 - 0.22 * t, 0.17 - 0.12 * t, 0.08)
                for t in np.linspace(0.0, 1.0, 8)
            ]
            current = max(pop, key=lambda c: c.objective.scalarize(weight_sweep[0]))
            step_i = 0
            tries = 0
            while len(evaluated) < budget and tries < budget * 12:
                tries += 1
                w = weight_sweep[step_i % len(weight_sweep)]
                # Greedy single-gene mutation neighbor of current incumbent for weight w
                nbr = self.mutate(current, domains, rng)
                if _eval_and_record(nbr):
                    if nbr.objective.scalarize(w) >= current.objective.scalarize(w):
                        current = nbr
                    pareto_archive = self._update_archive(archive, [nbr])
                    if len(evaluated) % max(4, pop_size // 2) == 0:
                        step_i += 1
                        current = max(evaluated, key=lambda c: c.objective.scalarize(weight_sweep[step_i % len(weight_sweep)]))
                        if track_convergence:
                            qcl_mat = np.vstack([c.objective.as_qcl_min_array() for c in pareto_archive])
                            hv3 = compute_hypervolume(qcl_mat, ref_point=ref_3d, n_samples=1000, seed=run_seed)
                            conv_3d.append(max(conv_3d[-1], hv3) if conv_3d else hv3)
                            m6 = np.vstack([c.objective.as_min_array_6d() for c in pareto_archive])
                            hv6 = compute_hypervolume(m6, ref_point=ref_6d, n_samples=1000, seed=run_seed)
                            conv_6d.append(max(conv_6d[-1], hv6) if conv_6d else hv6)
            n_gens_done = max(1, len(conv_3d))
        else:
            # Independent uniform random search maintaining its Pareto archive (distinct RNG stream)
            rs_rng = np.random.default_rng(run_seed + 10_000)
            tries = 0
            while len(evaluated) < budget and tries < budget * 8:
                tries += 1
                cand = self._random_candidate(rs_rng, domains)
                if _eval_and_record(cand):
                    pareto_archive = self._update_archive(archive, [cand])
                    if track_convergence and len(evaluated) % max(4, pop_size // 2) == 0:
                        qcl_mat = np.vstack([c.objective.as_qcl_min_array() for c in pareto_archive])
                        hv3 = compute_hypervolume(qcl_mat, ref_point=ref_3d, n_samples=1000, seed=run_seed)
                        conv_3d.append(max(conv_3d[-1], hv3) if conv_3d else hv3)
                        m6 = np.vstack([c.objective.as_min_array_6d() for c in pareto_archive])
                        hv6 = compute_hypervolume(m6, ref_point=ref_6d, n_samples=1000, seed=run_seed)
                        conv_6d.append(max(conv_6d[-1], hv6) if conv_6d else hv6)
            n_gens_done = max(1, len(conv_3d))

        # Select final configuration
        if mode == "weighted_scalarization":
            selected = max(evaluated, key=lambda c: c.objective.scalarize(weights))
        else:
            selected = max(pareto_archive, key=lambda c: c.objective.scalarize(weights))

        if track_convergence:
            qcl_final = np.vstack([c.objective.as_qcl_min_array() for c in pareto_archive])
            hv3_res = compute_hypervolume_detailed(qcl_final, ref_point=ref_3d, n_samples=2500, seed=run_seed)
            m6_final = np.vstack([c.objective.as_min_array_6d() for c in pareto_archive])
            hv6_res = compute_hypervolume_detailed(m6_final, ref_point=ref_6d, n_samples=2500, seed=run_seed)
            hv3_val, hv3_se, hv6_val = hv3_res.value, hv3_res.std_error, hv6_res.value
        else:
            hv3_val, hv3_se, hv6_val = 0.0, 0.0, 0.0

        return OptimizationResult(
            selected=selected,
            pareto_front=pareto_archive,
            all_candidates=evaluated,
            n_evaluated=len(evaluated),
            n_generations=n_gens_done,
            experience_influence=float(selected.experience_support),
            hypervolume=hv3_val,
            hypervolume_6d=hv6_val,
            hypervolume_3d=hv3_val,
            hypervolume_3d_se=hv3_se,
            mode=mode,
            convergence_history=conv_3d,
            convergence_history_6d=conv_6d,
            n_duplicates_skipped=dups_skipped,
            normalizer=self.normalizer.to_dict(),
        )
