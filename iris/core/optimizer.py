"""
IRIS — Multi-Objective Orchestration Optimizer
Implements the formal multi-objective problem over orchestration configuration space X:

    Maximize F(x) = [Q(x), S(x), R(x)]   (quality, task success, reliability/recovery)
    Minimize G(x) = [C(x), L(x), M(x)]   (cost, latency, communication overhead)

where x = (A, T, M_tier, C_comm, U, R_res, V, Z) is the 8-tuple orchestration action.

Includes:
  - Feasible candidate generator spanning agent teams, topologies, model tiers,
    communication pruning, verification strategies, and stopping policies
  - Experience-calibrated surrogate objective estimator (kernel-weighted kNN with
    outcome utility and uncertainty-aware adaptation)
  - True NSGA-II non-dominated sorting + crowding distance selector
  - Weighted scalarization selector
  - Pareto-front metrics: Hypervolume (HV), Inverted Generational Distance (IGD)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from iris.core.orchestration import (
    AgentComposition,
    CommunicationMode,
    CommunicationPolicy,
    ModelAllocation,
    ModelTier,
    OrchestrationAction,
    ResourceAllocation,
    StoppingMode,
    StoppingPolicy,
    TopologyConfig,
    TopologyType,
    ToolAllocation,
    VerificationPolicy,
    VerificationStrategy,
)
from iris.core.task_encoder import TaskFeatures


@dataclass
class ObjectiveVector:
    """
    6-dimensional multi-objective evaluation vector for a configuration x.
    Maximize: quality, success, reliability
    Minimize: cost, latency, communication
    """
    quality: float       # Q(x) in [0, 1]  ↑
    success: float       # S(x) in [0, 1]  ↑
    reliability: float   # R(x) in [0, 1]  ↑
    cost: float          # C(x) in [0, 1] normalized  ↓
    latency: float       # L(x) in [0, 1] normalized  ↓
    communication: float # M(x) in [0, 1] normalized  ↓

    def as_min_array(self) -> np.ndarray:
        """Convert to 6D minimization vector [1-Q, 1-S, 1-R, C, L, M]."""
        return np.array([
            1.0 - self.quality,
            1.0 - self.success,
            1.0 - self.reliability,
            self.cost,
            self.latency,
            self.communication,
        ], dtype=np.float64)

    def as_qcl_min_array(self) -> np.ndarray:
        """3D minimization vector [1-Q, C, L] for 3D Pareto/HV analysis."""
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

    def to_dict(self) -> dict[str, float]:
        return {
            "quality": round(self.quality, 4),
            "success": round(self.success, 4),
            "reliability": round(self.reliability, 4),
            "cost": round(self.cost, 4),
            "latency": round(self.latency, 4),
            "communication": round(self.communication, 4),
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


@dataclass
class CandidateConfig:
    """A discrete point x in the orchestration action space X."""
    roles: list[str]
    topology: TopologyType
    model_profile: str          # "fast" | "balanced" | "strong"
    comm_mode: CommunicationMode
    verification_strategies: list[VerificationStrategy]
    stopping_mode: StoppingMode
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
            tuple(sorted(s.value for s in self.verification_strategies)),
            self.stopping_mode.value,
        )


@dataclass
class OptimizationResult:
    """Full auditable output of an optimization step."""
    selected: CandidateConfig
    pareto_front: list[CandidateConfig]
    all_candidates: list[CandidateConfig]
    n_evaluated: int
    n_generations: int
    experience_influence: float
    hypervolume: float
    mode: str
    convergence_history: list[float] = field(default_factory=list)


# ─── Pareto Dominance & Metrics ──────────────────────────────────────────────

def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if minimization vector a Pareto-dominates b."""
    return bool(np.all(a <= b) and np.any(a < b))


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


def compute_hypervolume(
    front: np.ndarray,
    ref_point: np.ndarray | None = None,
    n_samples: int = 4000,
    seed: int = 42,
) -> float:
    """
    Compute hypervolume indicator for a non-dominated minimization front.
    - Exact sweep for 2D.
    - Deterministic Monte-Carlo Lebesgue integration inside [0, ref_point] for >=3D.
    """
    if len(front) == 0:
        return 0.0
    d = front.shape[1]
    if ref_point is None:
        ref_point = np.ones(d, dtype=np.float64) * 1.1

    # Filter points strictly inside reference box
    valid_mask = np.all(front < ref_point, axis=1)
    pts = np.clip(front[valid_mask], 0.0, ref_point)
    if len(pts) == 0:
        return 0.0

    if d == 2:
        order = np.argsort(pts[:, 0])
        pts = pts[order]
        hv = 0.0
        prev_y = ref_point[1]
        for x, y in pts:
            if y < prev_y:
                hv += (ref_point[0] - x) * (prev_y - y)
                prev_y = y
        return float(hv)

    rng = np.random.default_rng(seed)
    box_vol = float(np.prod(ref_point))
    samples = rng.uniform(0.0, ref_point, size=(n_samples, d))
    # A sample is dominated if there exists a point p <= sample in all dims
    dominated = np.zeros(n_samples, dtype=bool)
    for p in pts:
        dominated |= np.all(p <= samples, axis=1)
    return float(box_vol * np.mean(dominated))


def compute_igd(front: np.ndarray, reference_front: np.ndarray) -> float:
    """Inverted Generational Distance (lower is better)."""
    if len(front) == 0 or len(reference_front) == 0:
        return float("inf")
    dists = []
    for ref in reference_front:
        d = np.min(np.linalg.norm(front - ref, axis=1))
        dists.append(d)
    return float(np.mean(dists))


# ─── Multi-Objective Optimizer ───────────────────────────────────────────────

class MultiObjectiveOptimizer:
    """
    Experience-guided multi-objective optimizer over the IRIS orchestration space.
    Uses task-state priors calibrated by retrieved historical execution traces.
    """

    def __init__(
        self,
        max_agents: int = 6,
        min_agents: int = 1,
        population_size: int = 16,
        n_generations: int = 8,
        seed: int = 42,
    ):
        self.max_agents = max_agents
        self.min_agents = min_agents
        self.population_size = population_size
        self.n_generations = n_generations
        self.seed = seed

    def generate_candidates(
        self,
        features: TaskFeatures,
        use_dynamic_topology: bool = True,
        use_comm_control: bool = True,
        use_resource_optimization: bool = True,
        use_verification: bool = True,
        stopping_mode: StoppingMode = StoppingMode.IRIS,
        comm_mode: CommunicationMode = CommunicationMode.IRIS,
    ) -> list[CandidateConfig]:
        """Generate a diverse feasible set of candidate orchestration configurations."""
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
        # Respect min/max agent bounds
        role_sets = [
            list(dict.fromkeys(rs))[: self.max_agents]
            for rs in role_sets
            if self.min_agents <= len(rs) <= self.max_agents
        ]
        if not role_sets:
            role_sets = [["planner"][: self.max_agents]]
        # Deduplicate
        unique_role_sets: list[list[str]] = []
        seen_rs: set[tuple[str, ...]] = set()
        for rs in role_sets:
            key = tuple(rs)
            if key not in seen_rs:
                seen_rs.add(key)
                unique_role_sets.append(rs)

        topologies = (
            [TopologyType.CHAIN, TopologyType.STAR, TopologyType.HIERARCHICAL, TopologyType.MESH]
            if use_dynamic_topology
            else [TopologyType.STAR]
        )
        model_profiles = (
            ["fast", "balanced", "strong"]
            if use_resource_optimization
            else ["balanced"]
        )
        effective_comm = (
            [CommunicationMode.IRIS, CommunicationMode.STATIC]
            if use_comm_control
            else [comm_mode]
        )
        verif_sets = (
            [
                [VerificationStrategy.SELF_CONSISTENCY],
                [VerificationStrategy.SELF_CONSISTENCY, VerificationStrategy.CROSS_AGENT],
                [VerificationStrategy.SELF_CONSISTENCY, VerificationStrategy.CROSS_AGENT, VerificationStrategy.LLM_JUDGE],
            ]
            if use_verification
            else [[]]
        )

        candidates: list[CandidateConfig] = []
        for rs in unique_role_sets:
            for topo in topologies:
                if len(rs) <= 2 and topo in (TopologyType.HIERARCHICAL, TopologyType.MESH):
                    continue
                for mp in model_profiles:
                    for cm in effective_comm:
                        for vs in verif_sets:
                            candidates.append(
                                CandidateConfig(
                                    roles=rs,
                                    topology=topo,
                                    model_profile=mp,
                                    comm_mode=cm,
                                    verification_strategies=vs,
                                    stopping_mode=stopping_mode,
                                )
                            )
        return candidates

    def estimate_objectives(
        self,
        cand: CandidateConfig,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> ObjectiveVector:
        """
        Estimate [Q(x), S(x), R(x), C(x), L(x), M(x)] using a calibrated
        analytical prior blended with empirical evidence from retrieved experiences.
        """
        c = features.complexity_estimate
        n = len(cand.roles)
        role_set = set(cand.roles)

        # Role-task match bonus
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

        # Model profile quality & cost factors
        mp_q = {"fast": -0.07, "balanced": 0.03, "strong": 0.11}[cand.model_profile]
        mp_cost = {"fast": 0.18, "balanced": 0.42, "strong": 0.78}[cand.model_profile]
        mp_lat = {"fast": 0.18, "balanced": 0.40, "strong": 0.68}[cand.model_profile]

        # Topology factor (quality vs communication)
        topo_q = {
            TopologyType.CHAIN: 0.00,
            TopologyType.STAR: 0.04,
            TopologyType.HIERARCHICAL: 0.07 if (n >= 4 and c > 0.55) else 0.02,
            TopologyType.MESH: 0.05 if c > 0.75 else -0.01,
        }[cand.topology]
        topo_comm = {
            TopologyType.CHAIN: max(0.05, (n - 1) / 15.0),
            TopologyType.STAR: max(0.08, (n - 1) / 11.0),
            TopologyType.HIERARCHICAL: max(0.10, n / 10.0),
            TopologyType.MESH: min(1.0, (n * (n - 1) / 2.0) / 15.0),
        }[cand.topology]

        # Communication pruning factor
        comm_factor = {
            CommunicationMode.IRIS: 0.60,
            CommunicationMode.STATIC: 0.85,
            CommunicationMode.FULL: 1.00,
        }[cand.comm_mode]
        comm_overhead = min(1.0, topo_comm * comm_factor)

        # Verification factor
        n_verif = len(cand.verification_strategies)
        verif_bonus = 0.06 * min(n_verif, 3) * (0.6 + 0.4 * c)
        verif_cost = 0.07 * n_verif
        verif_lat = 0.08 * n_verif

        # Team capacity vs task complexity
        capacity = min(1.0, (0.35 + 0.14 * n + match + mp_q + topo_q))
        complexity_penalty = max(0.0, (c - capacity) * 0.45)

        q_prior = float(np.clip(0.56 + 0.22 * (n / 6.0) + match + mp_q + topo_q + verif_bonus - complexity_penalty, 0.05, 0.99))
        s_prior = float(np.clip(q_prior * 0.96 + (0.04 if "verifier" in role_set else -0.04) - 0.10 * max(0.0, c - 0.55) * (1.0 - n / 6.0), 0.05, 0.99))
        r_prior = float(np.clip(0.45 + 0.16 * n_verif + (0.10 if "critic" in role_set else 0.0) + (0.08 if "verifier" in role_set else 0.0), 0.05, 0.99))

        cost_prior = float(np.clip(0.06 + (n / 6.0) * 0.45 * mp_cost + verif_cost + 0.12 * comm_overhead, 0.02, 1.0))
        lat_prior = float(np.clip(0.06 + (n / 6.0) * 0.42 * mp_lat + verif_lat + 0.18 * comm_overhead, 0.02, 1.0))
        if cand.stopping_mode == StoppingMode.IRIS:
            cost_prior = max(0.02, cost_prior * 0.86)
            lat_prior = max(0.02, lat_prior * 0.84)
        elif cand.stopping_mode == StoppingMode.CONFIDENCE:
            cost_prior = max(0.02, cost_prior * 0.92)
            lat_prior = max(0.02, lat_prior * 0.91)

        # ── Experience Calibration (Outcome-Aware Kernel Blending) ────────────
        exp_support = 0.0
        if experiences:
            sim_weights = []
            q_obs, s_obs, c_obs, l_obs, m_obs = [], [], [], [], []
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

                # Action-space Jaccard similarity
                union = max(len(role_set | t_roles), 1)
                role_sim = len(role_set & t_roles) / union
                topo_sim = 1.0 if t_topo == cand.topology.value else 0.0
                comm_sim = 1.0 if t_comm == cand.comm_mode.value else 0.0
                act_sim = 0.55 * role_sim + 0.30 * topo_sim + 0.15 * comm_sim

                if act_sim < 0.25:
                    continue
                # Weight by similarity * outcome reliability
                w = act_sim ** 2
                sim_weights.append(w)
                q_obs.append(float(getattr(trace, "quality_score", q_prior)))
                s_obs.append(1.0 if getattr(trace, "success", False) else 0.0)
                c_obs.append(min(1.0, float(getattr(trace, "cost_usd", cost_prior))))
                l_obs.append(min(1.0, float(getattr(trace, "latency_seconds", 60.0)) / 120.0))
                m_obs.append(min(1.0, float(getattr(trace, "total_messages", 10)) / 50.0))

            if sim_weights:
                w_arr = np.array(sim_weights, dtype=np.float64)
                total_w = float(np.sum(w_arr))
                w_norm = w_arr / max(total_w, 1e-9)
                alpha = min(0.65, total_w / (total_w + 1.5))  # Bayesian shrinkage
                exp_support = alpha

                q_prior = float((1 - alpha) * q_prior + alpha * np.dot(w_norm, q_obs))
                s_prior = float((1 - alpha) * s_prior + alpha * np.dot(w_norm, s_obs))
                cost_prior = float((1 - alpha) * cost_prior + alpha * np.dot(w_norm, c_obs))
                lat_prior = float((1 - alpha) * lat_prior + alpha * np.dot(w_norm, l_obs))
                comm_overhead = float((1 - alpha) * comm_overhead + alpha * np.dot(w_norm, m_obs))

        cand.experience_support = exp_support
        return ObjectiveVector(
            quality=float(np.clip(q_prior, 0.0, 1.0)),
            success=float(np.clip(s_prior, 0.0, 1.0)),
            reliability=float(np.clip(r_prior, 0.0, 1.0)),
            cost=float(np.clip(cost_prior, 0.0, 1.0)),
            latency=float(np.clip(lat_prior, 0.0, 1.0)),
            communication=float(np.clip(comm_overhead, 0.0, 1.0)),
        )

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
    ) -> OptimizationResult:
        """
        Solve the multi-objective orchestration optimization problem.
        """
        weights = weights or ObjectiveWeights()
        candidates = self.generate_candidates(
            features=features,
            use_dynamic_topology=use_dynamic_topology,
            use_comm_control=use_comm_control,
            use_resource_optimization=use_resource_optimization,
            use_verification=use_verification,
            stopping_mode=stopping_mode,
            comm_mode=comm_mode,
        )

        # Evaluate all feasible candidates
        for cand in candidates:
            cand.objective = self.estimate_objectives(cand, features, experiences)

        rng = np.random.default_rng(self.seed)
        convergence_history: list[float] = []

        if mode == "pareto_nsga2" and len(candidates) > 1:
            # Initialize population from feasible set
            pop_size = min(self.population_size, len(candidates))
            pop_indices = rng.choice(len(candidates), size=pop_size, replace=False).tolist()
            pop = [candidates[i] for i in pop_indices]

            for _gen in range(self.n_generations):
                # Offspring: sample new candidates from pool (crossover/mutation analogs)
                remaining = [c for c in candidates if c.signature not in {p.signature for p in pop}]
                n_off = min(pop_size // 2, len(remaining))
                offspring = (
                    [remaining[i] for i in rng.choice(len(remaining), size=n_off, replace=False)]
                    if n_off > 0
                    else []
                )
                combined = pop + offspring
                obj_mat = np.vstack([c.objective.as_min_array() for c in combined])
                fronts = fast_non_dominated_sort(obj_mat)

                # Environmental selection via rank + crowding distance
                new_pop: list[CandidateConfig] = []
                for rank, front in enumerate(fronts):
                    cd = crowding_distance(obj_mat, front)
                    for idx in front:
                        combined[idx].rank = rank
                        combined[idx].crowding_distance = cd[idx]
                    if len(new_pop) + len(front) <= pop_size:
                        new_pop.extend([combined[idx] for idx in front])
                    else:
                        front_sorted = sorted(front, key=lambda idx: cd[idx], reverse=True)
                        needed = pop_size - len(new_pop)
                        new_pop.extend([combined[idx] for idx in front_sorted[:needed]])
                        break
                pop = new_pop

                # Track convergence via 3D [1-Q, C, L] hypervolume when requested
                if track_convergence:
                    qcl_mat = np.vstack([c.objective.as_qcl_min_array() for c in pop if c.rank == 0])
                    hv = compute_hypervolume(qcl_mat, ref_point=np.array([1.05, 1.05, 1.05]), n_samples=600, seed=self.seed)
                    convergence_history.append(hv)

            # Final Pareto front across full evaluated archive
            all_mat = np.vstack([c.objective.as_min_array() for c in candidates])
            fronts = fast_non_dominated_sort(all_mat)
            pareto = [candidates[i] for i in fronts[0]] if fronts else candidates[:1]
            # Select preferred solution from Pareto front via decision-maker preference weights
            selected = max(pareto, key=lambda c: c.objective.scalarize(weights))
            if track_convergence:
                qcl_final = np.vstack([c.objective.as_qcl_min_array() for c in pareto])
                final_hv = compute_hypervolume(qcl_final, ref_point=np.array([1.05, 1.05, 1.05]), n_samples=1500, seed=self.seed)
            else:
                final_hv = 0.0
            n_gens = self.n_generations
        else:
            # Weighted scalarization over all candidates
            selected = max(candidates, key=lambda c: c.objective.scalarize(weights))
            all_mat = np.vstack([c.objective.as_min_array() for c in candidates])
            fronts = fast_non_dominated_sort(all_mat)
            pareto = [candidates[i] for i in fronts[0]] if fronts else [selected]
            if track_convergence:
                qcl_final = np.vstack([c.objective.as_qcl_min_array() for c in pareto])
                final_hv = compute_hypervolume(qcl_final, ref_point=np.array([1.05, 1.05, 1.05]), n_samples=1200, seed=self.seed)
            else:
                final_hv = 0.0
            convergence_history = [final_hv] if track_convergence else []
            n_gens = 1

        return OptimizationResult(
            selected=selected,
            pareto_front=pareto,
            all_candidates=candidates,
            n_evaluated=len(candidates),
            n_generations=n_gens,
            experience_influence=float(selected.experience_support),
            hypervolume=final_hv,
            mode=mode,
            convergence_history=convergence_history,
        )
