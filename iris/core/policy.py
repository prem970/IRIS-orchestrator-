"""
IRIS — Core Policy Engine
The central controller that jointly determines the 8-tuple orchestration action
O_t = (A, T, M, C, U, R, V, Z) from task state + retrieved experience.

Upgraded with formal Multi-Objective Optimization (NSGA-II / weighted scalarization)
over the feasible orchestration configuration space, alongside the independent
heuristic baseline for controlled ablation studies.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from iris.core.optimizer import (
    MultiObjectiveOptimizer,
    ObjectiveWeights,
    OptimizationResult,
)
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
    TaskState,
    TopologyConfig,
    TopologyType,
    ToolAllocation,
    VerificationPolicy,
    VerificationStrategy,
)
from iris.core.task_encoder import TaskEncoder, TaskFeatures

if TYPE_CHECKING:
    from iris.memory.retriever import ExperienceRetriever
    from iris.memory.trace import OrchestrationTrace

logger = logging.getLogger(__name__)


# ─── Policy Configuration ─────────────────────────────────────────────────────

@dataclass
class PolicyConfig:
    max_agents: int = 6
    min_agents: int = 1
    experience_top_k: int = 5
    experience_similarity_threshold: float = 0.65
    joint_optimization: bool = True         # False -> independent component optimization
    optimization_mode: str = "pareto_nsga2" # "pareto_nsga2" | "weighted_scalarization" | "heuristic"
    retrieval_mode: str = "outcome_aware"   # "none" | "semantic" | "outcome_aware"
    use_dynamic_topology: bool = True
    use_comm_control: bool = True
    use_resource_optimization: bool = True
    use_verification: bool = True
    use_experience: bool = True
    stopping_mode: StoppingMode = StoppingMode.IRIS
    execution_mode: str = "cascade"         # "cascade" (one agent, escalate on failure) | "team"
    comm_mode: CommunicationMode = CommunicationMode.IRIS
    objective_weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    seed: int = 42
    max_output_tokens: int | None = None    # overrides the per-agent output cap


# ─── IRIS Policy ─────────────────────────────────────────────────────────────

class IRISPolicy:
    """
    The IRIS orchestration policy.

    Given a TaskState and retrieved similar experiences, outputs an
    OrchestrationAction that jointly optimizes all 8 orchestration dimensions:
      Maximize F(x) = [Q(x), S(x), R(x)]
      Minimize G(x) = [C(x), L(x), M(x)]
    """

    def __init__(
        self,
        config: PolicyConfig | None = None,
        experience_retriever: "ExperienceRetriever | None" = None,
        llm_provider: Any = None,  # AbstractLLMProvider
    ):
        self.config = config or PolicyConfig()
        self.retriever = experience_retriever
        self.llm = llm_provider
        self.encoder = TaskEncoder()
        self.optimizer = MultiObjectiveOptimizer(
            max_agents=self.config.max_agents,
            min_agents=self.config.min_agents,
            seed=self.config.seed,
        )
        self.last_optimization: OptimizationResult | None = None
        self.last_retrieved_ids: list[str] = []
        self.last_retrieved_splits: list[str] = []
        self.last_retrieval_scores: list[float] = []
        self.last_action_before_memory: dict[str, Any] = {}
        self.last_action_after_memory: dict[str, Any] = {}
        self.last_decision_changed_by_memory: bool = False

    # ── Public API ────────────────────────────────────────────────────────────

    async def decide(
        self,
        task_state: TaskState,
        exclude_task_ids: set[str] | None = None,
        allowed_splits: set[str] | None = None,
        before_timestamp: float | None = None,
    ) -> OrchestrationAction:
        """
        Main entry point: produce the next orchestration action with strict
        split/temporal leakage controls and before/after memory audit logging.
        """
        # 1. Encode the task
        features = self.encoder.encode(
            task_id=task_state.task_id,
            task_text=task_state.task_description,
            constraints=task_state.constraints,
        )
        if task_state.task_type and task_state.task_type != "general":
            features.task_type = task_state.task_type

        # 2. Retrieve similar past experiences (strictly leakage-safe)
        experiences: list[OrchestrationTrace] = []
        self.last_retrieved_ids = []
        self.last_retrieved_splits = []
        self.last_retrieval_scores = []
        self.last_action_before_memory = {}
        self.last_action_after_memory = {}
        self.last_decision_changed_by_memory = False

        if (
            self.retriever is not None
            and self.config.use_experience
            and self.config.retrieval_mode != "none"
        ):
            try:
                excl = set(exclude_task_ids or set())
                excl.add(task_state.task_id)
                scored = await self.retriever.retrieve_scored(
                    features=features,
                    top_k=self.config.experience_top_k,
                    threshold=self.config.experience_similarity_threshold,
                    mode=self.config.retrieval_mode,
                    exclude_task_ids=excl,
                    allowed_splits=allowed_splits,
                    before_timestamp=before_timestamp,
                )
                experiences = [t for t, _, _ in scored]
                self.last_retrieved_ids = [t.trace_id for t, _, _ in scored]
                self.last_retrieved_splits = [t.split for t, _, _ in scored]
                self.last_retrieval_scores = [round(rscore, 4) for _, _, rscore in scored]
            except Exception as exc:
                logger.warning("Experience retrieval failed: %s", exc)

        # 3. Produce orchestration action & measure real memory impact
        if self.config.joint_optimization and self.config.optimization_mode != "heuristic":
            if experiences:
                pre_action = await self._joint_optimize(task_state, features, [])
                self.last_action_before_memory = pre_action.to_dict()
            action = await self._joint_optimize(task_state, features, experiences)
            self.last_action_after_memory = action.to_dict()
            if experiences and self.last_action_before_memory:
                b = self.last_action_before_memory
                a = self.last_action_after_memory
                self.last_decision_changed_by_memory = (
                    b.get("agent_composition", {}).get("roles") != a.get("agent_composition", {}).get("roles")
                    or b.get("topology", {}).get("type") != a.get("topology", {}).get("type")
                    or b.get("model_allocation") != a.get("model_allocation")
                    or b.get("communication_policy", {}).get("mode") != a.get("communication_policy", {}).get("mode")
                    or b.get("stopping_policy", {}).get("mode") != a.get("stopping_policy", {}).get("mode")
                )
        elif self.config.joint_optimization:
            action = await self._joint_decide(task_state, features, experiences)
            self.last_action_after_memory = action.to_dict()
        else:
            action = await self._independent_decide(task_state, features, experiences)
            self.last_action_after_memory = action.to_dict()

        logger.info(
            "IRIS policy decided: agents=%s topology=%s mode=%s joint=%s",
            action.agent_composition.roles,
            action.topology.topology_type.value,
            self.config.optimization_mode,
            self.config.joint_optimization,
        )
        return action

    # ── Formal Joint Multi-Objective Optimization ─────────────────────────────

    async def _joint_optimize(
        self,
        state: TaskState,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> OrchestrationAction:
        """
        Solve the joint multi-objective problem using NSGA-II or weighted scalarization
        calibrated by outcome-aware experience retrieval.
        """
        # Adjust objective weights from task constraints if quality_priority provided
        qp = float(state.constraints.get("quality_priority", features.quality_priority))
        weights = ObjectiveWeights(
            w_quality=0.22 + 0.20 * qp,
            w_success=0.20 + 0.12 * qp,
            w_reliability=0.14 + 0.04 * qp,
            w_cost=0.18 - 0.08 * qp,
            w_latency=0.14 - 0.06 * qp,
            w_communication=0.10 - 0.03 * qp,
        )

        opt = self.optimizer.optimize(
            features=features,
            experiences=experiences,
            weights=weights,
            mode=self.config.optimization_mode,
            use_dynamic_topology=self.config.use_dynamic_topology,
            use_comm_control=self.config.use_comm_control,
            use_resource_optimization=self.config.use_resource_optimization,
            use_verification=self.config.use_verification,
            stopping_mode=self.config.stopping_mode,
            comm_mode=self.config.comm_mode,
            track_convergence=False,
        )
        self.last_optimization = opt
        sel = opt.selected

        action = OrchestrationAction()
        action.agent_composition = AgentComposition(
            roles=list(sel.roles),
            agent_ids=[f"agent_{r}" for r in sel.roles],
        )

        hub = "planner" if "planner" in sel.roles else (sel.roles[0] if sel.roles else None)
        edges = self._build_edges(sel.topology, sel.roles, hub)
        action.topology = TopologyConfig(topology_type=sel.topology, edges=edges, hub_agent=hub)

        action.model_allocation = self._model_allocation_from_profile(sel.roles, sel.model_profile)

        allowed_pairs = list(edges) + [(b, a) for a, b in edges]
        action.communication_policy = CommunicationPolicy(
            mode=sel.comm_mode,
            allowed_pairs=allowed_pairs,
            max_messages_per_round=max(8, len(sel.roles) * 4),
            relevance_threshold=0.55 if features.complexity_estimate < 0.4 else 0.65,
            prune_redundant=(sel.comm_mode == CommunicationMode.IRIS),
        )

        action.tool_allocation = self._allocate_tools(features, action.agent_composition)
        action.resource_allocation = self._allocate_resources(
            features, action.agent_composition, action.model_allocation, state.constraints
        )

        if self.config.use_verification and sel.verification_strategies:
            confidence = min(0.75 + 0.1 * features.complexity_estimate, 0.95)
            action.verification_policy = VerificationPolicy(
                strategies=list(sel.verification_strategies),
                confidence_threshold=confidence,
                max_recovery_attempts=2,
                enabled=True,
            )
        else:
            action.verification_policy = VerificationPolicy(enabled=False, strategies=[])

        action.stopping_policy = self._select_stopping(
            features, state, action.resource_allocation
        )
        action.stopping_policy.mode = sel.stopping_mode
        action.resource_allocation.budget_fraction = sel.budget_fraction

        action.rationale = (
            f"Optimizer: {opt.mode} | Evaluated: {opt.n_evaluated} | "
            f"Pareto front: {len(opt.pareto_front)} | HV: {opt.hypervolume:.4f} | "
            f"Exp influence: {opt.experience_influence:.3f}\n"
            + self._build_rationale(features, action, experiences)
        )
        return action

    # ── Heuristic Joint & Independent Modes (for Ablation) ────────────────────

    async def _joint_decide(
        self,
        state: TaskState,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> OrchestrationAction:
        action = OrchestrationAction()
        action.agent_composition = self._select_agents(features, experiences)
        action.topology = self._select_topology(
            features, action.agent_composition, experiences
        )
        action.model_allocation = self._allocate_models(
            features, action.agent_composition, experiences
        )
        action.communication_policy = self._select_communication(
            features, action.topology, action.agent_composition
        )
        action.tool_allocation = self._allocate_tools(features, action.agent_composition)
        action.resource_allocation = self._allocate_resources(
            features, action.agent_composition, action.model_allocation, state.constraints
        )
        action.verification_policy = self._select_verification(
            features, action.resource_allocation, experiences
        )
        action.stopping_policy = self._select_stopping(
            features, state, action.resource_allocation
        )
        action.rationale = self._build_rationale(features, action, experiences)
        return action

    async def _independent_decide(
        self,
        state: TaskState,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> OrchestrationAction:
        """
        Ablation: each component is decided independently with no cross-component
        joint optimization. Honors explicit ablation flags.
        """
        self.last_optimization = None
        exp = experiences if self.config.use_experience else []
        action = OrchestrationAction()
        action.agent_composition = self._select_agents(features, exp)
        if self.config.use_dynamic_topology:
            action.topology = self._select_topology(features, action.agent_composition, [])
        else:
            hub = action.agent_composition.roles[0] if action.agent_composition.roles else None
            edges = self._build_edges(TopologyType.STAR, action.agent_composition.roles, hub)
            action.topology = TopologyConfig(topology_type=TopologyType.STAR, edges=edges, hub_agent=hub)
        action.model_allocation = self._allocate_models(features, action.agent_composition, [])
        action.communication_policy = self._select_communication(
            features, action.topology, action.agent_composition
        )
        action.communication_policy.mode = self.config.comm_mode
        action.communication_policy.prune_redundant = (
            self.config.use_comm_control and self.config.comm_mode == CommunicationMode.IRIS
        )
        action.tool_allocation = self._allocate_tools(features, action.agent_composition)
        action.resource_allocation = self._allocate_resources(
            features, action.agent_composition, action.model_allocation, state.constraints
        )
        if self.config.use_verification:
            action.verification_policy = self._select_verification(
                features, action.resource_allocation, []
            )
        else:
            action.verification_policy = VerificationPolicy(enabled=False, strategies=[])
        action.stopping_policy = self._select_stopping(features, state, action.resource_allocation)
        action.stopping_policy.mode = self.config.stopping_mode
        action.rationale = "[Independent optimization — no joint cross-component reasoning]"
        return action

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _model_allocation_from_profile(self, roles: list[str], profile: str) -> ModelAllocation:
        alloc = ModelAllocation()
        for role in roles:
            if profile == "fast":
                tier = ModelTier.DEFAULT if role in ("verifier", "coder") else ModelTier.FAST
            elif profile == "strong":
                tier = ModelTier.DEFAULT if role == "summarizer" else ModelTier.STRONG
            else:
                if role in ("verifier", "critic", "coder"):
                    tier = ModelTier.STRONG
                elif role == "summarizer":
                    tier = ModelTier.FAST
                else:
                    tier = ModelTier.DEFAULT
            alloc.assign(role, tier)
        return alloc

    def _select_agents(
        self,
        features: TaskFeatures,
        experiences: list[Any],
    ) -> AgentComposition:
        complexity = features.complexity_estimate
        roles: list[str] = ["planner"]

        if self.config.max_agents == 1:
            return AgentComposition(roles=["planner"], agent_ids=["agent_planner"])

        if complexity < 0.45:
            if features.task_type == "code":
                roles.append("coder")
            elif features.task_type == "math":
                roles.append("verifier")
            else:
                roles.append("researcher")
        elif complexity <= 0.70:
            if features.task_type == "math":
                roles += ["researcher", "verifier"]
            elif features.task_type == "code":
                roles += ["coder", "verifier"]
            else:
                roles += ["researcher", "summarizer"]
        else:
            if features.task_type == "math":
                roles += ["researcher", "verifier", "critic"]
            elif features.task_type == "code":
                roles += ["coder", "verifier", "critic"]
            elif features.task_type == "research":
                roles += ["researcher", "summarizer", "critic"]
            elif features.task_type == "web":
                roles += ["researcher", "summarizer", "verifier"]
            else:
                roles += ["researcher", "summarizer", "critic"]

        if experiences and complexity > 0.5:
            best = experiences[0]
            if hasattr(best, "action") and hasattr(best.action, "agent_composition"):
                past_roles = best.action.agent_composition.roles
                for r in past_roles:
                    if r not in roles and len(roles) < self.config.max_agents:
                        roles.append(r)

        roles = list(dict.fromkeys(roles))[: self.config.max_agents]
        return AgentComposition(roles=roles, agent_ids=[f"agent_{r}" for r in roles])

    def _select_topology(
        self,
        features: TaskFeatures,
        composition: AgentComposition,
        experiences: list[Any],
    ) -> TopologyConfig:
        n = composition.count
        if n <= 2:
            ttype = TopologyType.STAR
            hub = composition.roles[0] if composition.roles else None
        elif features.complexity_estimate > 0.8:
            ttype = TopologyType.HIERARCHICAL
            hub = "planner"
        else:
            ttype = TopologyType.STAR
            hub = "planner"
        edges = self._build_edges(ttype, composition.roles, hub)
        return TopologyConfig(topology_type=ttype, edges=edges, hub_agent=hub)

    def _build_edges(
        self,
        ttype: TopologyType,
        roles: list[str],
        hub: str | None,
    ) -> list[tuple[str, str]]:
        if ttype == TopologyType.STAR and hub:
            return [(hub, r) for r in roles if r != hub]
        elif ttype == TopologyType.CHAIN:
            return [(roles[i], roles[i + 1]) for i in range(len(roles) - 1)]
        elif ttype == TopologyType.MESH:
            return [
                (roles[i], roles[j])
                for i in range(len(roles))
                for j in range(i + 1, len(roles))
            ]
        elif ttype == TopologyType.HIERARCHICAL and hub:
            rest = [r for r in roles if r != hub]
            mid = len(rest) // 2
            edges: list[tuple[str, str]] = [(hub, r) for r in rest[:mid]]
            if rest[mid:]:
                sub_hub = rest[mid]
                edges.append((hub, sub_hub))
                edges += [(sub_hub, r) for r in rest[mid + 1 :]]
            return edges
        return []

    def _allocate_models(
        self,
        features: TaskFeatures,
        composition: AgentComposition,
        experiences: list[Any],
    ) -> ModelAllocation:
        alloc = ModelAllocation()
        for role in composition.roles:
            if role in ("verifier", "critic", "coder"):
                alloc.assign(role, ModelTier.STRONG)
            elif role == "planner":
                tier = ModelTier.STRONG if features.complexity_estimate > 0.6 else ModelTier.DEFAULT
                alloc.assign(role, tier)
            elif role == "summarizer":
                alloc.assign(role, ModelTier.FAST)
            else:
                alloc.assign(role, ModelTier.DEFAULT)
        return alloc

    def _select_communication(
        self,
        features: TaskFeatures,
        topology: TopologyConfig,
        composition: AgentComposition,
    ) -> CommunicationPolicy:
        allowed_pairs = list(topology.edges) + [(b, a) for a, b in topology.edges]
        max_msgs = max(10, composition.count * 4)
        relevance = 0.5 if features.complexity_estimate < 0.4 else 0.65
        return CommunicationPolicy(
            mode=CommunicationMode.IRIS,
            allowed_pairs=allowed_pairs,
            max_messages_per_round=max_msgs,
            relevance_threshold=relevance,
            prune_redundant=True,
        )

    def _allocate_tools(
        self,
        features: TaskFeatures,
        composition: AgentComposition,
    ) -> ToolAllocation:
        alloc = ToolAllocation()
        role_tools = {
            "planner": ["task_decomposer", "context_store"],
            "researcher": ["web_search", "document_reader", "context_store"],
            "coder": ["code_executor", "linter", "context_store"],
            "verifier": ["answer_checker", "llm_judge", "context_store"],
            "summarizer": ["context_store"],
            "critic": ["llm_judge", "context_store"],
        }
        for role in composition.roles:
            alloc.assign(role, role_tools.get(role, ["context_store"]))
        return alloc

    def _allocate_resources(
        self,
        features: TaskFeatures,
        composition: AgentComposition,
        model_alloc: ModelAllocation,
        constraints: dict[str, Any],
    ) -> ResourceAllocation:
        token_budget = int(constraints.get("token_budget", 50_000))
        cost_limit = float(constraints.get("cost_budget_usd", 1.0))
        latency_limit = float(constraints.get("latency_budget_s", 120.0))

        per_agent: dict[str, int] = {}
        tier_weights = {ModelTier.STRONG: 3, ModelTier.DEFAULT: 2, ModelTier.FAST: 1}
        total_weight = sum(tier_weights[model_alloc.get(r)] for r in composition.roles)
        for role in composition.roles:
            weight = tier_weights[model_alloc.get(role)]
            per_agent[role] = int(token_budget * weight / max(total_weight, 1))

        return ResourceAllocation(
            total_token_budget=token_budget,
            per_agent_budgets=per_agent,
            max_latency_seconds=latency_limit,
            cost_limit_usd=cost_limit,
        )

    def _select_verification(
        self,
        features: TaskFeatures,
        resources: ResourceAllocation,
        experiences: list[Any],
    ) -> VerificationPolicy:
        if resources.cost_limit_usd < 0.1 or resources.total_token_budget < 5_000:
            return VerificationPolicy(enabled=False)

        strategies: list[VerificationStrategy] = [VerificationStrategy.SELF_CONSISTENCY]
        if features.complexity_estimate > 0.6:
            strategies.append(VerificationStrategy.CROSS_AGENT)
        if features.task_type in ("math", "code") or features.complexity_estimate > 0.8:
            strategies.append(VerificationStrategy.LLM_JUDGE)

        confidence = 0.75 + 0.1 * features.complexity_estimate
        return VerificationPolicy(
            strategies=strategies,
            confidence_threshold=min(confidence, 0.95),
            max_recovery_attempts=2,
            enabled=True,
        )

    def _select_stopping(
        self,
        features: TaskFeatures,
        state: TaskState,
        resources: ResourceAllocation,
    ) -> StoppingPolicy:
        budget_remaining = 1.0 - (state.token_usage / max(resources.total_token_budget, 1))
        threshold = 0.10 + 0.15 * (1 - budget_remaining)
        # Sensible bounded round cap (prevents runaway 12-round loops on live APIs)
        max_rounds = 3 if features.complexity_estimate > 0.65 else 2
        return StoppingPolicy(
            mode=self.config.stopping_mode,
            gain_cost_threshold=min(threshold, 0.30),
            confidence_threshold=0.75,
            max_rounds=max_rounds,
        )

    def _build_rationale(
        self,
        features: TaskFeatures,
        action: OrchestrationAction,
        experiences: list[Any],
    ) -> str:
        lines = [
            f"Task type: {features.task_type} | Complexity: {features.complexity_estimate:.2f}",
            f"Agents: {action.agent_composition.roles}",
            f"Topology: {action.topology.topology_type.value}",
            f"Models: { {r: t.value for r, t in action.model_allocation.assignments.items()} }",
            f"Verification: { [s.value for s in action.verification_policy.strategies] }",
            f"Stopping: {action.stopping_policy.mode.value} "
            f"(threshold={action.stopping_policy.gain_cost_threshold:.2f})",
            f"Experiences retrieved: {len(experiences)}",
        ]
        return "\n".join(lines)
