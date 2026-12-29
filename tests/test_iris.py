"""
IRIS — Basic Tests
"""
from __future__ import annotations
import asyncio
import pytest
from iris.core.orchestration import (
    AgentComposition, OrchestrationAction, TaskState,
    TopologyType, ModelTier, CommunicationMode, StoppingMode,
)
from iris.core.task_encoder import TaskEncoder
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics


# ─── Task Encoder Tests ───────────────────────────────────────────────────────

class TestTaskEncoder:
    def setup_method(self):
        self.encoder = TaskEncoder()

    def test_math_detection(self):
        f = self.encoder.encode("t1", "Calculate the compound interest on $5000 at 6% for 3 years.")
        assert f.task_type == "math"
        assert f.requires_math

    def test_code_detection(self):
        f = self.encoder.encode("t2", "Write a Python function to implement quicksort.")
        assert f.task_type == "code"
        assert f.requires_code

    def test_research_detection(self):
        f = self.encoder.encode("t3", "Explain the differences between BERT and GPT architectures.")
        assert f.task_type == "research"

    def test_complexity_low(self):
        f = self.encoder.encode("t4", "What is 2+2?")
        assert f.complexity_estimate < 0.3

    def test_complexity_high(self):
        f = self.encoder.encode(
            "t5",
            "Provide a comprehensive, step-by-step analysis comparing multiple "
            "machine learning frameworks including their performance, scalability, "
            "and production readiness across several complex use cases."
        )
        assert f.complexity_estimate > 0.35

    def test_vector_shape(self):
        f = self.encoder.encode("t6", "Test task")
        vec = f.to_vector()
        assert vec.shape == (15,)


# ─── Multi-Objective Scorer Tests ────────────────────────────────────────────

class TestMultiObjectiveScorer:
    def setup_method(self):
        self.scorer = MultiObjectiveScorer()

    def test_perfect_success(self):
        m = TaskMetrics(task_id="t1", success=True, quality_score=1.0,
                        accuracy=1.0, total_tokens=1000, cost_usd=0.01,
                        latency_seconds=5.0, total_messages=5, verification_passed=True)
        self.scorer.score(m)
        assert m.performance_score > 0.8
        assert m.composite_score > 0.5

    def test_failed_task(self):
        m = TaskMetrics(task_id="t2", success=False, quality_score=0.0)
        self.scorer.score(m)
        assert m.performance_score < 0.5

    def test_efficiency_high_tokens(self):
        m = TaskMetrics(task_id="t3", success=True, total_tokens=100_000)
        self.scorer.score(m, token_baseline=50_000)
        assert pytest.approx(m.efficiency_score, 0.01) == 0.666


# ─── Policy Tests ─────────────────────────────────────────────────────────────

class TestIRISPolicy:
    def setup_method(self):
        self.policy = IRISPolicy(config=PolicyConfig(max_agents=6))

    @pytest.mark.asyncio
    async def test_math_task_includes_verifier(self):
        state = TaskState(
            task_id="p1",
            task_description="Solve: x^2 + 5x + 6 = 0",
            task_type="math",
        )
        action = await self.policy.decide(state)
        assert "planner" in action.agent_composition.roles
        assert "verifier" in action.agent_composition.roles

    @pytest.mark.asyncio
    async def test_code_task_includes_coder(self):
        state = TaskState(
            task_id="p2",
            task_description="Write a Python function to sort a list.",
            task_type="code",
        )
        action = await self.policy.decide(state)
        assert "coder" in action.agent_composition.roles

    @pytest.mark.asyncio
    async def test_action_has_all_components(self):
        state = TaskState(task_id="p3", task_description="General task")
        action = await self.policy.decide(state)
        assert action.agent_composition is not None
        assert action.topology is not None
        assert action.model_allocation is not None
        assert action.communication_policy is not None
        assert action.tool_allocation is not None
        assert action.resource_allocation is not None
        assert action.verification_policy is not None
        assert action.stopping_policy is not None

    @pytest.mark.asyncio
    async def test_joint_vs_independent(self):
        state = TaskState(task_id="p4", task_description="Research task on AI safety.")
        joint_policy = IRISPolicy(config=PolicyConfig(joint_optimization=True))
        indep_policy = IRISPolicy(config=PolicyConfig(joint_optimization=False))
        action_joint = await joint_policy.decide(state)
        action_indep = await indep_policy.decide(state)
        # Both should produce valid actions
        assert action_joint.agent_composition.count > 0
        assert action_indep.agent_composition.count > 0
        # Joint should have richer rationale
        assert "joint" not in action_joint.rationale.lower()  # no [Independent] prefix


# ─── Topology Tests ───────────────────────────────────────────────────────────

class TestTopologyGraph:
    def test_star_graph(self):
        from iris.topology.graph import AgentGraph
        from iris.core.orchestration import TopologyConfig, TopologyType
        cfg = TopologyConfig(
            topology_type=TopologyType.STAR,
            edges=[("planner", "researcher"), ("planner", "coder")],
            hub_agent="planner",
        )
        g = AgentGraph.from_config(cfg, ["planner", "researcher", "coder"])
        assert g.can_communicate("planner", "researcher")
        assert g.can_communicate("researcher", "planner")  # undirected
        assert g.density < 1.0

    def test_mesh_density(self):
        from iris.topology.graph import AgentGraph
        from iris.core.orchestration import TopologyConfig, TopologyType
        roles = ["a", "b", "c", "d"]
        edges = [(roles[i], roles[j]) for i in range(4) for j in range(i+1, 4)]
        cfg = TopologyConfig(topology_type=TopologyType.MESH, edges=edges)
        g = AgentGraph.from_config(cfg, roles)
        assert g.density == pytest.approx(1.0)


# ─── Memory Tests ─────────────────────────────────────────────────────────────

class TestExperienceStore:
    @pytest.mark.asyncio
    async def test_add_and_retrieve(self, tmp_path):
        from iris.memory.store import ExperienceStore
        from iris.memory.trace import OrchestrationTrace
        store = ExperienceStore(store_path=str(tmp_path))
        trace = OrchestrationTrace(
            task_id="mem1",
            task_description="Calculate compound interest",
            task_type="math",
            success=True,
            composite_score=0.85,
        )
        await store.add(trace)
        retrieved = await store.get(trace.trace_id)
        assert retrieved is not None
        assert retrieved.task_id == "mem1"

    @pytest.mark.asyncio
    async def test_stats(self, tmp_path):
        from iris.memory.store import ExperienceStore
        from iris.memory.trace import OrchestrationTrace
        store = ExperienceStore(store_path=str(tmp_path))
        for i in range(3):
            t = OrchestrationTrace(task_id=f"s{i}", task_description=f"task {i}",
                                   success=True, composite_score=0.8)
            await store.add(t)
        stats = store.stats()
        assert stats["total_traces"] == 3
        assert stats["success_rate"] == 1.0
