"""
Tests for IRIS Publication-Grade Upgrades:
  - Formal Multi-Objective Optimizer (NSGA-II, HV, IGD)
  - Experience Retrieval (Config A/B/C, leakage prevention, P@K, R@K)
  - Statistical Validation (paired t-test, Wilcoxon, Cohen's d, Holm-Bonferroni)
  - Extended Metrics (QCE, Cost per Successful Task)
  - Extended Benchmark & Deterministic Simulator
"""
from __future__ import annotations

import numpy as np
import pytest

from iris.benchmarks.extended import OrchestrationSimulator, build_extended_benchmark
from iris.core.objectives import TaskMetrics
from iris.core.optimizer import (
    MultiObjectiveOptimizer,
    compute_hypervolume,
    compute_igd,
    dominates,
    fast_non_dominated_sort,
)
from iris.core.orchestration import TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.evaluation.metrics import AggregateMetrics
from iris.evaluation.statistics import compare_paired, compute_summary, holm_bonferroni_correct
from iris.memory.retriever import ExperienceRetriever, precision_at_k, recall_at_k
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace


def test_pareto_dominance_and_sorting():
    a = np.array([0.2, 0.2])
    b = np.array([0.5, 0.5])
    c = np.array([0.1, 0.6])
    assert dominates(a, b)
    assert not dominates(b, a)
    assert not dominates(a, c)
    fronts = fast_non_dominated_sort(np.vstack([a, b, c]))
    assert set(fronts[0]) == {0, 2}
    assert fronts[1] == [1]


def test_hypervolume_and_igd():
    front = np.array([[0.2, 0.8], [0.5, 0.4], [0.8, 0.2]])
    hv = compute_hypervolume(front, ref_point=np.array([1.0, 1.0]))
    assert hv > 0.0
    assert compute_igd(front, front) == pytest.approx(0.0)


def test_optimizer_generates_pareto_front():
    enc = TaskEncoder()
    feats = enc.encode("t1", "Write a comprehensive Python algorithm with unit tests.")
    opt = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=6, seed=7)
    res = opt.optimize(feats, experiences=[], mode="pareto_nsga2")
    assert res.n_evaluated > 10
    assert len(res.pareto_front) >= 1
    assert res.hypervolume > 0.0
    assert len(res.convergence_history) == 6


@pytest.mark.asyncio
async def test_policy_nsga2_and_auditable_trace():
    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    retriever = ExperienceRetriever(store)
    policy = IRISPolicy(
        config=PolicyConfig(
            max_agents=6,
            joint_optimization=True,
            optimization_mode="pareto_nsga2",
            retrieval_mode="outcome_aware",
        ),
        experience_retriever=retriever,
    )
    state = TaskState(task_id="opt1", task_description="Solve compound interest step-by-step.", task_type="math")
    action = await policy.decide(state)
    assert action.agent_composition.count >= 1
    assert policy.last_optimization is not None
    assert "NSGA" in action.rationale or "pareto_nsga2" in action.rationale


@pytest.mark.asyncio
async def test_experience_retrieval_leakage_prevention_and_modes():
    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    enc = TaskEncoder()
    f1 = enc.encode("tr1", "Calculate compound interest on $1000")
    f2 = enc.encode("te1", "Calculate compound interest on $2000")

    # Add a failing high-sim trace and a succeeding trace
    await store.add(OrchestrationTrace(
        task_id="tr1", task_description="Calculate compound interest on $1000",
        task_type="math", split="train", task_features_vector=f1.to_vector().tolist(),
        success=False, composite_score=0.25, verification_passed=False,
    ))
    await store.add(OrchestrationTrace(
        task_id="tr2", task_description="Calculate compound interest on $1500",
        task_type="math", split="train", task_features_vector=f1.to_vector().tolist(),
        success=True, composite_score=0.88, verification_passed=True,
    ))
    await store.add(OrchestrationTrace(
        task_id="te1", task_description="Calculate compound interest on $2000",
        task_type="math", split="test", task_features_vector=f2.to_vector().tolist(),
        success=True, composite_score=0.95, verification_passed=True,
    ))

    retr = ExperienceRetriever(store)
    # Leakage prevention: te1 must not retrieve itself or test split
    res_outcome = await retr.retrieve(
        f2, top_k=2, threshold=0.5, mode="outcome_aware",
        exclude_task_ids={"te1"}, allowed_splits={"train"},
    )
    assert all(t.task_id != "te1" for t in res_outcome)
    assert all(t.split == "train" for t in res_outcome)
    # Outcome-aware must rank tr2 (successful) ahead of tr1 (failed)
    assert res_outcome[0].task_id == "tr2"

    # Config A returns empty
    assert await retr.retrieve(f2, mode="none") == []

    # Retrieval metrics
    assert precision_at_k(res_outcome, "math", k=2) == pytest.approx(0.5)
    assert recall_at_k(res_outcome, await store.get_all(), "math", exclude_task_ids={"te1"}, k=2) == pytest.approx(1.0)


def test_statistics_module():
    rng = np.random.default_rng(0)
    a = rng.normal(0.78, 0.04, size=30)
    b = rng.normal(0.65, 0.04, size=30)
    s = compute_summary(a)
    assert s.ci95_low < s.mean < s.ci95_high
    comp = compare_paired(a, b, "IRIS", "Base")
    assert comp["cohens_d"] > 0.8
    corrected = holm_bonferroni_correct([comp], p_key="wilcoxon_pval")
    assert corrected[0]["significant_005"] is True


def test_qce_and_extended_metrics():
    ms = [
        TaskMetrics(task_id="1", success=True, quality_score=0.9, cost_usd=0.01, latency_seconds=5.0, recovery_attempts=1, recovered=True),
        TaskMetrics(task_id="2", success=False, quality_score=0.3, cost_usd=0.01, latency_seconds=5.0, recovery_attempts=1, recovered=False),
    ]
    agg = AggregateMetrics.from_metrics_list(ms, "B8-Full-IRIS", "test")
    assert agg.qce == pytest.approx(50.0)  # 1 success / $0.02
    assert agg.cost_per_successful_task == pytest.approx(0.02)
    assert agg.failure_rate == pytest.approx(0.5)
    assert agg.recovery_rate == pytest.approx(0.5)


def test_extended_benchmark_splits_disjoint():
    tasks = build_extended_benchmark(n_tasks=120, seed=42)
    assert len(tasks) == 120
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids))
    splits = {t.split for t in tasks}
    assert {"train", "val", "test", "ood_test"}.issubset(splits)
