"""
Comprehensive tests for all IRIS publication-readiness corrections.
"""
from __future__ import annotations

import time
import numpy as np
import pytest

from iris.benchmarks.extended import (
    OrchestrationSimulator,
    build_extended_benchmark,
    check_cross_split_near_duplicates,
)
from iris.core.cost_accounting import CostLedger
from iris.core.objectives import TaskMetrics
from iris.core.optimizer import (
    MultiObjectiveOptimizer,
    ObjectiveNormalizer,
    compute_hypervolume,
    compute_hypervolume_detailed,
    compute_igd,
    dominates,
    extract_non_dominated,
    fast_non_dominated_sort,
)
from iris.core.orchestration import ModelTier, TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.evaluation.metrics import AggregateMetrics
from iris.evaluation.statistics import (
    aggregate_by_task,
    cluster_bootstrap_ci,
    compare_paired,
    compute_summary,
    holm_bonferroni_correct,
    mcnemar_test,
)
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


def test_hypervolume_2d_3d_6d_and_indep_igd():
    front2d = np.array([[0.2, 0.8], [0.5, 0.4], [0.8, 0.2]])
    hv2 = compute_hypervolume_detailed(front2d, ref_point=np.array([1.0, 1.0]))
    assert hv2.method == "exact_2d"
    assert hv2.value > 0.0
    assert hv2.std_error == 0.0

    front3d = np.array([[0.2, 0.3, 0.4], [0.4, 0.2, 0.3]])
    hv3 = compute_hypervolume_detailed(front3d, ref_point=np.array([1.05, 1.05, 1.05]), n_samples=1500)
    assert hv3.dimension == 3
    assert hv3.value > 0.0
    assert hv3.std_error >= 0.0

    ref_union = extract_non_dominated(np.vstack([front3d, np.array([[0.15, 0.25, 0.25]])]))
    igd_val = compute_igd(front3d, ref_union)
    assert igd_val > 0.0  # independent reference front produces non-zero IGD


def test_discrete_nsga2_budget_crossover_mutation_monotonic():
    enc = TaskEncoder()
    feats = enc.encode("t1", "Write a comprehensive Python algorithm with unit tests.")
    norm = ObjectiveNormalizer(cost_max_usd=0.10, latency_max_s=30.0, messages_max=30.0, fitted_on_split="train", n_train_samples=56)
    opt = MultiObjectiveOptimizer(max_agents=6, population_size=12, n_generations=6, seed=7, normalizer=norm)
    res = opt.optimize(feats, experiences=[], mode="pareto_nsga2", eval_budget=40, track_convergence=True)
    assert res.n_evaluated <= 40
    assert len(res.pareto_front) >= 1
    assert res.hypervolume_3d > 0.0
    assert res.hypervolume_6d > 0.0
    # Verify monotonic external archive HV trajectory
    for i in range(1, len(res.convergence_history)):
        assert res.convergence_history[i] >= res.convergence_history[i - 1]
    # All 8 dimensions encoded
    sel = res.selected
    assert sel.tool_profile in ("minimal", "standard", "extended")
    assert sel.budget_fraction in (0.5, 0.75, 1.0)
    # Reproducibility with same seed
    res2 = opt.optimize(feats, experiences=[], mode="pareto_nsga2", eval_budget=40, track_convergence=False)
    assert res.selected.signature == res2.selected.signature


def test_cost_ledger_accounting():
    ledger = CostLedger()
    ledger.record("agent", "planner", ModelTier.DEFAULT, 500, 200)
    ledger.record("verification", "verifier", ModelTier.STRONG, 300, 100)
    ledger.record("recovery", "coder", ModelTier.STRONG, 400, 150)
    assert ledger.total_tokens == 1650
    assert ledger.recovery_tokens == 550
    assert ledger.total_cost_usd > ledger.recovery_cost_usd > 0.0
    assert ledger.to_summary()["cost_basis"] == "estimated"


@pytest.mark.asyncio
async def test_strict_split_and_temporal_leakage_prevention():
    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    enc = TaskEncoder()
    f_q = enc.encode("te1", "Calculate compound interest on $2000")
    vec = f_q.to_vector().tolist()
    now = time.time()

    await store.add(OrchestrationTrace(
        task_id="tr_old", task_description="Calculate compound interest on $1000",
        task_type="math", split="train", task_features_vector=vec,
        success=True, composite_score=0.90, verification_passed=True, created_at=now - 100,
    ))
    await store.add(OrchestrationTrace(
        task_id="tr_future", task_description="Calculate compound interest on $1100",
        task_type="math", split="train", task_features_vector=vec,
        success=True, composite_score=0.99, verification_passed=True, created_at=now + 100,
    ))
    await store.add(OrchestrationTrace(
        task_id="test_leak", task_description="Calculate compound interest on $2000",
        task_type="math", split="test", task_features_vector=vec,
        success=True, composite_score=0.99, verification_passed=True, created_at=now - 100,
    ))
    await store.add(OrchestrationTrace(
        task_id="ood_leak", task_description="Calculate compound interest on $2000",
        task_type="math", split="ood_test", task_features_vector=vec,
        success=True, composite_score=0.99, verification_passed=True, created_at=now - 100,
    ))

    retr = ExperienceRetriever(store)
    res = await retr.retrieve(
        f_q, top_k=5, threshold=0.5, mode="outcome_aware",
        exclude_task_ids={"te1"}, allowed_splits={"train"}, before_timestamp=now,
    )
    assert [t.task_id for t in res] == ["tr_old"]

    # Config A returns None (N/A) for P@K and R@K
    assert precision_at_k([], "math", retrieval_mode="none") is None
    assert recall_at_k([], await store.get_all(), "math", retrieval_mode="none") is None


def test_statistics_task_aggregation_mcnemar_and_holm():
    rng = np.random.default_rng(0)
    a_map = {f"t{i}": rng.normal(0.80, 0.03, 5).tolist() for i in range(25)}
    b_map = {f"t{i}": rng.normal(0.68, 0.03, 5).tolist() for i in range(25)}
    a = aggregate_by_task(a_map)
    b = aggregate_by_task(b_map)
    assert len(a) == 25  # independent tasks, NOT 125
    lo, hi = cluster_bootstrap_ci(a - b)
    assert lo < float(np.mean(a - b)) < hi
    comp = compare_paired(a, b, "IRIS", "Base", n_seeds=5)
    assert comp["n_independent_tasks"] == 25
    assert comp["cohens_d"] > 0.8
    corr = holm_bonferroni_correct([comp], p_key="wilcoxon_pval")
    assert corr[0]["significant_005"] is True
    assert corr[0]["practical_sig"] is True
    mc = mcnemar_test([1] * 20 + [0] * 5, [1] * 10 + [0] * 15)
    assert mc["n_discordant"] == 10


def test_benchmark_160_disjoint_ood_and_no_cross_split_dups():
    tasks = build_extended_benchmark(n_tasks=160, seed=42)
    assert len(tasks) == 160
    train_fams = {t.task_family for t in tasks if t.split == "train"}
    ood_fams = {t.task_family for t in tasks if t.split == "ood_test"}
    assert train_fams.isdisjoint(ood_fams)
    assert len(check_cross_split_near_duplicates(tasks, jaccard_threshold=0.85)) == 0
    assert len([t for t in tasks if t.split == "ood_test"]) == 32


def test_e4_distinct_optimizer_strategies():
    enc = TaskEncoder()
    feats = enc.encode("opt_chk", "Detailed code implementation and verification task.")
    opt = MultiObjectiveOptimizer(max_agents=6, population_size=12, n_generations=6, seed=1)
    r_nsga = opt.optimize(feats, [], mode="pareto_nsga2", eval_budget=48, seed=1, track_convergence=False)
    r_ws = opt.optimize(feats, [], mode="weighted_scalarization", eval_budget=48, seed=1, track_convergence=False)
    r_rs = opt.optimize(feats, [], mode="random_search", eval_budget=48, seed=1, track_convergence=False)
    sigs_nsga = {c.signature for c in r_nsga.all_candidates}
    sigs_ws = {c.signature for c in r_ws.all_candidates}
    sigs_rs = {c.signature for c in r_rs.all_candidates}
    assert sigs_ws != sigs_rs
    assert sigs_nsga != sigs_rs


def test_deterministic_code_and_math_verification():
    from iris.verification.engine import deterministic_code_check, deterministic_math_check

    code_ok = "```python\ndef add(a, b):\n    return a + b\n```"
    r1 = deterministic_code_check(code_ok, unit_tests="assert add(2, 3) == 5\nassert add(-1, 1) == 0")
    assert r1.passed is True
    assert r1.strategy_used == "deterministic_code_tests"

    code_bad = "```python\ndef add(a, b):\n    return a - b\n```"
    r2 = deterministic_code_check(code_bad, unit_tests="assert add(2, 3) == 5")
    assert r2.passed is False

    m_ok = deterministic_math_check("Therefore the answer is FINAL_ANSWER: 15.30", expected=15.30)
    assert m_ok.passed is True
    m_bad = deterministic_math_check("FINAL_ANSWER: 19.0", expected=15.30)
    assert m_bad.passed is False


@pytest.mark.asyncio
async def test_orchestrator_runtime_uses_deterministic_verification():
    from iris.models.base import AbstractLLMProvider, LLMResponse
    from iris.orchestrator import IRISOrchestrator

    class _DummyLLM(AbstractLLMProvider):
        provider_name = "dummy"
        def model_name(self) -> str: return "dummy-math"
        def estimate_cost(self, pt: int, ct: int) -> float: return 0.0
        async def complete(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0, stop=None) -> LLMResponse:
            return LLMResponse(content="Result FINAL_ANSWER: 42", tokens_used=20, prompt_tokens=15, completion_tokens=5, model="dummy-math", provider="dummy", latency_seconds=0.01)

    class _DummyRouter:
        def __init__(self): self.llm = _DummyLLM()
        def get_provider(self, tier): return self.llm

    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    orch = IRISOrchestrator(
        model_router=_DummyRouter(),
        experience_store=store,
        policy_config=PolicyConfig(max_agents=1, min_agents=1, joint_optimization=False, optimization_mode="heuristic", use_experience=False),
        await_persistence=True,
    )
    res_ok = await orch.run(
        task="Compute 6 * 7",
        task_type="math",
        expected_math=42.0,
        split="test",
        persist_to_memory=False,
    )
    assert res_ok["verification"]["strategy"] == "deterministic_math_numeric"
    assert res_ok["verification"]["passed"] is True

    res_fail = await orch.run(
        task="Compute 6 * 8",
        task_type="math",
        expected_math=48.0,
        split="test",
        persist_to_memory=False,
    )
    assert res_fail["verification"]["strategy"] == "deterministic_math_numeric"
    assert res_fail["verification"]["passed"] is False
