"""
IRIS — Targeted Research Fixes Runner (E9/E10B separation, E3/E4/E12 paired stats, E2b clarity)
Produces strictly separated provider CSVs and task-level paired statistical tables.
Zero artificial bonuses. Zero fabricated live measurements.
"""
from __future__ import annotations

import asyncio
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iris.benchmarks.extended import OrchestrationSimulator, build_extended_benchmark
from iris.core.optimizer import MultiObjectiveOptimizer, ObjectiveNormalizer, compute_igd, extract_non_dominated
from iris.core.orchestration import TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.evaluation.statistics import (
    aggregate_by_task,
    cluster_bootstrap_ci,
    compare_paired,
    holm_bonferroni_correct,
    mcnemar_test,
)
from iris.memory.retriever import ExperienceRetriever
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace

DATA_DIR = ROOT / "RESULT" / "data"


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def separate_e9_and_e10b() -> None:
    print("[E9/E10B] Separating simulator-vs-live and ground-truth CSVs by provider...")
    # 1. Gemini sim-vs-live (run1 + run2 kept distinct, plus task-aggregated E10B)
    gem_sim_rows: list[dict[str, Any]] = []
    for run_id, p in [
        ("gemini_sim_val_run1", ROOT / "RESULT/live/e9_live_validation.json"),
        ("gemini_sim_val_run2", ROOT / "RESULT/live/run2/e9_live_validation.json"),
    ]:
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d.get("rows", []):
            gem_sim_rows.append({
                "run_id": run_id, "provider": "google", "model": "gemini-3.5-flash-lite",
                "task_id": r["task_id"], "sim_quality": r["sim_quality"], "live_quality": r["live_quality"],
                "quality_err": round(float(r["live_quality"]) - float(r["sim_quality"]), 4),
                "sim_cost_usd": r["sim_cost_usd"], "live_cost_usd": r["live_cost_usd"],
                "sim_latency_s": r["sim_latency_s"], "live_latency_s": r["live_latency_s"],
                "timestamp": d.get("timestamp", ""),
            })
    save_csv(DATA_DIR / "e9_sim_vs_live_gemini.csv", gem_sim_rows)

    # Task-level aggregated E10B (accounts for repeated run1/run2 on overlapping tasks!)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in gem_sim_rows:
        by_task[r["task_id"]].append(r)
    e10b_gem = []
    for tid, items in sorted(by_task.items()):
        e10b_gem.append({
            "provider": "google", "model": "gemini-3.5-flash-lite", "task_id": tid,
            "n_runs": len(items),
            "sim_quality": round(float(np.mean([float(x["sim_quality"]) for x in items])), 4),
            "live_quality_mean": round(float(np.mean([float(x["live_quality"]) for x in items])), 4),
            "live_quality_err": round(float(np.mean([float(x["quality_err"]) for x in items])), 4),
            "live_cost_usd_mean": round(float(np.mean([float(x["live_cost_usd"]) for x in items])), 6),
            "live_latency_s_mean": round(float(np.mean([float(x["live_latency_s"]) for x in items])), 2),
        })
    save_csv(DATA_DIR / "e10b_live_optimizer_gemini.csv", e10b_gem)

    # 2. Separate ground-truth live CSVs for Gemini & NVIDIA (v1, v2)
    for out_name, path, provider, run_id in [
        ("e9_ground_truth_gemini.csv", ROOT / "RESULT/live/e9_ground_truth_oracle.json", "google", "gemini_oracle_v1"),
        ("e9_ground_truth_nvidia_v1.csv", ROOT / "RESULT/live_nvidia/e9_ground_truth_oracle.json", "nvidia", "nvidia_oracle_v1"),
        ("e9_ground_truth_nvidia_v2.csv", ROOT / "RESULT/live_nvidia_v2/e9_ground_truth_oracle.json", "nvidia", "nvidia_oracle_v2"),
    ]:
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        gt_rows = [{
            "run_id": run_id, "provider": provider, "model": d.get("model", ""),
            **r,
        } for r in d.get("rows", [])]
        save_csv(DATA_DIR / out_name, gt_rows)

    # NVIDIA E10B (strictly real live ground-truth measurements; no sim estimates mixed in)
    nv_v2 = ROOT / "RESULT/live_nvidia_v2/e9_ground_truth_oracle.json"
    if nv_v2.exists():
        d = json.loads(nv_v2.read_text(encoding="utf-8"))
        save_csv(DATA_DIR / "e10b_live_optimizer_nvidia.csv", [{
            "run_id": "nvidia_oracle_v2", "provider": "nvidia", "model": d.get("model", ""),
            "task_id": r["task_id"], "task_type": r["task_type"],
            "gt_correct": r["gt_correct"], "verif_passed": r["verif_passed"],
            "total_tokens": r["total_tokens"], "cost_usd_est": r["cost_usd"],
            "latency_s": r["latency_s"], "agents": r["agents"], "topology": r["topology"],
            "rounds": r["rounds"], "recovery_attempts": r["recovery_attempts"],
        } for r in d.get("rows", [])])


async def run_e3_e4_e12_stats() -> None:
    all_tasks = build_extended_benchmark(n_tasks=160, seed=42)
    train_tasks = [t for t in all_tasks if t.split == "train"]
    val_tasks = [t for t in all_tasks if t.split == "val"]
    test_tasks = [t for t in all_tasks if t.split == "test"]
    ood_tasks = [t for t in all_tasks if t.split == "ood_test"]
    seeds = [11, 22, 33, 44, 55]
    enc = TaskEncoder()

    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    seed_pol = IRISPolicy(config=PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="none", use_experience=False, seed=100))
    seed_sim = OrchestrationSimulator(seed=100)
    train_traces = []
    for t in train_tasks:
        act = await seed_pol.decide(TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type), exclude_task_ids={t.task_id}, allowed_splits={"train"})
        m, ex = seed_sim.execute(t, act, variant="seed_train", experience_quality_bonus=0.0)
        tr = OrchestrationTrace(
            task_id=t.task_id, task_description=t.task, task_type=t.task_type,
            task_features_vector=enc.encode(t.task_id, t.task).to_vector().tolist(),
            split="train", action=act, success=m.success, quality_score=m.quality_score,
            total_tokens=m.total_tokens, cost_usd=m.cost_usd, latency_seconds=m.latency_seconds,
            total_messages=m.total_messages, agents_used=act.agent_composition.roles,
            rounds=m.rounds, verification_passed=m.verification_passed, error_count=m.error_count,
            composite_score=m.composite_score, ground_truth_correct=ex["ground_truth_correct"],
            variant="seed_train",
        )
        await store.add(tr)
        train_traces.append(tr)
    norm = ObjectiveNormalizer.fit_from_traces(train_traces, split_label="train")
    tids = [t.task_id for t in test_tasks]

    # ── E3 Paired Statistical Tests (Zero Artificial Bonus, 5 seeds) ──────────
    print("[E3] Running paired statistical tests (Config A / B / C, N=48 tasks, 5 seeds)...")
    e3_comp: dict[str, dict[str, list[float]]] = {}
    e3_succ: dict[str, dict[str, list[float]]] = {}
    for cname, rmode in [("A_no_memory", "none"), ("B_semantic", "semantic"), ("C_outcome_aware", "outcome_aware")]:
        pc = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode=rmode, use_experience=(rmode != "none"))
        retr = ExperienceRetriever(store) if rmode != "none" else None
        pol = IRISPolicy(config=pc, experience_retriever=retr)
        pol.optimizer.normalizer = norm
        dec = {t.task_id: await pol.decide(TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type), exclude_task_ids={t.task_id}, allowed_splits={"train"}) for t in test_tasks}
        tc, ts = defaultdict(list), defaultdict(list)
        for s in seeds:
            sim = OrchestrationSimulator(seed=s)
            for t in test_tasks:
                m, ex = sim.execute(t, dec[t.task_id], variant=cname, experience_quality_bonus=0.0)
                tc[t.task_id].append(m.composite_score)
                ts[t.task_id].append(float(ex["ground_truth_correct"]))
        e3_comp[cname] = tc
        e3_succ[cname] = ts

    e3_stats = []
    for a, b in [("C_outcome_aware", "A_no_memory"), ("C_outcome_aware", "B_semantic"), ("B_semantic", "A_no_memory")]:
        for metric_name, src in [("composite_score", e3_comp), ("correctness", e3_succ)]:
            arr_a = aggregate_by_task(src[a], tids)
            arr_b = aggregate_by_task(src[b], tids)
            c = compare_paired(arr_a, arr_b, a, b, metric_name, n_seeds=len(seeds), family="e3_memory")
            if metric_name == "correctness":
                mc = mcnemar_test([int(v >= 0.5) for v in arr_a], [int(v >= 0.5) for v in arr_b])
                c["mcnemar_pval"] = mc["p_value"]
            else:
                c["mcnemar_pval"] = ""
            e3_stats.append(c)
    e3_stats = holm_bonferroni_correct(e3_stats, p_key="wilcoxon_pval")
    save_csv(DATA_DIR / "e3_statistical_tests.csv", e3_stats)

    # ── E4 Paired Statistical Tests Across 8 Seeds ────────────────────────────
    print("[E4] Running paired statistical tests across 8 seeds (HV-3D, HV-6D, IGD-3D)...")
    sample_feats = enc.encode("pareto_probe", "Detailed multi-step code analysis and verification task.")
    probe_exps = await ExperienceRetriever(store).retrieve(sample_feats, top_k=5, threshold=0.55, allowed_splits={"train"})
    opt_seeds = [1, 2, 3, 4, 5, 6, 7, 8]
    runs: dict[str, list] = {"pareto_nsga2": [], "weighted_scalarization": [], "random_search": []}
    union_3d = []
    for osd in opt_seeds:
        opt = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=8, seed=osd, normalizer=norm)
        for mname in runs:
            res = opt.optimize(sample_feats, probe_exps, mode=mname, eval_budget=64, seed=osd, track_convergence=True)
            runs[mname].append(res)
            union_3d.append(np.vstack([c.objective.as_qcl_min_array() for c in res.pareto_front]))
    ref_front = extract_non_dominated(np.vstack(union_3d))
    m_vals = {
        "HV-3D": {k: [r.hypervolume_3d for r in v] for k, v in runs.items()},
        "HV-6D": {k: [r.hypervolume_6d for r in v] for k, v in runs.items()},
        "IGD-3D": {k: [compute_igd(np.vstack([c.objective.as_qcl_min_array() for c in r.pareto_front]), ref_front) for r in v] for k, v in runs.items()},
    }
    e4_stats = []
    for metric_name, md in m_vals.items():
        for a, b in [("pareto_nsga2", "weighted_scalarization"), ("pareto_nsga2", "random_search"), ("weighted_scalarization", "random_search")]:
            e4_stats.append(compare_paired(md[a], md[b], a, b, metric_name, n_seeds=len(opt_seeds), family="e4_optimizers"))
    e4_stats = holm_bonferroni_correct(e4_stats, p_key="wilcoxon_pval")
    save_csv(DATA_DIR / "e4_statistical_tests.csv", e4_stats)

    # ── E12 Val-Tuned Task-Family-Aware Retrieval (Frozen Before Test/OOD) ────
    print("[E12] Tuning family/confidence gating on VAL only, then evaluating on TEST+OOD...")
    retr_std = ExperienceRetriever(store)
    best_cfg = {"require_same": False, "min_comp": 0.0, "val_q": -1.0}
    for req_same in [False, True]:
        for min_c in [0.0, 0.72]:
            qs = []
            sim_v = OrchestrationSimulator(seed=202)
            pol_v = IRISPolicy(config=PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware", use_experience=True))
            pol_v.optimizer.normalizer = norm
            for t in val_tasks:
                feats = enc.encode(t.task_id, t.task)
                exps = await retr_std.retrieve_scored(feats, top_k=5, threshold=0.60, mode="outcome_aware", exclude_task_ids={t.task_id}, allowed_splits={"train"}, require_same_task_type=req_same, min_composite_score=min_c)
                act = await pol_v._joint_optimize(TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type), feats, [x[0] for x in exps])
                m, _ = sim_v.execute(t, act, variant="val_tune", experience_quality_bonus=0.0)
                qs.append(m.quality_score)
            mq = float(np.mean(qs))
            if mq > best_cfg["val_q"]:
                best_cfg = {"require_same": req_same, "min_comp": min_c, "val_q": round(mq, 4)}

    eval_tasks = test_tasks + ood_tasks
    pol_base = IRISPolicy(config=PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="none", use_experience=False))
    pol_base.optimizer.normalizer = norm
    q_none, q_gated = defaultdict(list), defaultdict(list)
    for t in eval_tasks:
        feats = enc.encode(t.task_id, t.task)
        st = TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type)
        a_none = await pol_base.decide(st, exclude_task_ids={t.task_id}, allowed_splits={"train"})
        exps = await retr_std.retrieve_scored(feats, top_k=5, threshold=0.60, mode="outcome_aware", exclude_task_ids={t.task_id}, allowed_splits={"train"}, require_same_task_type=best_cfg["require_same"], min_composite_score=best_cfg["min_comp"])
        a_gated = await pol_base._joint_optimize(st, feats, [x[0] for x in exps])
        for s in seeds:
            sim_e = OrchestrationSimulator(seed=s)
            m0, _ = sim_e.execute(t, a_none, variant="none", experience_quality_bonus=0.0)
            m1, _ = sim_e.execute(t, a_gated, variant="gated", experience_quality_bonus=0.0)
            q_none[t.task_id].append(m0.quality_score)
            q_gated[t.task_id].append(m1.quality_score)

    eval_tids = [t.task_id for t in eval_tasks]
    e12_stat = compare_paired(aggregate_by_task(q_gated, eval_tids), aggregate_by_task(q_none, eval_tids), f"Gated_Memory(same={best_cfg['require_same']},minC={best_cfg['min_comp']})", "No_Memory", "quality_score", n_seeds=len(seeds), family="e12_transfer")
    e12_stat["val_tuned_require_same"] = best_cfg["require_same"]
    e12_stat["val_tuned_min_composite"] = best_cfg["min_comp"]
    e12_stat = holm_bonferroni_correct([e12_stat], p_key="wilcoxon_pval")
    save_csv(DATA_DIR / "e12_statistical_tests.csv", e12_stat)

    # ── Clarify E2b task counts vs execution counts ───────────────────────────
    loo_path = DATA_DIR / "e2_leave_one_out.csv"
    if loo_path.exists():
        with open(loo_path, encoding="utf-8") as f:
            loo_rows = list(csv.DictReader(f))
        for r in loo_rows:
            r["n_independent_tasks"] = 48
            r["n_seeds"] = 5
            r["n_executions"] = 240
        save_csv(loo_path, loo_rows)

    print(f"[DONE] Saved E3/E4/E12 stats, separated E9/E10B CSVs, and clarified E2b counts.")
    print(f"  E12 val-tuned config (frozen before test/OOD): {best_cfg}")


if __name__ == "__main__":
    separate_e9_and_e10b()
    asyncio.run(run_e3_e4_e12_stats())
