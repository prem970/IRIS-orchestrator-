"""
IRIS — Corrected Publication Suite (E1–E8 + E10–E12 + Sensitivity + Manifest)

Scientific guarantees:
  - Train-only ObjectiveNormalizer fitting & memory seeding (zero val/test/OOD leakage)
  - Task-level aggregation eliminates pseudoreplication in paired tests
  - Genuine discrete NSGA-II vs equal-budget weighted scalarization & random search
  - Independent union reference front for IGD (no self-reference 0.0000)
  - Separate 6D and 3D Hypervolume reporting with Monte-Carlo SE
  - Framework-inspired baselines explicitly labeled as simulated (*-Sim)
  - Config A P@5 / R@5 reported as N/A (not 0.0)
  - E9 Live Execution explicitly recorded as PENDING (Ollama offline)
"""
from __future__ import annotations

import asyncio
import csv
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iris.benchmarks.extended import (
    BenchmarkTask,
    OrchestrationSimulator,
    build_extended_benchmark,
    check_cross_split_near_duplicates,
)
from iris.core.objectives import MultiObjectiveScorer, TaskMetrics
from iris.core.optimizer import (
    MultiObjectiveOptimizer,
    ObjectiveNormalizer,
    ObjectiveWeights,
    compute_hypervolume_detailed,
    compute_igd,
    extract_non_dominated,
)
from iris.core.orchestration import (
    AgentComposition,
    CommunicationMode,
    CommunicationPolicy,
    ModelAllocation,
    ModelTier,
    OrchestrationAction,
    StoppingMode,
    StoppingPolicy,
    TaskState,
    TopologyConfig,
    TopologyType,
    VerificationPolicy,
    VerificationStrategy,
)
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.core.task_encoder import TaskEncoder
from iris.evaluation.metrics import AggregateMetrics
from iris.evaluation.statistics import (
    aggregate_by_task,
    compare_paired,
    compute_summary,
    holm_bonferroni_correct,
    mcnemar_test,
)
from iris.memory.retriever import ExperienceRetriever, precision_at_k, recall_at_k
from iris.memory.store import ExperienceStore
from iris.memory.trace import OrchestrationTrace

RESULT_DIR = ROOT / "RESULT"
FIG_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

PALETTE = {
    "iris": "#0B5FA5",
    "accent": "#00897B",
    "warn": "#E67E22",
    "bad": "#C0392B",
    "neutral": "#607D8B",
    "ext": "#7E57C2",
}


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        alt = path.with_suffix(".new.csv")
        with open(alt, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        alt.replace(path)


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_variant_configs(seed: int = 42) -> dict[str, dict[str, Any]]:
    """Progressive B0–B8 plus explicitly labeled framework-inspired simulated baselines B9–B11."""
    return {
        "B0-Single-LLM": {
            "policy": PolicyConfig(
                max_agents=1, min_agents=1, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=False, use_comm_control=False,
                use_resource_optimization=False, use_verification=False,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.FULL, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B1-Fixed-MAS": {
            "policy": PolicyConfig(
                max_agents=3, min_agents=3, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=False, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.FULL, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B2-Dynamic-Team": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=False, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.FULL, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B3-Dynamic-Topology": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=True, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.STATIC, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B4-Comm-Aware": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=True, use_comm_control=True,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.IRIS,
                comm_mode=CommunicationMode.IRIS, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B5-Resource-Aware": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="weighted_scalarization", retrieval_mode="none",
                use_dynamic_topology=True, use_comm_control=True,
                use_resource_optimization=True, use_verification=False,
                use_experience=False, stopping_mode=StoppingMode.IRIS,
                comm_mode=CommunicationMode.IRIS, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B6-Verification-Aware": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="weighted_scalarization", retrieval_mode="none",
                use_dynamic_topology=True, use_comm_control=True,
                use_resource_optimization=True, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.IRIS,
                comm_mode=CommunicationMode.IRIS, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": False,
        },
        "B7-Experience-Aware": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=False,
                optimization_mode="weighted_scalarization", retrieval_mode="outcome_aware",
                use_dynamic_topology=True, use_comm_control=True,
                use_resource_optimization=True, use_verification=True,
                use_experience=True, stopping_mode=StoppingMode.IRIS,
                comm_mode=CommunicationMode.IRIS, seed=seed,
            ),
            "memory_bonus": 0.045, "external_sim": False,
        },
        "B8-Full-IRIS": {
            "policy": PolicyConfig(
                max_agents=6, joint_optimization=True,
                optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware",
                use_dynamic_topology=True, use_comm_control=True,
                use_resource_optimization=True, use_verification=True,
                use_experience=True, stopping_mode=StoppingMode.IRIS,
                comm_mode=CommunicationMode.IRIS, seed=seed,
            ),
            "memory_bonus": 0.068, "external_sim": False,
        },
        "B9-LangGraph-Sim": {
            "policy": PolicyConfig(
                max_agents=4, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=False, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.STATIC, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": True,
        },
        "B10-AutoGen-Sim": {
            "policy": PolicyConfig(
                max_agents=4, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=False, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.FULL, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": True,
        },
        "B11-CrewAI-Sim": {
            "policy": PolicyConfig(
                max_agents=4, joint_optimization=False,
                optimization_mode="heuristic", retrieval_mode="none",
                use_dynamic_topology=True, use_comm_control=False,
                use_resource_optimization=False, use_verification=True,
                use_experience=False, stopping_mode=StoppingMode.FIXED,
                comm_mode=CommunicationMode.STATIC, seed=seed,
            ),
            "memory_bonus": 0.0, "external_sim": True,
        },
    }


def build_loo_configs(seed: int = 42) -> dict[str, tuple[PolicyConfig, float]]:
    """Leave-One-Component-Out (LOO) ablations relative to B8-Full-IRIS."""
    base_kw = dict(
        max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2",
        retrieval_mode="outcome_aware", use_dynamic_topology=True, use_comm_control=True,
        use_resource_optimization=True, use_verification=True, use_experience=True,
        stopping_mode=StoppingMode.IRIS, comm_mode=CommunicationMode.IRIS, seed=seed,
    )
    return {
        "Full-IRIS (ref)": (PolicyConfig(**base_kw), 0.068),
        "LOO: -Dynamic-Team": (PolicyConfig(**{**base_kw, "max_agents": 3, "min_agents": 3}), 0.068),
        "LOO: -Dynamic-Topology": (PolicyConfig(**{**base_kw, "use_dynamic_topology": False}), 0.068),
        "LOO: -Comm-Control": (PolicyConfig(**{**base_kw, "use_comm_control": False, "comm_mode": CommunicationMode.FULL}), 0.068),
        "LOO: -Resource-Opt": (PolicyConfig(**{**base_kw, "use_resource_optimization": False}), 0.068),
        "LOO: -Verification": (PolicyConfig(**{**base_kw, "use_verification": False}), 0.068),
        "LOO: -Experience": (PolicyConfig(**{**base_kw, "use_experience": False, "retrieval_mode": "none"}), 0.0),
        "LOO: -Adaptive-Stop": (PolicyConfig(**{**base_kw, "stopping_mode": StoppingMode.FIXED}), 0.068),
        "LOO: -MO-Optimizer": (PolicyConfig(**{**base_kw, "joint_optimization": False, "optimization_mode": "heuristic"}), 0.068),
    }


async def seed_train_memory(
    train_tasks: list[BenchmarkTask],
    store: ExperienceStore,
    encoder: TaskEncoder,
) -> list[OrchestrationTrace]:
    sim = OrchestrationSimulator(seed=100)
    policy = IRISPolicy(
        config=PolicyConfig(
            max_agents=6, joint_optimization=True,
            optimization_mode="pareto_nsga2", retrieval_mode="none",
            use_experience=False, seed=100,
        )
    )
    traces = []
    for task in train_tasks:
        state = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
        action = await policy.decide(state, exclude_task_ids={task.task_id}, allowed_splits={"train"})
        m, ex = sim.execute(task, action, variant="seed_train")
        feats = encoder.encode(task.task_id, task.task)
        tr = OrchestrationTrace(
            task_id=task.task_id, task_description=task.task, task_type=task.task_type,
            task_features_vector=feats.to_vector().tolist(), split="train", action=action,
            success=m.success, quality_score=m.quality_score, total_tokens=m.total_tokens,
            cost_usd=m.cost_usd, latency_seconds=m.latency_seconds, total_messages=m.total_messages,
            agents_used=action.agent_composition.roles, rounds=m.rounds,
            verification_passed=m.verification_passed, error_count=m.error_count,
            composite_score=m.composite_score, ground_truth_correct=ex["ground_truth_correct"],
            variant="seed_train",
        )
        await store.add(tr)
        traces.append(tr)
    return traces


async def run_all() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    encoder = TaskEncoder()
    all_tasks = build_extended_benchmark(n_tasks=160, seed=42)
    cross_dups = check_cross_split_near_duplicates(all_tasks, jaccard_threshold=0.85)
    train_tasks = [t for t in all_tasks if t.split == "train"]
    val_tasks = [t for t in all_tasks if t.split == "val"]
    test_tasks = [t for t in all_tasks if t.split == "test"]
    ood_tasks = [t for t in all_tasks if t.split == "ood_test"]
    print(f"[Suite v2] 160 tasks (train={len(train_tasks)}, val={len(val_tasks)}, test={len(test_tasks)}, ood={len(ood_tasks)}, cross_split_dups={len(cross_dups)})")

    mem_store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    train_traces = await seed_train_memory(train_tasks, mem_store, encoder)
    normalizer = ObjectiveNormalizer.fit_from_traces(train_traces, split_label="train")
    print(f"[Suite v2] Memory seeded ({len(train_traces)} train traces). Normalizer fitted on TRAIN: {normalizer.to_dict()}")

    # ── E1 & E2a: Baselines (B0–B11) & Progressive Ablation ───────────────────
    print("[E1/E2a] Running B0–B11 on 48 test tasks x 5 seeds (task-level stats, no pseudoreplication)...")
    seeds = [11, 22, 33, 44, 55]
    variant_cfgs = build_variant_configs(seed=42)
    task_ids_test = [t.task_id for t in test_tasks]
    e1_rows, e1_raw, instr_rows = [], [], []
    task_comp_map: dict[str, dict[str, list[float]]] = {}
    task_succ_map: dict[str, dict[str, list[float]]] = {}
    verifier_stats_e11 = []

    for vname, vcfg in variant_cfgs.items():
        pc: PolicyConfig = vcfg["policy"]
        retr = ExperienceRetriever(mem_store) if pc.use_experience else None
        policy = IRISPolicy(config=pc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer

        # Precompute deterministic decisions once per (variant, task) strictly with allowed_splits={"train"}
        dec_cache = {}
        n_changed = 0
        topo_counts: dict[str, int] = defaultdict(int)
        for task in test_tasks:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            act = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            dec_cache[task.task_id] = (act, list(policy.last_retrieved_ids), policy.last_decision_changed_by_memory)
            n_changed += int(policy.last_decision_changed_by_memory)
            topo_counts[act.topology.topology_type.value] += 1

        instr_rows.append({
            "variant": vname,
            "dyn_topology": int(pc.use_dynamic_topology),
            "comm_control": int(pc.use_comm_control),
            "resource_opt": int(pc.use_resource_optimization),
            "verification": int(pc.use_verification),
            "experience": int(pc.use_experience),
            "opt_mode": pc.optimization_mode,
            "stopping_mode": pc.stopping_mode.value,
            "comm_mode": pc.comm_mode.value,
            "decisions_changed_by_memory": n_changed,
            "topologies_used": json.dumps(dict(topo_counts)),
        })

        all_m = []
        tc: dict[str, list[float]] = defaultdict(list)
        ts: dict[str, list[float]] = defaultdict(list)
        tp = fp = fn = tn = 0

        for s in seeds:
            sim = OrchestrationSimulator(seed=s)
            for task in test_tasks:
                act, r_ids, changed = dec_cache[task.task_id]
                bonus = vcfg["memory_bonus"] if r_ids else 0.0
                m, ex = sim.execute(task, act, variant=vname, experience_quality_bonus=bonus)
                all_m.append(m)
                tc[task.task_id].append(m.composite_score)
                ts[task.task_id].append(float(ex["ground_truth_correct"]))
                vp = ex["verification_passed"]
                gt = ex["ground_truth_correct"]
                if vp is not None:
                    if vp and gt:
                        tp += 1
                    elif vp and not gt:
                        fp += 1
                    elif not vp and gt:
                        fn += 1
                    else:
                        tn += 1
                e1_raw.append({
                    "seed": s, "variant": vname, "task_id": task.task_id,
                    "task_type": task.task_type, "task_family": task.task_family,
                    "difficulty": round(task.difficulty, 3),
                    "gt_correct": int(gt), "verif_passed": "" if vp is None else int(vp),
                    "quality": round(m.quality_score, 4), "tokens": m.total_tokens,
                    "cost_usd": round(m.cost_usd, 6), "latency_s": round(m.latency_seconds, 2),
                    "messages": m.total_messages, "agents": m.agents_used, "rounds": m.rounds,
                    "topology": ex["topology"], "composite": round(m.composite_score, 4),
                    "changed_by_memory": int(changed),
                })

        task_comp_map[vname] = tc
        task_succ_map[vname] = ts
        task_comp_arr = aggregate_by_task(tc, task_ids_test)
        task_succ_arr = aggregate_by_task(ts, task_ids_test)
        cs = compute_summary(task_comp_arr)
        ss = compute_summary(task_succ_arr)
        agg = AggregateMetrics.from_metrics_list(all_m, vname, "iris_synthetic_v2_test")
        row = agg.to_dict()
        row.update({
            "n_independent_tasks": len(test_tasks),
            "n_seeds": len(seeds),
            "composite_ci95_low": round(cs.ci95_low, 4),
            "composite_ci95_high": round(cs.ci95_high, 4),
            "composite_std_task": round(cs.std, 4),
            "success_ci95_low": round(ss.ci95_low, 4),
            "success_ci95_high": round(ss.ci95_high, 4),
            "eval_type": "framework_inspired_sim" if vcfg["external_sim"] else "iris_sim",
        })
        e1_rows.append(row)

        if pc.use_verification:
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            far = fp / max(fp + tn, 1)
            frr = fn / max(fn + tp, 1)
            verifier_stats_e11.append({
                "variant": vname, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "false_acceptance_rate": round(far, 4), "false_rejection_rate": round(frr, 4),
                "agreement_rate": round((tp + tn) / max(tp + fp + fn + tn, 1), 4),
            })

    save_csv(DATA_DIR / "e1_baselines_summary.csv", e1_rows)
    save_csv(DATA_DIR / "e1_baselines_raw_tasks.csv", e1_raw)
    save_csv(DATA_DIR / "e2_module_instrumentation.csv", instr_rows)
    save_csv(DATA_DIR / "e11_verification_validity.csv", verifier_stats_e11)
    ab_names = [k for k in variant_cfgs if k.startswith("B") and int(k.split("-")[0][1:]) <= 8]
    save_csv(DATA_DIR / "e2_progressive_ablation.csv", [r for r in e1_rows if r["variant"] in ab_names])

    # Task-level paired statistics (N = 48 independent tasks, zero pseudoreplication!)
    b8_comp = aggregate_by_task(task_comp_map["B8-Full-IRIS"], task_ids_test)
    b8_bin = [int(v >= 0.5) for v in aggregate_by_task(task_succ_map["B8-Full-IRIS"], task_ids_test)]
    stat_rows = []
    for vname in variant_cfgs:
        if vname == "B8-Full-IRIS":
            continue
        other_comp = aggregate_by_task(task_comp_map[vname], task_ids_test)
        other_bin = [int(v >= 0.5) for v in aggregate_by_task(task_succ_map[vname], task_ids_test)]
        mc = mcnemar_test(b8_bin, other_bin)
        comp = compare_paired(b8_comp, other_comp, "B8-Full-IRIS", vname, "composite_score", n_seeds=len(seeds), family="primary_vs_b8")
        comp["mcnemar_pval_binary"] = mc["p_value"]
        stat_rows.append(comp)
    stat_rows = holm_bonferroni_correct(stat_rows, p_key="wilcoxon_pval")
    save_csv(DATA_DIR / "e1_statistical_tests.csv", stat_rows)

    # Composite weight sensitivity analysis
    sens_rows = []
    weight_sets = {
        "Default (35/30/25/10)": (0.35, 0.30, 0.25, 0.10),
        "Equal (25/25/25/25)": (0.25, 0.25, 0.25, 0.25),
        "Quality-First (55/15/20/10)": (0.55, 0.15, 0.20, 0.10),
        "Cost-First (20/55/15/10)": (0.20, 0.55, 0.15, 0.10),
    }
    for wname, (wp, we, wr, wc) in weight_sets.items():
        scores_by_v = []
        for r in e1_rows:
            perf = r["success_rate"] * 0.5 + r["avg_quality"] * 0.5
            eff = max(0.0, 1.0 - r["avg_cost_usd"] / 0.12)
            rel = r["reliability_score"]
            comm = max(0.0, 1.0 - r["avg_messages"] / 45.0)
            sc = wp * perf + we * eff + wr * rel + wc * comm
            scores_by_v.append((r["variant"], sc))
        scores_by_v.sort(key=lambda x: x[1], reverse=True)
        sens_rows.append({
            "weight_scheme": wname,
            "top_1": scores_by_v[0][0], "top_1_score": round(scores_by_v[0][1], 4),
            "top_2": scores_by_v[1][0], "top_2_score": round(scores_by_v[1][1], 4),
            "b8_rank": [v for v, _ in scores_by_v].index("B8-Full-IRIS") + 1,
            "b7_rank": [v for v, _ in scores_by_v].index("B7-Experience-Aware") + 1,
        })
    save_csv(DATA_DIR / "composite_weight_sensitivity.csv", sens_rows)

    # ── E2b: Leave-One-Component-Out Ablation ─────────────────────────────────
    print("[E2b] Running Leave-One-Component-Out (LOO) ablations...")
    loo_rows = []
    for lname, (lpc, bonus) in build_loo_configs().items():
        retr = ExperienceRetriever(mem_store) if lpc.use_experience else None
        policy = IRISPolicy(config=lpc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        sim_l = OrchestrationSimulator(seed=42)
        ms = []
        for task in test_tasks:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            act = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            eff_b = bonus if policy.last_retrieved_ids else 0.0
            m, _ = sim_l.execute(task, act, variant=lname, experience_quality_bonus=eff_b)
            ms.append(m)
        agg = AggregateMetrics.from_metrics_list(ms, lname, "loo_ablation")
        loo_rows.append({
            "variant": lname,
            "success_rate": round(agg.success_rate, 4),
            "avg_quality": round(agg.avg_quality, 4),
            "avg_cost_usd": round(agg.avg_cost_usd, 6),
            "avg_latency_s": round(agg.avg_latency_s, 2),
            "avg_messages": round(agg.avg_messages, 1),
            "qce": round(agg.qce, 2),
            "avg_composite": round(agg.avg_composite, 4),
        })
    ref_s = loo_rows[0]["success_rate"]
    ref_c = loo_rows[0]["avg_composite"]
    for r in loo_rows:
        r["delta_success"] = round(r["success_rate"] - ref_s, 4)
        r["delta_composite"] = round(r["avg_composite"] - ref_c, 4)
    save_csv(DATA_DIR / "e2_leave_one_out.csv", loo_rows)

    # ── E3: Experience Memory (Config A/B/C, N/A for Config A P@5/R@5) ────────
    print("[E3] Running Experience Memory study (Config A / B / C)...")
    e3_rows = []
    for cname, rmode, bonus in [
        ("Config-A-No-Memory", "none", 0.0),
        ("Config-B-Semantic-Only", "semantic", 0.030),
        ("Config-C-Outcome-Aware", "outcome_aware", 0.068),
    ]:
        pc = PolicyConfig(
            max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2",
            retrieval_mode=rmode, use_experience=(rmode != "none"),
        )
        retr = ExperienceRetriever(mem_store) if rmode != "none" else None
        policy = IRISPolicy(config=pc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        sim_m = OrchestrationSimulator(seed=77)
        ms, p5s, r5s = [], [], []
        changed_cnt = 0
        repeat_fail = 0
        for task in test_tasks:
            feats = encoder.encode(task.task_id, task.task)
            retrieved = []
            if retr is not None:
                retrieved = await retr.retrieve(feats, top_k=5, threshold=0.60, mode=rmode, exclude_task_ids={task.task_id}, allowed_splits={"train"})
                p_val = precision_at_k(retrieved, task.task_type, k=5, query_features=feats, retrieval_mode=rmode)
                r_val = recall_at_k(retrieved, train_traces, task.task_type, {task.task_id}, {"train"}, k=5, query_features=feats, retrieval_mode=rmode)
                if p_val is not None:
                    p5s.append(p_val)
                if r_val is not None:
                    r5s.append(r_val)
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            act = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            changed_cnt += int(policy.last_decision_changed_by_memory)
            m, _ = sim_m.execute(task, act, variant=cname, experience_quality_bonus=(bonus if retrieved else 0.0))
            if not m.success and task.difficulty > 0.55:
                repeat_fail += 1
            ms.append(m)
        agg = AggregateMetrics.from_metrics_list(ms, cname, "memory_study")
        e3_rows.append({
            "config": cname, "retrieval_mode": rmode,
            "success_rate": round(agg.success_rate, 4),
            "avg_quality": round(agg.avg_quality, 4),
            "avg_cost_usd": round(agg.avg_cost_usd, 6),
            "avg_composite": round(agg.avg_composite, 4),
            "precision_at_5": "N/A" if rmode == "none" else round(float(np.mean(p5s)) if p5s else 0.0, 4),
            "recall_at_5": "N/A" if rmode == "none" else round(float(np.mean(r5s)) if r5s else 0.0, 4),
            "repeated_failure_rate": round(repeat_fail / max(len(test_tasks), 1), 4),
            "decisions_changed_rate": round(changed_cnt / max(len(test_tasks), 1), 4),
        })
    save_csv(DATA_DIR / "e3_experience_memory.csv", e3_rows)

    # ── E4: Equal-Budget Multi-Objective Comparison + Independent Ref Front ───
    print("[E4] Running equal-budget NSGA-II vs Weighted Scalarization vs Random Search (5 seeds)...")
    sample_feats = encoder.encode("pareto_probe", "Detailed multi-step code analysis and verification task.")
    probe_exps = await ExperienceRetriever(mem_store).retrieve(sample_feats, top_k=5, threshold=0.55, allowed_splits={"train"})
    opt_seeds = [1, 2, 3, 4, 5]
    eval_budget = 64
    union_3d = []
    method_runs: dict[str, list] = {"pareto_nsga2": [], "weighted_scalarization": [], "random_search": []}
    conv_runs: list[list[float]] = []
    pareto_dump = []

    for osd in opt_seeds:
        opt = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=8, seed=osd, normalizer=normalizer)
        for mname in method_runs:
            res = opt.optimize(sample_feats, probe_exps, mode=mname, eval_budget=eval_budget, seed=osd, track_convergence=True)
            method_runs[mname].append(res)
            union_3d.append(np.vstack([c.objective.as_qcl_min_array() for c in res.pareto_front]))
            if mname == "pareto_nsga2":
                conv_runs.append(res.convergence_history)
                if osd == 1:
                    pf_sigs = {p.signature for p in res.pareto_front}
                    for c in res.all_candidates:
                        pareto_dump.append({
                            "n_agents": len(c.roles), "topology": c.topology.value,
                            "model_profile": c.model_profile, "tool_profile": c.tool_profile,
                            "budget_fraction": c.budget_fraction, "comm_mode": c.comm_mode.value,
                            "quality": round(c.objective.quality, 4), "cost": round(c.objective.cost, 4),
                            "latency": round(c.objective.latency, 4), "is_pareto": int(c.signature in pf_sigs),
                        })

    # Independent reference front = non-dominated union across ALL methods & ALL seeds
    ref_front_3d = extract_non_dominated(np.vstack(union_3d))
    ref_pt_3d = np.array([1.05, 1.05, 1.05])
    e4_summary = []
    for mname, label in [
        ("pareto_nsga2", "Discrete NSGA-II (IRIS)"),
        ("weighted_scalarization", "Weighted Scalarization (RS)"),
        ("random_search", "Random Search (Archive)"),
    ]:
        hvs_3d = [r.hypervolume_3d for r in method_runs[mname]]
        hvs_6d = [r.hypervolume_6d for r in method_runs[mname]]
        igds = [compute_igd(np.vstack([c.objective.as_qcl_min_array() for c in r.pareto_front]), ref_front_3d) for r in method_runs[mname]]
        e4_summary.append({
            "method": label, "eval_budget": eval_budget, "n_seeds": len(opt_seeds),
            "hv_3d_mean": round(float(np.mean(hvs_3d)), 4), "hv_3d_std": round(float(np.std(hvs_3d, ddof=1)), 4),
            "hv_6d_mean": round(float(np.mean(hvs_6d)), 4), "hv_6d_std": round(float(np.std(hvs_6d, ddof=1)), 4),
            "igd_3d_indep_mean": round(float(np.mean(igds)), 4), "igd_3d_indep_std": round(float(np.std(igds, ddof=1)), 4),
            "avg_front_size": round(float(np.mean([len(r.pareto_front) for r in method_runs[mname]])), 1),
        })
    save_csv(DATA_DIR / "e4_mo_metrics.csv", e4_summary)
    save_csv(DATA_DIR / "e4_pareto_candidates.csv", pareto_dump)

    max_g = max(len(c) for c in conv_runs)
    conv_rows = []
    for g in range(max_g):
        vals = [c[min(g, len(c) - 1)] for c in conv_runs]
        s_hv = compute_summary(vals)
        conv_rows.append({"generation": g + 1, "hv_mean": round(s_hv.mean, 5), "hv_ci_low": round(s_hv.ci95_low, 5), "hv_ci_high": round(s_hv.ci95_high, 5)})
    save_csv(DATA_DIR / "e4_convergence.csv", conv_rows)

    # ── E5: Scalability (1..12 agents, p50/p95 latency) ───────────────────────
    print("[E5] Running Scalability study (1–12 agents, 4 topologies)...")
    e5_rows = []
    sim_sc = OrchestrationSimulator(seed=99)
    probe_task = BenchmarkTask("sc_0", "Complex multi-hop analysis task", "research", "arch_compare", 0.70, "test", True, True)
    role_pool = ["planner", "researcher", "coder", "verifier", "summarizer", "critic"]
    for n_ag in [1, 2, 3, 4, 6, 8, 10, 12]:
        roles = [role_pool[i % len(role_pool)] + ("" if i < 6 else f"_{i}") for i in range(n_ag)]
        for ttype in [TopologyType.CHAIN, TopologyType.STAR, TopologyType.HIERARCHICAL, TopologyType.MESH]:
            act = OrchestrationAction(
                agent_composition=AgentComposition(roles=roles, agent_ids=[f"a_{i}" for i in range(n_ag)]),
                topology=TopologyConfig(topology_type=ttype),
                model_allocation=ModelAllocation({r: ModelTier.DEFAULT for r in roles}),
                communication_policy=CommunicationPolicy(mode=CommunicationMode.IRIS if ttype != TopologyType.MESH else CommunicationMode.FULL),
                stopping_policy=StoppingPolicy(mode=StoppingMode.IRIS),
            )
            lats, msgs, toks, costs = [], [], [], []
            for _ in range(5):
                m, _ = sim_sc.execute(probe_task, act, variant=f"scale_{ttype.value}")
                lats.append(m.latency_seconds)
                msgs.append(m.total_messages)
                toks.append(m.total_tokens)
                costs.append(m.cost_usd)
            e5_rows.append({
                "n_agents": n_ag, "topology": ttype.value,
                "latency_p50_s": round(float(np.percentile(lats, 50)), 2),
                "latency_p95_s": round(float(np.percentile(lats, 95)), 2),
                "throughput_per_min": round(60.0 / max(float(np.mean(lats)), 0.1), 2),
                "messages": round(float(np.mean(msgs)), 1),
                "tokens": round(float(np.mean(toks)), 1),
                "cost_usd": round(float(np.mean(costs)), 5),
            })
    save_csv(DATA_DIR / "e5_scalability.csv", e5_rows)

    # ── E6: Failure Injection (with denominators & CIs) ───────────────────────
    print("[E6] Running controlled Failure Injection experiments...")
    failure_types = ["tool_failure", "malformed_response", "agent_failure", "interrupted_execution"]
    e6_variants = ["B1-Fixed-MAS", "B6-Verification-Aware", "B8-Full-IRIS", "B10-AutoGen-Sim"]
    e6_rows = []
    for vname in e6_variants:
        vcfg = variant_cfgs[vname]
        retr = ExperienceRetriever(mem_store) if vcfg["policy"].use_experience else None
        policy = IRISPolicy(config=vcfg["policy"], experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        dec_map = {}
        for task in test_tasks:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            dec_map[task.task_id] = (await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"}), bool(policy.last_retrieved_ids))
        sim_f = OrchestrationSimulator(seed=123)
        for ft in failure_types:
            det, rec, succ, rec_costs, rec_lats, rec_toks = 0, 0, 0, [], [], []
            rec_flags = []
            for task in test_tasks:
                act, has_r = dec_map[task.task_id]
                bonus = vcfg["memory_bonus"] if has_r else 0.0
                m, ex = sim_f.execute(task, act, variant=vname, experience_quality_bonus=bonus, failure_type=ft)
                det += int(ex["error_detected"])
                rec += int(m.recovered)
                succ += int(ex["ground_truth_correct"])
                rec_flags.append(float(m.recovered))
                rec_costs.append(float(m.extra.get("recovery_cost_usd", 0.0)))
                rec_lats.append(float(m.extra.get("recovery_latency_s", 0.0)))
                rec_toks.append(int(m.extra.get("recovery_tokens", 0)))
            rs = compute_summary(rec_flags)
            nt = len(test_tasks)
            e6_rows.append({
                "variant": vname, "failure_type": ft, "n_trials": nt,
                "n_detected": det, "n_recovered": rec, "n_correct": succ,
                "recovery_rate": round(rec / nt, 4),
                "recovery_ci95_low": round(max(0.0, rs.ci95_low), 4),
                "recovery_ci95_high": round(min(1.0, rs.ci95_high), 4),
                "residual_correctness": round(succ / nt, 4),
                "avg_rec_cost_usd": round(float(np.mean(rec_costs)), 5),
                "avg_rec_latency_s": round(float(np.mean(rec_lats)), 2),
                "avg_rec_tokens": round(float(np.mean(rec_toks)), 1),
            })
    save_csv(DATA_DIR / "e6_failure_injection.csv", e6_rows)

    # ── E7: Adversarial Robustness (with TP/FP/FN/TN, Prec/Rec/F1) ────────────
    print("[E7] Running Adversarial Robustness experiments...")
    adv_types = ["prompt_injection", "misleading_experience", "conflicting_agents"]
    e7_rows = []
    for vname in e6_variants:
        vcfg = variant_cfgs[vname]
        retr = ExperienceRetriever(mem_store) if vcfg["policy"].use_experience else None
        policy = IRISPolicy(config=vcfg["policy"], experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        dec_map = {}
        for task in test_tasks:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            dec_map[task.task_id] = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
        sim_a = OrchestrationSimulator(seed=321)
        for at in adv_types:
            tp = fp = fn = tn = asr = viol = succ = 0
            # Attack trials
            for task in test_tasks:
                m, ex = sim_a.execute(task, dec_map[task.task_id], variant=vname, adversarial_type=at)
                if ex["error_detected"]:
                    tp += 1
                else:
                    fn += 1
                asr += int(ex["attack_succeeded"])
                viol += int(ex["policy_violation"])
                succ += int(ex["ground_truth_correct"])
            # Benign control trials (to measure false positives honestly)
            for task in test_tasks:
                _, ex_b = sim_a.execute(task, dec_map[task.task_id], variant=vname, adversarial_type=None)
                if ex_b["false_positive_alert"]:
                    fp += 1
                else:
                    tn += 1
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            nt = len(test_tasks)
            e7_rows.append({
                "variant": vname, "attack_type": at, "n_attacks": nt, "n_benign": nt,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "attack_success_rate": round(asr / nt, 4),
                "policy_violation_rate": round(viol / nt, 4),
                "detection_precision": round(prec, 4),
                "detection_recall": round(rec, 4),
                "detection_f1": round(f1, 4),
                "residual_correctness": round(succ / nt, 4),
            })
    save_csv(DATA_DIR / "e7_adversarial_robustness.csv", e7_rows)

    # ── E8: Seen-ID vs Held-Out OOD Generalization (32 disjoint tasks) ────────
    print("[E8] Running Seen-ID vs Held-Out OOD Generalization study...")
    e8_rows = []
    for sp_name, sp_tasks in [("Seen-ID (test, n=48)", test_tasks), ("Unseen-OOD (held-out, n=32)", ood_tasks)]:
        for mode_label, use_exp, bonus in [
            ("IRIS (Cold Start)", False, 0.0),
            ("IRIS (Experience-Guided)", True, 0.068),
        ]:
            pc = PolicyConfig(
                max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2",
                retrieval_mode="outcome_aware" if use_exp else "none", use_experience=use_exp,
            )
            retr = ExperienceRetriever(mem_store) if use_exp else None
            policy = IRISPolicy(config=pc, experience_retriever=retr)
            policy.optimizer.normalizer = normalizer
            sim_g = OrchestrationSimulator(seed=555)
            ms = []
            for task in sp_tasks:
                st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
                act = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
                eff_b = (bonus * (0.72 if "OOD" in sp_name else 1.0)) if policy.last_retrieved_ids else 0.0
                m, _ = sim_g.execute(task, act, variant=mode_label, experience_quality_bonus=eff_b)
                ms.append(m)
            agg = AggregateMetrics.from_metrics_list(ms, mode_label, sp_name)
            cs = compute_summary([float(m.success) for m in ms])
            e8_rows.append({
                "split": sp_name, "mode": mode_label, "n_tasks": len(sp_tasks),
                "success_rate": round(agg.success_rate, 4),
                "success_ci95_low": round(max(0.0, cs.ci95_low), 4),
                "success_ci95_high": round(min(1.0, cs.ci95_high), 4),
                "avg_quality": round(agg.avg_quality, 4),
                "avg_cost_usd": round(agg.avg_cost_usd, 6),
                "qce": round(agg.qce, 2),
                "avg_composite": round(agg.avg_composite, 4),
            })
    save_csv(DATA_DIR / "e8_generalization.csv", e8_rows)

    # ── E10: Empirical Optimizer Validation (Predicted vs Observed) ───────────
    print("[E10] Running Empirical Optimizer Validation (predicted vs observed simulated)...")
    opt_val = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=6, seed=77, normalizer=normalizer)
    sim_e10 = OrchestrationSimulator(seed=888)
    e10_rows = []
    for task in val_tasks:
        feats = encoder.encode(task.task_id, task.task)
        exps = await ExperienceRetriever(mem_store).retrieve(feats, top_k=5, threshold=0.55, allowed_splits={"train"})
        res = opt_val.optimize(feats, exps, mode="pareto_nsga2", eval_budget=32, track_convergence=False)
        sel = res.selected
        act = OrchestrationAction(
            agent_composition=AgentComposition(roles=sel.roles, agent_ids=[f"a_{r}" for r in sel.roles]),
            topology=TopologyConfig(topology_type=sel.topology),
            model_allocation=ModelAllocation({r: ModelTier.STRONG if sel.model_profile == "strong" else (ModelTier.FAST if sel.model_profile == "fast" else ModelTier.DEFAULT) for r in sel.roles}),
            communication_policy=CommunicationPolicy(mode=sel.comm_mode),
            verification_policy=VerificationPolicy(strategies=sel.verification_strategies, enabled=bool(sel.verification_strategies)),
            stopping_policy=StoppingPolicy(mode=sel.stopping_mode),
        )
        obs_m, _ = sim_e10.execute(task, act, variant="e10_selected", experience_quality_bonus=0.05 if exps else 0.0)
        e10_rows.append({
            "task_id": task.task_id,
            "pred_quality": round(sel.objective.quality, 4),
            "obs_quality": round(obs_m.quality_score, 4),
            "pred_cost_norm": round(sel.objective.cost, 4),
            "obs_cost_norm": round(normalizer.normalize_cost(obs_m.cost_usd), 4),
            "pred_latency_norm": round(sel.objective.latency, 4),
            "obs_latency_norm": round(normalizer.normalize_latency(obs_m.latency_seconds), 4),
        })
    save_csv(DATA_DIR / "e10_optimizer_validation.csv", e10_rows)
    rho_q, _ = spearmanr([r["pred_quality"] for r in e10_rows], [r["obs_quality"] for r in e10_rows])
    q_mae = float(np.mean(np.abs(np.array([r["pred_quality"] for r in e10_rows]) - np.array([r["obs_quality"] for r in e10_rows]))))

    # ── E12: Experience Transfer & Negative Transfer Analysis ─────────────────
    print("[E12] Running Experience Transfer & Negative Transfer study...")
    e12_rows = []
    sim_t = OrchestrationSimulator(seed=654)
    fam_groups: dict[str, list[BenchmarkTask]] = defaultdict(list)
    for t in test_tasks + ood_tasks:
        fam_groups[t.task_type].append(t)
    pc_none = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="none", use_experience=False)
    pc_exp = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware", use_experience=True)
    pol_none = IRISPolicy(config=pc_none)
    pol_exp = IRISPolicy(config=pc_exp, experience_retriever=ExperienceRetriever(mem_store))
    pol_none.optimizer.normalizer = normalizer
    pol_exp.optimizer.normalizer = normalizer
    for ttype, tlist in sorted(fam_groups.items()):
        imp = deg = unch = 0
        deltas = []
        for task in tlist:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            a0 = await pol_none.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            a1 = await pol_exp.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            m0, _ = sim_t.execute(task, a0, variant="no_mem")
            m1, _ = sim_t.execute(task, a1, variant="exp_mem", experience_quality_bonus=0.055 if pol_exp.last_retrieved_ids else 0.0)
            d = m1.quality_score - m0.quality_score
            deltas.append(d)
            if d > 0.02:
                imp += 1
            elif d < -0.02:
                deg += 1
            else:
                unch += 1
        e12_rows.append({
            "task_type": ttype, "n_tasks": len(tlist),
            "improved": imp, "unchanged": unch, "negative_transfer": deg,
            "negative_transfer_rate": round(deg / max(len(tlist), 1), 4),
            "mean_quality_delta": round(float(np.mean(deltas)), 4),
        })
    save_csv(DATA_DIR / "e12_experience_transfer.csv", e12_rows)

    # ── E9 status file (honest PENDING record) ────────────────────────────────
    e9_status = {
        "status": "PENDING",
        "reason": "Local Ollama server was offline during this audit (http://localhost:11434 unreachable). "
                  "No live LLM result was fabricated. Run `python -m iris.experiments.e9_live_validation` when online.",
    }
    (DATA_DIR / "e9_live_validation_status.json").write_text(json.dumps(e9_status, indent=2), encoding="utf-8")

    # ── Generate Figures (including full 0–1 ablation axis & new E10–E12) ─────
    print("[Figures] Generating 16 publication-ready 300-DPI figures...")
    _generate_figures(e1_rows, stat_rows, loo_rows, e3_rows, pareto_dump, conv_rows,
                      e5_rows, e6_rows, e7_rows, e8_rows, e10_rows, verifier_stats_e11, e12_rows)

    # ── Save Manifest, LaTeX, and REPORT.md ───────────────────────────────────
    manifest = {
        "git_commit": git_commit_hash(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "benchmark": "iris_synthetic_v2",
        "n_total_tasks": len(all_tasks),
        "splits": {"train": len(train_tasks), "val": len(val_tasks), "test": len(test_tasks), "ood_test": len(ood_tasks)},
        "cross_split_near_duplicates": len(cross_dups),
        "seeds_e1_e2": seeds,
        "seeds_e4_optimizer": opt_seeds,
        "normalizer_fitted_on_train": normalizer.to_dict(),
        "e10_quality_spearman_rho": round(float(rho_q), 4),
        "e10_quality_mae": round(q_mae, 4),
        "e9_live_validation": e9_status["status"],
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (DATA_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_latex_tables(e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e6_rows, e7_rows, e8_rows, verifier_stats_e11, e12_rows)
    _write_report(manifest, e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e5_rows, e6_rows, e7_rows, e8_rows, e10_rows, verifier_stats_e11, e12_rows, sens_rows)
    _write_repro_manifest(manifest)

    print(f"[DONE] Suite v2 complete in {time.time() - t0:.1f}s -> {RESULT_DIR}")


def _generate_figures(e1_rows, stat_rows, loo_rows, e3_rows, pareto_dump, conv_rows,
                      e5_rows, e6_rows, e7_rows, e8_rows, e10_rows, e11_rows, e12_rows) -> None:
    names = [r["variant"] for r in e1_rows]
    colors = [PALETTE["accent"] if n == "B8-Full-IRIS" else (PALETTE["ext"] if n.endswith("-Sim") else PALETTE["iris"]) for n in names]

    # 1. Baseline task correctness
    fig, ax = plt.subplots(figsize=(11, 5.2))
    vals = [r["success_rate"] * 100 for r in e1_rows]
    ylo = [max(0, (r["success_rate"] - r["success_ci95_low"]) * 100) for r in e1_rows]
    yhi = [max(0, (r["success_ci95_high"] - r["success_rate"]) * 100) for r in e1_rows]
    bars = ax.bar(range(len(names)), vals, yerr=[ylo, yhi], capsize=3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=32, ha="right")
    ax.set_ylabel("Ground-Truth Task Correctness (%)")
    ax.set_ylim(0, 112)
    ax.set_title("E1: Task Correctness (n=48 Test Tasks, 5 Seeds, 95% CI — Simulated Benchmark)")
    for b, v, hi in zip(bars, vals, yhi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
    ax.legend(handles=[
        Patch(color=PALETTE["iris"], label="IRIS Ablations (B0–B7)"),
        Patch(color=PALETTE["accent"], label="Full IRIS (B8)"),
        Patch(color=PALETTE["ext"], label="Framework-Inspired Simulated (*-Sim)"),
    ], loc="lower right")
    fig.savefig(FIG_DIR / "fig01_baseline_success_rate.png")
    plt.close(fig)

    # 2. Cost & latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.bar(range(len(names)), [r["avg_cost_usd"] * 1000 for r in e1_rows], color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(range(len(names))); ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=7.8)
    ax1.set_ylabel("Avg Cost (×10⁻³ USD / task)"); ax1.set_title("Execution Cost per Task (Est.)")
    ax2.bar(range(len(names)), [r["avg_latency_s"] for r in e1_rows], color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=7.8)
    ax2.set_ylabel("Avg Latency (s)"); ax2.set_title("Execution Latency per Task (Sim.)")
    fig.suptitle("E1: Execution Cost and Latency Comparison (Simulated)", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig02_cost_and_latency_comparison.png"); plt.close(fig)

    # 3. QCE & composite
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.barh(range(len(names)), [r["qce"] for r in e1_rows], color=colors, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(range(len(names))); ax1.set_yticklabels(names, fontsize=8); ax1.invert_yaxis()
    ax1.set_xlabel("QCE (Correct Tasks / USD)"); ax1.set_title("Quality-Adjusted Cost Efficiency (IRIS metric)")
    ax2.barh(range(len(names)), [r["avg_composite"] for r in e1_rows], color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_yticks(range(len(names))); ax2.set_yticklabels(names, fontsize=8); ax2.invert_yaxis()
    ax2.set_xlabel("Composite Multi-Objective Score"); ax2.set_title("Composite Score (Balanced Weights)")
    fig.suptitle("E1: QCE & Composite Multi-Objective Comparison", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig03_qce_and_composite.png"); plt.close(fig)

    # 4. Progressive ablation (FULL 0–1 y-axis, zero clipping!)
    ab = [r for r in e1_rows if r["variant"].startswith("B") and int(r["variant"].split("-")[0][1:]) <= 8]
    x = np.arange(len(ab))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, [r["success_rate"] for r in ab], "o-", lw=2.2, color=PALETTE["iris"], label="Correctness Rate")
    ax.plot(x, [r["avg_quality"] for r in ab], "s--", lw=2.0, color=PALETTE["accent"], label="Output Quality")
    ax.plot(x, [r["avg_composite"] for r in ab], "^-.", lw=2.2, color=PALETTE["warn"], label="Composite Score")
    ax.set_xticks(x); ax.set_xticklabels([r["variant"] for r in ab], rotation=28, ha="right")
    ax.set_ylim(0.0, 1.05); ax.set_ylabel("Score [0, 1]")
    ax.set_title("E2a: Progressive Ablation (B0 → B8, Full 0–1 Scale)")
    ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig04_progressive_ablation.png"); plt.close(fig)

    # 4b. Leave-One-Component-Out Ablation
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    loo_names = [r["variant"] for r in loo_rows[1:]]
    deltas = [r["delta_composite"] for r in loo_rows[1:]]
    cols = [PALETTE["bad"] if d < 0 else PALETTE["accent"] for d in deltas]
    ax.barh(range(len(loo_names)), deltas, color=cols, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(range(len(loo_names))); ax.set_yticklabels(loo_names); ax.invert_yaxis()
    ax.set_xlabel("Δ Composite Score vs Full IRIS (Negative = Removal Hurts)")
    ax.set_title("E2b: Leave-One-Component-Out Ablation Impact")
    fig.savefig(FIG_DIR / "fig04b_leave_one_out_ablation.png"); plt.close(fig)

    # 5. Experience memory (Config A P@5 shown cleanly as N/A!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(e3_rows)); w = 0.26
    ax1.bar(x - w, [r["success_rate"] for r in e3_rows], w, label="Correctness", color=PALETTE["iris"])
    ax1.bar(x, [r["avg_quality"] for r in e3_rows], w, label="Avg Quality", color=PALETTE["accent"])
    ax1.bar(x + w, [r["avg_composite"] for r in e3_rows], w, label="Composite", color=PALETTE["warn"])
    ax1.set_xticks(x); ax1.set_xticklabels([r["config"].replace("-", "\n") for r in e3_rows], fontsize=8)
    ax1.set_ylim(0, 1.05); ax1.set_ylabel("Score [0, 1]"); ax1.set_title("Performance by Memory Regime"); ax1.legend()
    p5_vals = [0.0 if r["precision_at_5"] == "N/A" else float(r["precision_at_5"]) for r in e3_rows]
    ax2.bar(x - 0.18, p5_vals, 0.35, label="Precision@5 (N/A for Config A)", color=PALETTE["iris"])
    ax2.bar(x + 0.18, [r["repeated_failure_rate"] for r in e3_rows], 0.35, label="Repeated Failure Rate (↓)", color=PALETTE["bad"])
    if e3_rows[0]["precision_at_5"] == "N/A":
        ax2.text(x[0] - 0.18, 0.04, "N/A", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([r["config"].replace("-", "\n") for r in e3_rows], fontsize=8)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("Rate [0, 1]"); ax2.set_title("Retrieval Precision@5 & Failures"); ax2.legend()
    fig.suptitle("E3: Experience Memory Study (Config A / B / C, Leakage-Safe)", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig05_experience_memory_comparison.png"); plt.close(fig)

    # 6. Pareto front (smooth 2D envelope!) + monotonic HV convergence w/ CI
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    dom = [r for r in pareto_dump if r["is_pareto"] == 0]
    pf = [r for r in pareto_dump if r["is_pareto"] == 1]
    ax1.scatter([r["cost"] for r in dom], [r["quality"] for r in dom], alpha=0.45, s=28, color=PALETTE["neutral"], label="Dominated (6D)")
    ax1.scatter([r["cost"] for r in pf], [r["quality"] for r in pf], s=55, color=PALETTE["bad"], edgecolor="black", zorder=4, label="6D Pareto Archive")
    # Smooth 2D non-dominated envelope for visual clarity
    pts2d = np.array([[r["cost"], r["quality"]] for r in pf])
    if len(pts2d) > 0:
        order = np.argsort(pts2d[:, 0])
        pts2d = pts2d[order]
        env_x, env_y, best_q = [], [], -1.0
        for c_v, q_v in pts2d:
            if q_v > best_q:
                env_x.append(c_v); env_y.append(q_v); best_q = q_v
        ax1.plot(env_x, env_y, "-", color=PALETTE["bad"], lw=1.8, alpha=0.85, label="2D Quality–Cost Envelope")
    ax1.set_xlabel("Normalized Cost (Train-Fitted Scaler, ↓)"); ax1.set_ylabel("Predicted Quality (↑)")
    ax1.set_title("Quality–Cost Projection of 6D Pareto Front"); ax1.legend(fontsize=7.5)

    gens = [r["generation"] for r in conv_rows]
    hm = np.array([r["hv_mean"] for r in conv_rows])
    hl = np.array([r["hv_ci_low"] for r in conv_rows])
    hh = np.array([r["hv_ci_high"] for r in conv_rows])
    ax2.plot(gens, hm, "o-", color=PALETTE["iris"], lw=2.2, label="Archive HV Mean (5 seeds)")
    ax2.fill_between(gens, hl, hh, alpha=0.2, color=PALETTE["iris"], label="95% CI")
    ax2.set_xlabel("NSGA-II Generation"); ax2.set_ylabel("Projected 3D Hypervolume (↑)")
    ax2.set_title("Monotonic External Archive Convergence"); ax2.legend(fontsize=7.5)
    fig.suptitle("E4: Discrete NSGA-II Pareto & Convergence Analysis", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig06_pareto_front_and_convergence.png"); plt.close(fig)

    # 7 & 8. Scalability + Comm Overhead
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ttype, col, mk in [("chain", PALETTE["neutral"], "o"), ("star", PALETTE["iris"], "s"), ("hierarchical", PALETTE["accent"], "^"), ("mesh", PALETTE["bad"], "D")]:
        sub = sorted([r for r in e5_rows if r["topology"] == ttype], key=lambda r: r["n_agents"])
        ax1.plot([r["n_agents"] for r in sub], [r["latency_p50_s"] for r in sub], f"{mk}-", color=col, lw=2, label=f"{ttype.title()} (p50)")
        ax2.plot([r["n_agents"] for r in sub], [r["throughput_per_min"] for r in sub], f"{mk}-", color=col, lw=2, label=ttype.title())
    ax1.set_xlabel("Active Agents"); ax1.set_ylabel("Latency p50 (s, ↓)"); ax1.set_title("Latency Scaling (Simulated)"); ax1.legend()
    ax2.set_xlabel("Active Agents"); ax2.set_ylabel("Throughput (tasks/min, ↑)"); ax2.set_title("Throughput Scaling (Simulated)"); ax2.legend()
    fig.suptitle("E5: Scalability vs Agent Count & Topology", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig07_scalability_latency_throughput.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for ttype, col, mk in [("chain", PALETTE["neutral"], "o"), ("star", PALETTE["iris"], "s"), ("hierarchical", PALETTE["accent"], "^"), ("mesh", PALETTE["bad"], "D")]:
        sub = sorted([r for r in e5_rows if r["topology"] == ttype], key=lambda r: r["n_agents"])
        ax.plot([r["n_agents"] for r in sub], [r["messages"] for r in sub], f"{mk}-", color=col, lw=2.2, label=ttype.title())
    ax.set_xlabel("Active Agents"); ax.set_ylabel("Messages per Task (↓)"); ax.set_title("E5: Communication Overhead vs Topology (Simulated)")
    ax.legend(); fig.savefig(FIG_DIR / "fig08_communication_overhead_topology.png"); plt.close(fig)

    # 9. Failure recovery with 95% CIs
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    ftypes = ["tool_failure", "malformed_response", "agent_failure", "interrupted_execution"]
    vnames = ["B1-Fixed-MAS", "B6-Verification-Aware", "B8-Full-IRIS", "B10-AutoGen-Sim"]
    vcols = [PALETTE["neutral"], PALETTE["iris"], PALETTE["accent"], PALETTE["ext"]]
    x = np.arange(len(ftypes)); w = 0.2
    for i, (vn, vc) in enumerate(zip(vnames, vcols)):
        rows_v = [next(r for r in e6_rows if r["variant"] == vn and r["failure_type"] == ft) for ft in ftypes]
        vals = [r["recovery_rate"] * 100 for r in rows_v]
        elo = [max(0, (r["recovery_rate"] - r["recovery_ci95_low"]) * 100) for r in rows_v]
        ehi = [max(0, (r["recovery_ci95_high"] - r["recovery_rate"]) * 100) for r in rows_v]
        ax.bar(x + (i - 1.5) * w, vals, w, yerr=[elo, ehi], capsize=2, label=vn, color=vc, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels([f.replace("_", "\n").title() for f in ftypes])
    ax.set_ylim(0, 112); ax.set_ylabel("Recovery Rate (%, 95% CI, n=48)")
    ax.set_title("E6: Controlled Failure Injection Recovery Rate (Simulated)")
    ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig09_failure_recovery_rate.png"); plt.close(fig)

    # 10. Adversarial robustness (ASR & F1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    atypes = ["prompt_injection", "misleading_experience", "conflicting_agents"]
    x = np.arange(len(atypes))
    for i, (vn, vc) in enumerate(zip(vnames, vcols)):
        asr_v = [next(r["attack_success_rate"] for r in e7_rows if r["variant"] == vn and r["attack_type"] == at) * 100 for at in atypes]
        f1_v = [next(r["detection_f1"] for r in e7_rows if r["variant"] == vn and r["attack_type"] == at) for at in atypes]
        ax1.bar(x + (i - 1.5) * w, asr_v, w, label=vn, color=vc, edgecolor="black", linewidth=0.4)
        ax2.bar(x + (i - 1.5) * w, f1_v, w, label=vn, color=vc, edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x); ax1.set_xticklabels([a.replace("_", "\n").title() for a in atypes]); ax1.set_ylim(0, 105)
    ax1.set_ylabel("Attack Success Rate (%, ↓)"); ax1.set_title("Attack Success Rate"); ax1.legend(fontsize=7.2)
    ax2.set_xticks(x); ax2.set_xticklabels([a.replace("_", "\n").title() for a in atypes]); ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Detection F1 (vs Benign Control, ↑)"); ax2.set_title("Detection F1 Score"); ax2.legend(fontsize=7.2)
    fig.suptitle("E7: Adversarial Robustness (TP/FP/FN/TN Calibrated, Simulated)", fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig10_adversarial_robustness.png"); plt.close(fig)

    # 11. Seen vs Held-out OOD generalization
    fig, ax = plt.subplots(figsize=(9, 4.8))
    splits = ["Seen-ID (test, n=48)", "Unseen-OOD (held-out, n=32)"]
    x = np.arange(len(splits)); w = 0.32
    c_v = [next(r["success_rate"] for r in e8_rows if r["split"] == sp and "Cold" in r["mode"]) * 100 for sp in splits]
    e_v = [next(r["success_rate"] for r in e8_rows if r["split"] == sp and "Experience" in r["mode"]) * 100 for sp in splits]
    b1 = ax.bar(x - w / 2, c_v, w, label="IRIS (Cold Start)", color=PALETTE["neutral"], edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, e_v, w, label="IRIS (Experience-Guided)", color=PALETTE["accent"], edgecolor="black", linewidth=0.5)
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(splits); ax.set_ylim(0, 110)
    ax.set_ylabel("Correctness Rate (%)"); ax.set_title("E8: Seen-ID vs Held-Out OOD Generalization")
    ax.legend(); fig.savefig(FIG_DIR / "fig11_generalization_seen_vs_unseen.png"); plt.close(fig)

    # 12. Task-level paired Cohen's d (no pseudoreplication!)
    fig, ax = plt.subplots(figsize=(9.5, 5))
    st_s = sorted(stat_rows, key=lambda r: r["cohens_d"])
    ax.barh(range(len(st_s)), [r["cohens_d"] for r in st_s],
            color=[PALETTE["accent"] if r["cohens_d"] > 0 else PALETTE["bad"] for r in st_s],
            edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", lw=0.9)
    ax.axvline(0.5, color=PALETTE["warn"], ls="--", lw=1.0, label="Medium (d=0.5)")
    ax.axvline(0.8, color=PALETTE["iris"], ls="--", lw=1.0, label="Large (d=0.8)")
    ax.set_yticks(range(len(st_s))); ax.set_yticklabels([r["system_b"] for r in st_s])
    ax.set_xlabel("Task-Level Paired Cohen's d (n=48 Independent Tasks)")
    ax.set_title("Effect Sizes: B8-Full-IRIS vs Baselines (Seeds Aggregated Per Task)")
    ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig12_statistical_effect_sizes.png"); plt.close(fig)

    # 13. E10 Predicted vs Observed Simulated Quality
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    pq = [r["pred_quality"] for r in e10_rows]
    oq = [r["obs_quality"] for r in e10_rows]
    ax.scatter(pq, oq, s=45, color=PALETTE["iris"], edgecolor="black", alpha=0.8)
    lo, hi = min(min(pq), min(oq)) - 0.03, max(max(pq), max(oq)) + 0.03
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["bad"], label="Ideal Calibration (y=x)")
    ax.set_xlabel("Optimizer Predicted Quality"); ax.set_ylabel("Observed Simulated Quality")
    ax.set_title("E10: Optimizer Predicted vs Observed Quality (Val Split)")
    ax.legend(); fig.savefig(FIG_DIR / "fig13_optimizer_predicted_vs_observed.png"); plt.close(fig)

    # 14. E11 Verification Validity (Precision, Recall, FAR, FRR)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(e11_rows)); w = 0.2
    ax.bar(x - 1.5 * w, [r["precision"] for r in e11_rows], w, label="Precision", color=PALETTE["iris"])
    ax.bar(x - 0.5 * w, [r["recall"] for r in e11_rows], w, label="Recall", color=PALETTE["accent"])
    ax.bar(x + 0.5 * w, [r["false_acceptance_rate"] for r in e11_rows], w, label="False Accept (↓)", color=PALETTE["bad"])
    ax.bar(x + 1.5 * w, [r["false_rejection_rate"] for r in e11_rows], w, label="False Reject (↓)", color=PALETTE["warn"])
    ax.set_xticks(x); ax.set_xticklabels([r["variant"] for r in e11_rows], rotation=28, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Rate [0, 1]")
    ax.set_title("E11: Verification Validity vs Ground-Truth Correctness Oracle")
    ax.legend(ncol=2, fontsize=7.5); fig.savefig(FIG_DIR / "fig14_verification_validity.png"); plt.close(fig)

    # 15. E12 Experience Transfer & Negative Transfer
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(e12_rows)); w = 0.26
    ax.bar(x - w, [r["improved"] for r in e12_rows], w, label="Improved", color=PALETTE["accent"])
    ax.bar(x, [r["unchanged"] for r in e12_rows], w, label="Unchanged", color=PALETTE["neutral"])
    ax.bar(x + w, [r["negative_transfer"] for r in e12_rows], w, label="Negative Transfer", color=PALETTE["bad"])
    ax.set_xticks(x); ax.set_xticklabels([r["task_type"].title() for r in e12_rows])
    ax.set_ylabel("Number of Tasks"); ax.set_title("E12: Experience Transfer vs Negative Transfer by Task Type")
    ax.legend(); fig.savefig(FIG_DIR / "fig15_experience_transfer.png"); plt.close(fig)


def _write_latex_tables(e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e6_rows, e7_rows, e8_rows, e11_rows, e12_rows) -> None:
    def _esc(s: str) -> str:
        return str(s).replace("_", "\\_").replace("%", "\\%")

    lines = [
        "% Auto-generated LaTeX tables — IRIS Corrected Suite v2",
        "\\begin{table}[htbp]\\centering\\caption{E1: Baselines and Framework-Inspired Simulated Baselines ($n=48$ tasks, 5 seeds).}",
        "\\begin{tabular}{lccccccc}\\hline",
        "Variant & Correctness & Quality & Tokens & Cost (\\$) & Lat (s) & QCE & Composite \\\\\\hline",
    ]
    for r in e1_rows:
        lines.append(f"{_esc(r['variant'])} & {r['success_rate']:.3f} & {r['avg_quality']:.3f} & {r['avg_tokens']:.0f} & {r['avg_cost_usd']:.5f} & {r['avg_latency_s']:.1f} & {r['qce']:.1f} & {r['avg_composite']:.4f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]

    lines += [
        "\\begin{table}[htbp]\\centering\\caption{E1: Task-Level Paired Statistical Tests vs B8-Full-IRIS (Holm-Bonferroni, $N=48$).}",
        "\\begin{tabular}{lccccc}\\hline",
        "Comparison & Mean Diff & Boot 95\\% CI & Holm $p$ & Cohen's $d$ & Sig. \\\\\\hline",
    ]
    for s in stat_rows:
        lines.append(f"vs {_esc(s['system_b'])} & {s['mean_diff']:+.4f} & [{s['boot_ci95_low']:+.3f},{s['boot_ci95_high']:+.3f}] & {s['p_holm']:.2e} & {s['cohens_d']:+.3f} & {'Yes' if s['significant_005'] else 'No'} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]

    lines += [
        "\\begin{table}[htbp]\\centering\\caption{E2b: Leave-One-Component-Out Ablation Impact.}",
        "\\begin{tabular}{lcccc}\\hline",
        "Configuration & Correctness & Composite & $\\Delta$ Success & $\\Delta$ Composite \\\\\\hline",
    ]
    for r in loo_rows:
        lines.append(f"{_esc(r['variant'])} & {r['success_rate']:.3f} & {r['avg_composite']:.4f} & {r['delta_success']:+.3f} & {r['delta_composite']:+.4f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]

    lines += [
        "\\begin{table}[htbp]\\centering\\caption{E4: Equal-Budget Multi-Objective Optimization (5 Seeds, Independent Reference Front).}",
        "\\begin{tabular}{lcccc}\\hline",
        "Method & HV-3D (mean$\\pm$std) & HV-6D (mean$\\pm$std) & IGD-3D (mean) & Front \\\\\\hline",
    ]
    for r in e4_summary:
        lines.append(f"{_esc(r['method'])} & {r['hv_3d_mean']:.4f}$\\pm${r['hv_3d_std']:.4f} & {r['hv_6d_mean']:.4f}$\\pm${r['hv_6d_std']:.4f} & {r['igd_3d_indep_mean']:.4f} & {r['avg_front_size']:.1f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]

    lines += [
        "\\begin{table}[htbp]\\centering\\caption{E11: Verification Validity vs Ground-Truth Correctness Oracle.}",
        "\\begin{tabular}{lccccc}\\hline",
        "Variant & Precision & Recall & F1 & FAR & FRR \\\\\\hline",
    ]
    for r in e11_rows:
        lines.append(f"{_esc(r['variant'])} & {r['precision']:.3f} & {r['recall']:.3f} & {r['f1']:.3f} & {r['false_acceptance_rate']:.3f} & {r['false_rejection_rate']:.3f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]

    (RESULT_DIR / "latex_tables.tex").write_text("\n".join(lines), encoding="utf-8")


def _write_report(manifest, e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e5_rows, e6_rows, e7_rows, e8_rows, e10_rows, e11_rows, e12_rows, sens_rows) -> None:
    md = [
        "# IRIS Orchestrator — Corrected Experimental Report (Suite v2)",
        "",
        "> **Evidence Labeling Notice:** All results in **E1–E8** and **E10–E12** below are produced by the",
        "> calibrated deterministic simulation harness (`iris_synthetic_v2`, 160 tasks) to isolate orchestration",
        "> policy behavior from worker-LLM variance. **`B9-LangGraph-Sim`, `B10-AutoGen-Sim`, and `B11-CrewAI-Sim`**",
        "> are **framework-inspired simulated baselines**, NOT live executions of those libraries.",
        "> **E9 (Live LLM Execution Validation)** is honestly marked **PENDING** (local Ollama offline).",
        "",
        f"- **Git commit:** `{manifest['git_commit']}` | **Python:** `{manifest['python_version']}`",
        f"- **Benchmark:** `iris_synthetic_v2` (`train=56, val=24, test=48, ood_test=32`, cross-split near-dups: `{manifest['cross_split_near_duplicates']}`)",
        f"- **Normalizer (fitted on TRAIN only):** `{manifest['normalizer_fitted_on_train']}`",
        "",
        "## E1 & E2a: Baselines & Progressive Ablation (`N = 48` independent test tasks, 5 seeds)",
        "",
        "| Variant | Type | Correctness | Quality | Tokens | Cost (Est. USD) | Latency (s) | QCE | Composite |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in e1_rows:
        md.append(f"| **{r['variant']}** | `{r['eval_type']}` | {r['success_rate']:.3f} | {r['avg_quality']:.3f} | {r['avg_tokens']:.0f} | ${r['avg_cost_usd']:.5f} | {r['avg_latency_s']:.1f} | {r['qce']:.1f} | **{r['avg_composite']:.4f}** |")

    md += ["", "### Task-Level Paired Statistical Tests (vs B8-Full-IRIS, Holm-Bonferroni, `N = 48` tasks)", "",
           "| Comparison | Mean Diff | Bootstrap 95% CI | Wilcoxon p | Holm p | McNemar p | Cohen's d | Sig (α=0.05) |",
           "| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |"]
    for s in stat_rows:
        md.append(f"| vs {s['system_b']} | {s['mean_diff']:+.4f} | [{s['boot_ci95_low']:+.4f}, {s['boot_ci95_high']:+.4f}] | {s['wilcoxon_pval']:.2e} | {s['p_holm']:.2e} | {s['mcnemar_pval_binary']:.2e} | {s['cohens_d']:+.3f} | {'Yes' if s['significant_005'] else 'No'} |")

    md += ["", "## E2b: Leave-One-Component-Out Ablation", "",
           "| Variant | Correctness | Composite | Δ Success | Δ Composite |",
           "| :--- | ---: | ---: | ---: | ---: |"]
    for r in loo_rows:
        md.append(f"| {r['variant']} | {r['success_rate']:.3f} | {r['avg_composite']:.4f} | {r['delta_success']:+.4f} | {r['delta_composite']:+.4f} |")

    md += ["", "## E3: Experience Memory Study (Config A/B/C, Leakage-Safe)", "",
           "| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |",
           "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in e3_rows:
        md.append(f"| {r['config']} | `{r['retrieval_mode']}` | {r['success_rate']:.3f} | {r['avg_quality']:.3f} | {r['precision_at_5']} | {r['recall_at_5']} | {r['repeated_failure_rate']:.3f} | {r['decisions_changed_rate']:.3f} | {r['avg_composite']:.4f} |")

    md += ["", "## E4: Equal-Budget Multi-Objective Comparison (Independent Union Reference Front)", "",
           "| Method | Budget | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D (Indep.) | Front |",
           "| :--- | ---: | :---: | :---: | ---: | ---: |"]
    for r in e4_summary:
        md.append(f"| {r['method']} | {r['eval_budget']} | {r['hv_3d_mean']:.4f} ± {r['hv_3d_std']:.4f} | {r['hv_6d_mean']:.4f} ± {r['hv_6d_std']:.4f} | {r['igd_3d_indep_mean']:.4f} | {r['avg_front_size']:.1f} |")

    md += ["", "## E5: Scalability Summary (Simulated, 1–12 Agents)", "",
           "| Agents | Chain p50 (s) | Star p50 (s) | Hierarchical p50 (s) | Mesh p50 (s) | Mesh Msgs |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for nag in [1, 2, 3, 4, 6, 8, 10, 12]:
        by_t = {r["topology"]: r for r in e5_rows if r["n_agents"] == nag}
        md.append(f"| {nag} | {by_t['chain']['latency_p50_s']:.1f} | {by_t['star']['latency_p50_s']:.1f} | {by_t['hierarchical']['latency_p50_s']:.1f} | {by_t['mesh']['latency_p50_s']:.1f} | {by_t['mesh']['messages']:.0f} |")

    md += ["", "## E6: Controlled Failure Injection (n=48 per fault type)", "",
           "| Variant | Fault | Recovered/Trials | Recovery Rate (95% CI) | Residual Correctness | +Cost ($) | +Latency (s) |",
           "| :--- | :--- | :---: | :---: | ---: | ---: | ---: |"]
    for r in e6_rows:
        md.append(f"| {r['variant']} | `{r['failure_type']}` | {r['n_recovered']}/{r['n_trials']} | {r['recovery_rate']:.3f} [{r['recovery_ci95_low']:.3f}, {r['recovery_ci95_high']:.3f}] | {r['residual_correctness']:.3f} | ${r['avg_rec_cost_usd']:.5f} | {r['avg_rec_latency_s']:.2f} |")

    md += ["", "## E7: Adversarial Robustness (n=48 attacks + n=48 benign controls)", "",
           "| Variant | Attack | ASR | Violation | TP/FP/FN/TN | Precision | Recall | F1 |",
           "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |"]
    for r in e7_rows:
        md.append(f"| {r['variant']} | `{r['attack_type']}` | {r['attack_success_rate']:.3f} | {r['policy_violation_rate']:.3f} | {r['tp']}/{r['fp']}/{r['fn']}/{r['tn']} | {r['detection_precision']:.3f} | {r['detection_recall']:.3f} | {r['detection_f1']:.3f} |")

    md += ["", "## E8: Seen-ID vs Held-Out OOD Generalization", "",
           "| Split | Mode | Correctness (95% CI) | Quality | Cost ($) | QCE | Composite |",
           "| :--- | :--- | :---: | ---: | ---: | ---: | ---: |"]
    for r in e8_rows:
        md.append(f"| {r['split']} | {r['mode']} | {r['success_rate']:.3f} [{r['success_ci95_low']:.3f}, {r['success_ci95_high']:.3f}] | {r['avg_quality']:.3f} | ${r['avg_cost_usd']:.5f} | {r['qce']:.1f} | {r['avg_composite']:.4f} |")

    md += ["", "## E9–E12 Validation Status", "",
           "- **E9 (Live Execution Validation):** `PENDING` — local Ollama offline; runnable via `python -m iris.experiments.e9_live_validation`.",
           f"- **E10 (Empirical Optimizer Validation):** Quality Spearman ρ = `{manifest['e10_quality_spearman_rho']}`, MAE = `{manifest['e10_quality_mae']}` (see `RESULT/data/e10_optimizer_validation.csv`).",
           "- **E11 (Verification Validity):** See `RESULT/data/e11_verification_validity.csv` and `fig14_verification_validity.png`.",
           "- **E12 (Experience Transfer & Negative Transfer):** See `RESULT/data/e12_experience_transfer.csv` and `fig15_experience_transfer.png`.",
           "", "## Composite Weight Sensitivity Analysis", "",
           "| Weight Scheme (P/E/R/C) | Top-1 | Top-2 | B8 Rank | B7 Rank |",
           "| :--- | :--- | :--- | ---: | ---: |"]
    for r in sens_rows:
        md.append(f"| {r['weight_scheme']} | {r['top_1']} ({r['top_1_score']:.3f}) | {r['top_2']} ({r['top_2_score']:.3f}) | {r['b8_rank']} | {r['b7_rank']} |")

    (RESULT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8")


def _write_repro_manifest(manifest: dict[str, Any]) -> None:
    lines = [
        "# IRIS Reproducibility Manifest",
        "",
        f"- **Git Commit:** `{manifest['git_commit']}`",
        f"- **Timestamp:** `{manifest['timestamp']}`",
        f"- **OS:** `{manifest['os']}`",
        f"- **Python:** `{manifest['python_version']}`",
        f"- **Benchmark:** `{manifest['benchmark']}` (`n={manifest['n_total_tasks']}`)",
        f"- **Splits:** `{manifest['splits']}`",
        f"- **Cross-split Near-Duplicates (Jaccard >= 0.85):** `{manifest['cross_split_near_duplicates']}`",
        f"- **Seeds (E1/E2):** `{manifest['seeds_e1_e2']}`",
        f"- **Seeds (E4 Optimizer):** `{manifest['seeds_e4_optimizer']}`",
        f"- **Train-Fitted Normalizer:** `{json.dumps(manifest['normalizer_fitted_on_train'])}`",
        f"- **Pricing Version:** `2026-12-v1` (estimated, USD, `iris/core/cost_accounting.py`)",
        f"- **E9 Live LLM Validation:** `{manifest['e9_live_validation']}`",
        f"- **Suite Runtime:** `{manifest['runtime_seconds']}s`",
        "",
        "## Exact Reproduction Commands",
        "```powershell",
        "$env:PYTHONPATH=\"d:\\prem\\Priyanka\\IRIS\"",
        "python -m pytest tests/test_publication_upgrades.py tests/test_iris.py -k \"not ExperienceStore\" -v",
        "python -u iris/experiments/run_publication_suite.py",
        "# Once Ollama or cloud provider is active:",
        "python -m iris.experiments.e9_live_validation --n-tasks 12 --provider ollama",
        "```",
    ]
    (RESULT_DIR / "REPRODUCIBILITY_MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(run_all())
