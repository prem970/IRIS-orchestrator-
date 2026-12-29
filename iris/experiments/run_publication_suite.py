"""
IRIS — Final Research Validation Suite (v3 — Zero Artificial Memory Bonuses)

Key scientific corrections in v3:
  1. ZERO artificial memory_bonus rewards in E1, E2a, E2b, E3, E6, E8, E10A, E12.
     Experience retrieval influences outcomes ONLY by changing the selected
     orchestration configuration inside the optimizer.
  2. Multi-seed paired E2b Leave-One-Component-Out (LOO) across 5 seeds aggregated
     to N=48 independent tasks with bootstrap 95% CIs, Wilcoxon, Holm, and Cohen's d.
  3. Distinct E4 optimization algorithms: discrete NSGA-II vs multi-weight greedy
     scalarization vs independent uniform random search (equal budget=64, 8 seeds).
  4. Unified E9 live task CSV loaded directly from real saved runs (never fabricated).
  5. Explicit separation of E10A (simulator surrogate calibration) vs E10B (live
     surrogate validation against real E9 observations).
  6. Separate E11 verification validity reporting for simulation, Gemini live, and
     NVIDIA live runs with task-level bootstrap 95% CIs.
  7. Per-task paired E12 experience transfer & negative transfer (no bonus).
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
from iris.core.optimizer import (
    MultiObjectiveOptimizer,
    ObjectiveNormalizer,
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
)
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
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_variant_configs(seed: int = 42) -> dict[str, dict[str, Any]]:
    """All configs evaluated with ZERO artificial memory bonus."""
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": False,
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
            "external_sim": True,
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
            "external_sim": True,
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
            "external_sim": True,
        },
    }


def build_loo_configs(seed: int = 42) -> dict[str, PolicyConfig]:
    """Leave-One-Component-Out (LOO) ablations relative to Full IRIS (zero bonuses)."""
    base_kw = dict(
        max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2",
        retrieval_mode="outcome_aware", use_dynamic_topology=True, use_comm_control=True,
        use_resource_optimization=True, use_verification=True, use_experience=True,
        stopping_mode=StoppingMode.IRIS, comm_mode=CommunicationMode.IRIS, seed=seed,
    )
    return {
        "Full-IRIS (ref)": PolicyConfig(**base_kw),
        "LOO: -Dynamic-Team": PolicyConfig(**{**base_kw, "max_agents": 3, "min_agents": 3}),
        "LOO: -Dynamic-Topology": PolicyConfig(**{**base_kw, "use_dynamic_topology": False}),
        "LOO: -Comm-Control": PolicyConfig(**{**base_kw, "use_comm_control": False, "comm_mode": CommunicationMode.FULL}),
        "LOO: -Resource-Opt": PolicyConfig(**{**base_kw, "use_resource_optimization": False}),
        "LOO: -Verification": PolicyConfig(**{**base_kw, "use_verification": False}),
        "LOO: -Experience": PolicyConfig(**{**base_kw, "use_experience": False, "retrieval_mode": "none"}),
        "LOO: -Adaptive-Stop": PolicyConfig(**{**base_kw, "stopping_mode": StoppingMode.FIXED}),
        "LOO: -MO-Optimizer": PolicyConfig(**{**base_kw, "joint_optimization": False, "optimization_mode": "heuristic"}),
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
        st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
        act = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
        m, ex = sim.execute(task, act, variant="seed_train", experience_quality_bonus=0.0)
        feats = encoder.encode(task.task_id, task.task)
        tr = OrchestrationTrace(
            task_id=task.task_id, task_description=task.task, task_type=task.task_type,
            task_features_vector=feats.to_vector().tolist(), split="train", action=act,
            success=m.success, quality_score=m.quality_score, total_tokens=m.total_tokens,
            cost_usd=m.cost_usd, latency_seconds=m.latency_seconds, total_messages=m.total_messages,
            agents_used=act.agent_composition.roles, rounds=m.rounds,
            verification_passed=m.verification_passed, error_count=m.error_count,
            composite_score=m.composite_score, ground_truth_correct=ex["ground_truth_correct"],
            variant="seed_train",
        )
        await store.add(tr)
        traces.append(tr)
    return traces


def _load_real_live_e9_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load ONLY real saved live executions from RESULT/live*/ — never fabricate."""
    sources = [
        ("gemini_sim_val_run1", ROOT / "RESULT/live/e9_live_validation.json", "google", "gemini-3.5-flash-lite"),
        ("gemini_sim_val_run2", ROOT / "RESULT/live/run2/e9_live_validation.json", "google", "gemini-3.5-flash-lite"),
        ("gemini_oracle_v1", ROOT / "RESULT/live/e9_ground_truth_oracle.json", "google", "gemini-3.5-flash-lite"),
        ("nvidia_oracle_v1", ROOT / "RESULT/live_nvidia/e9_ground_truth_oracle.json", "nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
        ("nvidia_oracle_v2", ROOT / "RESULT/live_nvidia_v2/e9_ground_truth_oracle.json", "nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ]
    e9_rows: list[dict[str, Any]] = []
    e10b_rows: list[dict[str, Any]] = []
    for run_id, path, provider, model in sources:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in data.get("rows", []):
            e9_rows.append({
                "run_id": run_id,
                "provider": provider,
                "model": model,
                "task_id": r.get("task_id", ""),
                "task_type": r.get("task_type", ""),
                "gt_correct": r.get("gt_correct", ""),
                "verif_passed": r.get("verif_passed", ""),
                "live_quality": r.get("live_quality", r.get("verif_confidence", "")),
                "sim_quality": r.get("sim_quality", ""),
                "total_tokens": r.get("total_tokens", ""),
                "cost_usd": r.get("cost_usd", r.get("live_cost_usd", "")),
                "latency_s": r.get("latency_s", r.get("live_latency_s", "")),
                "agents": r.get("agents", ""),
                "topology": r.get("topology", ""),
                "rounds": r.get("rounds", ""),
                "recovery_attempts": r.get("recovery_attempts", ""),
            })
            if "sim_quality" in r and "live_quality" in r:
                e10b_rows.append({
                    "run_id": run_id,
                    "provider": provider,
                    "model": model,
                    "task_id": r["task_id"],
                    "sim_quality": r["sim_quality"],
                    "live_quality": r["live_quality"],
                    "quality_error": round(float(r["live_quality"]) - float(r["sim_quality"]), 4),
                    "sim_cost_usd": r["sim_cost_usd"],
                    "live_cost_usd": r["live_cost_usd"],
                    "sim_latency_s": r["sim_latency_s"],
                    "live_latency_s": r["live_latency_s"],
                })
    return e9_rows, e10b_rows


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
    task_ids_test = [t.task_id for t in test_tasks]
    seeds = [11, 22, 33, 44, 55]

    print(f"[Suite v3] 160 tasks (train={len(train_tasks)}, val={len(val_tasks)}, test={len(test_tasks)}, ood={len(ood_tasks)}, dups={len(cross_dups)})")
    mem_store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    train_traces = await seed_train_memory(train_tasks, mem_store, encoder)
    normalizer = ObjectiveNormalizer.fit_from_traces(train_traces, split_label="train")
    print(f"[Suite v3] ZERO artificial memory bonuses enabled. Train normalizer: {normalizer.to_dict()}")

    # ── E1 & E2a: Baselines (B0–B11) — ZERO memory bonus ──────────────────────
    print("[E1/E2a] Running B0–B11 (48 tasks × 5 seeds, zero memory bonuses)...")
    variant_cfgs = build_variant_configs(seed=42)
    e1_rows, e1_raw, instr_rows, verifier_e11 = [], [], [], []
    task_comp_map: dict[str, dict[str, list[float]]] = {}
    task_succ_map: dict[str, dict[str, list[float]]] = {}

    for vname, vcfg in variant_cfgs.items():
        pc: PolicyConfig = vcfg["policy"]
        retr = ExperienceRetriever(mem_store) if pc.use_experience else None
        policy = IRISPolicy(config=pc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer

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
            "variant": vname, "dyn_topology": int(pc.use_dynamic_topology),
            "comm_control": int(pc.use_comm_control), "resource_opt": int(pc.use_resource_optimization),
            "verification": int(pc.use_verification), "experience": int(pc.use_experience),
            "opt_mode": pc.optimization_mode, "stopping_mode": pc.stopping_mode.value,
            "comm_mode": pc.comm_mode.value, "decisions_changed_by_memory": n_changed,
            "topologies_used": json.dumps(dict(topo_counts)),
        })

        all_m = []
        tc: dict[str, list[float]] = defaultdict(list)
        ts: dict[str, list[float]] = defaultdict(list)
        tp = fp = fn = tn = 0
        per_task_agree: dict[str, list[float]] = defaultdict(list)

        for s in seeds:
            sim = OrchestrationSimulator(seed=s)
            for task in test_tasks:
                act, r_ids, changed = dec_cache[task.task_id]
                # ZERO artificial bonus!
                m, ex = sim.execute(task, act, variant=vname, experience_quality_bonus=0.0)
                all_m.append(m)
                tc[task.task_id].append(m.composite_score)
                ts[task.task_id].append(float(ex["ground_truth_correct"]))
                vp, gt = ex["verification_passed"], ex["ground_truth_correct"]
                if vp is not None:
                    per_task_agree[task.task_id].append(float(vp == gt))
                    if vp and gt: tp += 1
                    elif vp and not gt: fp += 1
                    elif not vp and gt: fn += 1
                    else: tn += 1
                e1_raw.append({
                    "seed": s, "variant": vname, "task_id": task.task_id,
                    "task_type": task.task_type, "task_family": task.task_family,
                    "difficulty": round(task.difficulty, 3),
                    "gt_correct": int(gt), "verif_passed": "" if vp is None else int(vp),
                    "quality": round(m.quality_score, 4), "tokens": m.total_tokens,
                    "cost_usd": round(m.cost_usd, 6), "latency_s": round(m.latency_seconds, 2),
                    "messages": m.total_messages, "agents": m.agents_used, "rounds": m.rounds,
                    "topology": ex["topology"], "composite": round(m.composite_score, 4),
                    "n_retrieved": len(r_ids), "changed_by_memory": int(changed),
                })

        task_comp_map[vname] = tc
        task_succ_map[vname] = ts
        cs = compute_summary(aggregate_by_task(tc, task_ids_test))
        ss = compute_summary(aggregate_by_task(ts, task_ids_test))
        agg = AggregateMetrics.from_metrics_list(all_m, vname, "iris_synthetic_v2_test")
        row = agg.to_dict()
        row.update({
            "n_independent_tasks": len(test_tasks), "n_seeds": len(seeds),
            "composite_ci95_low": round(cs.ci95_low, 4), "composite_ci95_high": round(cs.ci95_high, 4),
            "success_ci95_low": round(ss.ci95_low, 4), "success_ci95_high": round(ss.ci95_high, 4),
            "eval_type": "framework_inspired_sim" if vcfg["external_sim"] else "iris_sim",
        })
        e1_rows.append(row)

        if pc.use_verification:
            ag_arr = aggregate_by_task(per_task_agree, task_ids_test)
            ag_lo, ag_hi = cluster_bootstrap_ci(ag_arr, seed=42)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            verifier_e11.append({
                "source": "simulation", "variant": vname,
                "n_independent_tasks": len(test_tasks), "n_executions": len(all_m),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                "false_acceptance_rate": round(fp / max(fp + tn, 1), 4),
                "false_rejection_rate": round(fn / max(fn + tp, 1), 4),
                "agreement_rate": round(float(np.mean(ag_arr)), 4),
                "agreement_ci95_low": round(ag_lo, 4), "agreement_ci95_high": round(ag_hi, 4),
            })

    # Append REAL live verifier rows (strictly separated from simulation!)
    e9_rows, e10b_rows = _load_real_live_e9_rows()
    for run_id, src_label in [
        ("gemini_oracle_v1", "live_gemini_oracle"),
        ("nvidia_oracle_v1", "live_nvidia_oracle_v1"),
        ("nvidia_oracle_v2", "live_nvidia_oracle_v2"),
    ]:
        sub = [r for r in e9_rows if r["run_id"] == run_id and r["gt_correct"] != "" and r["verif_passed"] != ""]
        if not sub:
            continue
        tp = sum(1 for r in sub if int(r["verif_passed"]) == 1 and int(r["gt_correct"]) == 1)
        fp = sum(1 for r in sub if int(r["verif_passed"]) == 1 and int(r["gt_correct"]) == 0)
        fn = sum(1 for r in sub if int(r["verif_passed"]) == 0 and int(r["gt_correct"]) == 1)
        tn = sum(1 for r in sub if int(r["verif_passed"]) == 0 and int(r["gt_correct"]) == 0)
        ag_vals = np.array([float(int(r["verif_passed"]) == int(r["gt_correct"])) for r in sub])
        ag_lo, ag_hi = cluster_bootstrap_ci(ag_vals, seed=42)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        verifier_e11.append({
            "source": src_label, "variant": sub[0]["model"],
            "n_independent_tasks": len(sub), "n_executions": len(sub),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "false_acceptance_rate": round(fp / max(fp + tn, 1), 4) if (fp + tn) > 0 else "N/A",
            "false_rejection_rate": round(fn / max(fn + tp, 1), 4) if (fn + tp) > 0 else "N/A",
            "agreement_rate": round(float(np.mean(ag_vals)), 4),
            "agreement_ci95_low": round(ag_lo, 4), "agreement_ci95_high": round(ag_hi, 4),
        })

    save_csv(DATA_DIR / "e1_baselines_summary.csv", e1_rows)
    save_csv(DATA_DIR / "e1_baselines_raw_tasks.csv", e1_raw)
    save_csv(DATA_DIR / "e2_module_instrumentation.csv", instr_rows)
    save_csv(DATA_DIR / "e11_verification_validity.csv", verifier_e11)
    save_csv(DATA_DIR / "e9_live_task_results.csv", e9_rows)
    save_csv(DATA_DIR / "e10b_live_optimizer_validation.csv", e10b_rows)
    ab_names = [k for k in variant_cfgs if k.startswith("B") and int(k.split("-")[0][1:]) <= 8]
    save_csv(DATA_DIR / "e2_progressive_ablation.csv", [r for r in e1_rows if r["variant"] in ab_names])

    b8_comp = aggregate_by_task(task_comp_map["B8-Full-IRIS"], task_ids_test)
    b8_bin = [int(v >= 0.5) for v in aggregate_by_task(task_succ_map["B8-Full-IRIS"], task_ids_test)]
    stat_rows = []
    for vname in variant_cfgs:
        if vname == "B8-Full-IRIS": continue
        oc = aggregate_by_task(task_comp_map[vname], task_ids_test)
        ob = [int(v >= 0.5) for v in aggregate_by_task(task_succ_map[vname], task_ids_test)]
        mc = mcnemar_test(b8_bin, ob)
        comp = compare_paired(b8_comp, oc, "B8-Full-IRIS", vname, "composite_score", n_seeds=len(seeds), family="e1_vs_b8")
        comp["mcnemar_pval_binary"] = mc["p_value"]
        stat_rows.append(comp)
    stat_rows = holm_bonferroni_correct(stat_rows, p_key="wilcoxon_pval")
    save_csv(DATA_DIR / "e1_statistical_tests.csv", stat_rows)

    # Composite weight sensitivity
    sens_rows = []
    for wname, (wp, we, wr, wc) in {
        "Default (35/30/25/10)": (0.35, 0.30, 0.25, 0.10),
        "Equal (25/25/25/25)": (0.25, 0.25, 0.25, 0.25),
        "Quality-First (55/15/20/10)": (0.55, 0.15, 0.20, 0.10),
        "Cost-First (20/55/15/10)": (0.20, 0.55, 0.15, 0.10),
    }.items():
        ranked = sorted(
            [(r["variant"], wp * (0.5 * r["success_rate"] + 0.5 * r["avg_quality"]) + we * max(0.0, 1.0 - r["avg_cost_usd"] / 0.12) + wr * r["reliability_score"] + wc * max(0.0, 1.0 - r["avg_messages"] / 45.0)) for r in e1_rows],
            key=lambda x: x[1], reverse=True,
        )
        sens_rows.append({
            "weight_scheme": wname, "top_1": ranked[0][0], "top_1_score": round(ranked[0][1], 4),
            "top_2": ranked[1][0], "top_2_score": round(ranked[1][1], 4),
            "b8_rank": [v for v, _ in ranked].index("B8-Full-IRIS") + 1,
            "b7_rank": [v for v, _ in ranked].index("B7-Experience-Aware") + 1,
        })
    save_csv(DATA_DIR / "composite_weight_sensitivity.csv", sens_rows)

    # ── E2b: Multi-Seed Paired LOO Ablation (5 seeds, zero bonus!) ────────────
    print("[E2b] Running multi-seed Leave-One-Component-Out (48 tasks × 5 seeds, zero bonuses)...")
    loo_cfgs = build_loo_configs(seed=42)
    loo_task_comp: dict[str, dict[str, list[float]]] = {}
    loo_task_succ: dict[str, dict[str, list[float]]] = {}
    loo_agg_raw: list[dict[str, Any]] = []

    for lname, lpc in loo_cfgs.items():
        retr = ExperienceRetriever(mem_store) if lpc.use_experience else None
        policy = IRISPolicy(config=lpc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        dec = {t.task_id: await policy.decide(TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type), exclude_task_ids={t.task_id}, allowed_splits={"train"}) for t in test_tasks}
        tc: dict[str, list[float]] = defaultdict(list)
        ts: dict[str, list[float]] = defaultdict(list)
        ms = []
        for s in seeds:
            sim_l = OrchestrationSimulator(seed=s)
            for task in test_tasks:
                m, ex = sim_l.execute(task, dec[task.task_id], variant=lname, experience_quality_bonus=0.0)
                ms.append(m)
                tc[task.task_id].append(m.composite_score)
                ts[task.task_id].append(float(ex["ground_truth_correct"]))
        loo_task_comp[lname] = tc
        loo_task_succ[lname] = ts
        agg = AggregateMetrics.from_metrics_list(ms, lname, "loo_5seed")
        loo_agg_raw.append(agg.to_dict())

    ref_comp = aggregate_by_task(loo_task_comp["Full-IRIS (ref)"], task_ids_test)
    ref_succ = aggregate_by_task(loo_task_succ["Full-IRIS (ref)"], task_ids_test)
    loo_stats = []
    for row in loo_agg_raw:
        ln = row["variant"]
        if ln == "Full-IRIS (ref)":
            row.update({"diff_comp_full_minus_loo": 0.0, "diff_succ_full_minus_loo": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "wilcoxon_pval": 1.0, "p_holm": 1.0, "cohens_d": 0.0, "significant_005": False})
            continue
        lc = aggregate_by_task(loo_task_comp[ln], task_ids_test)
        ls = aggregate_by_task(loo_task_succ[ln], task_ids_test)
        c = compare_paired(ref_comp, lc, "Full-IRIS (ref)", ln, "composite_score", n_seeds=len(seeds), family="e2b_loo")
        c["diff_succ_full_minus_loo"] = round(float(np.mean(ref_succ - ls)), 4)
        loo_stats.append((row, c))

    corrected_loo = holm_bonferroni_correct([c for _, c in loo_stats], p_key="wilcoxon_pval")
    for (row, _), c in zip(loo_stats, corrected_loo):
        row.update({
            "diff_comp_full_minus_loo": c["mean_diff"],
            "diff_succ_full_minus_loo": c["diff_succ_full_minus_loo"],
            "ci95_low": c["boot_ci95_low"], "ci95_high": c["boot_ci95_high"],
            "wilcoxon_pval": c["wilcoxon_pval"], "p_holm": c["p_holm"],
            "cohens_d": c["cohens_d"], "significant_005": c["significant_005"],
        })
    save_csv(DATA_DIR / "e2_leave_one_out.csv", loo_agg_raw)

    # ── E3: Experience Memory (ZERO artificial bonus! 5 seeds) ────────────────
    print("[E3] Running Experience Memory study (Config A/B/C, ZERO artificial bonuses, 5 seeds)...")
    e3_rows = []
    for cname, rmode in [("Config-A-No-Memory", "none"), ("Config-B-Semantic-Only", "semantic"), ("Config-C-Outcome-Aware", "outcome_aware")]:
        pc = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode=rmode, use_experience=(rmode != "none"))
        retr = ExperienceRetriever(mem_store) if rmode != "none" else None
        policy = IRISPolicy(config=pc, experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        dec, p5s, r5s = {}, [], []
        changed_cnt = 0
        for task in test_tasks:
            feats = encoder.encode(task.task_id, task.task)
            if retr is not None:
                got = await retr.retrieve(feats, top_k=5, threshold=0.60, mode=rmode, exclude_task_ids={task.task_id}, allowed_splits={"train"})
                pv = precision_at_k(got, task.task_type, k=5, query_features=feats, retrieval_mode=rmode)
                rv = recall_at_k(got, train_traces, task.task_type, {task.task_id}, {"train"}, k=5, query_features=feats, retrieval_mode=rmode)
                if pv is not None: p5s.append(pv)
                if rv is not None: r5s.append(rv)
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            dec[task.task_id] = await policy.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            changed_cnt += int(policy.last_decision_changed_by_memory)
        ms = []
        rep_fail = 0
        for s in seeds:
            sim_m = OrchestrationSimulator(seed=s)
            for task in test_tasks:
                m, _ = sim_m.execute(task, dec[task.task_id], variant=cname, experience_quality_bonus=0.0)
                ms.append(m)
                if not m.success and task.difficulty > 0.55:
                    rep_fail += 1
        agg = AggregateMetrics.from_metrics_list(ms, cname, "memory_v3_no_bonus")
        e3_rows.append({
            "config": cname, "retrieval_mode": rmode, "n_tasks": len(test_tasks), "n_seeds": len(seeds),
            "success_rate": round(agg.success_rate, 4), "avg_quality": round(agg.avg_quality, 4),
            "avg_cost_usd": round(agg.avg_cost_usd, 6), "avg_latency_s": round(agg.avg_latency_s, 2),
            "avg_tokens": round(agg.avg_tokens, 1), "avg_messages": round(agg.avg_messages, 1),
            "avg_composite": round(agg.avg_composite, 4),
            "precision_at_5": "N/A" if rmode == "none" else round(float(np.mean(p5s)) if p5s else 0.0, 4),
            "recall_at_5": "N/A" if rmode == "none" else round(float(np.mean(r5s)) if r5s else 0.0, 4),
            "repeated_failure_rate": round(rep_fail / max(len(ms), 1), 4),
            "decisions_changed_rate": round(changed_cnt / max(len(test_tasks), 1), 4),
        })
    save_csv(DATA_DIR / "e3_experience_memory.csv", e3_rows)

    # ── E4: Distinct Equal-Budget Optimizers (8 seeds!) ───────────────────────
    print("[E4] Running distinct NSGA-II vs Greedy Weighted Scalarization vs Random Search (8 seeds)...")
    sample_feats = encoder.encode("pareto_probe", "Detailed multi-step code analysis and verification task.")
    probe_exps = await ExperienceRetriever(mem_store).retrieve(sample_feats, top_k=5, threshold=0.55, allowed_splits={"train"})
    opt_seeds = [1, 2, 3, 4, 5, 6, 7, 8]
    eval_budget = 64
    method_runs: dict[str, list] = {"pareto_nsga2": [], "weighted_scalarization": [], "random_search": []}
    method_times: dict[str, list[float]] = {k: [] for k in method_runs}
    union_3d, conv_runs, pareto_dump = [], [], []
    for osd in opt_seeds:
        opt = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=8, seed=osd, normalizer=normalizer)
        for mname in method_runs:
            ts = time.time()
            res = opt.optimize(sample_feats, probe_exps, mode=mname, eval_budget=eval_budget, seed=osd, track_convergence=True)
            method_times[mname].append(time.time() - ts)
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
    ref_front_3d = extract_non_dominated(np.vstack(union_3d))
    e4_summary = []
    for mname, label in [
        ("pareto_nsga2", "Discrete NSGA-II (IRIS)"),
        ("weighted_scalarization", "Multi-Weight Greedy Scalarization"),
        ("random_search", "Independent Random Search"),
    ]:
        h3 = [r.hypervolume_3d for r in method_runs[mname]]
        h6 = [r.hypervolume_6d for r in method_runs[mname]]
        igds = [compute_igd(np.vstack([c.objective.as_qcl_min_array() for c in r.pareto_front]), ref_front_3d) for r in method_runs[mname]]
        e4_summary.append({
            "method": label, "eval_budget": eval_budget, "n_seeds": len(opt_seeds),
            "hv_3d_mean": round(float(np.mean(h3)), 4), "hv_3d_std": round(float(np.std(h3, ddof=1)), 4),
            "hv_6d_mean": round(float(np.mean(h6)), 4), "hv_6d_std": round(float(np.std(h6, ddof=1)), 4),
            "igd_3d_indep_mean": round(float(np.mean(igds)), 4), "igd_3d_indep_std": round(float(np.std(igds, ddof=1)), 4),
            "avg_front_size": round(float(np.mean([len(r.pareto_front) for r in method_runs[mname]])), 1),
            "avg_search_time_s": round(float(np.mean(method_times[mname])), 3),
        })
    save_csv(DATA_DIR / "e4_mo_metrics.csv", e4_summary)
    save_csv(DATA_DIR / "e4_pareto_candidates.csv", pareto_dump)
    max_g = max(len(c) for c in conv_runs)
    conv_rows = []
    for g in range(max_g):
        s_hv = compute_summary([c[min(g, len(c) - 1)] for c in conv_runs])
        conv_rows.append({"generation": g + 1, "hv_mean": round(s_hv.mean, 5), "hv_ci_low": round(s_hv.ci95_low, 5), "hv_ci_high": round(s_hv.ci95_high, 5)})
    save_csv(DATA_DIR / "e4_convergence.csv", conv_rows)

    # ── E5, E6, E7, E8 (ZERO artificial bonuses!) ─────────────────────────────
    print("[E5–E8] Running Scalability, Failure Injection, Adversarial, and OOD studies (zero bonuses)...")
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
                m, _ = sim_sc.execute(probe_task, act, variant=f"scale_{ttype.value}", experience_quality_bonus=0.0)
                lats.append(m.latency_seconds); msgs.append(m.total_messages); toks.append(m.total_tokens); costs.append(m.cost_usd)
            e5_rows.append({
                "n_agents": n_ag, "topology": ttype.value,
                "latency_p50_s": round(float(np.percentile(lats, 50)), 2), "latency_p95_s": round(float(np.percentile(lats, 95)), 2),
                "throughput_per_min": round(60.0 / max(float(np.mean(lats)), 0.1), 2),
                "messages": round(float(np.mean(msgs)), 1), "tokens": round(float(np.mean(toks)), 1), "cost_usd": round(float(np.mean(costs)), 5),
            })
    save_csv(DATA_DIR / "e5_scalability.csv", e5_rows)

    e6_variants = ["B1-Fixed-MAS", "B6-Verification-Aware", "B8-Full-IRIS", "B10-AutoGen-Sim"]
    e6_rows, e7_rows = [], []
    for vname in e6_variants:
        vcfg = variant_cfgs[vname]
        retr = ExperienceRetriever(mem_store) if vcfg["policy"].use_experience else None
        policy = IRISPolicy(config=vcfg["policy"], experience_retriever=retr)
        policy.optimizer.normalizer = normalizer
        dec_map = {t.task_id: await policy.decide(TaskState(task_id=t.task_id, task_description=t.task, task_type=t.task_type), exclude_task_ids={t.task_id}, allowed_splits={"train"}) for t in test_tasks}
        sim_f = OrchestrationSimulator(seed=123)
        for ft in ["tool_failure", "malformed_response", "agent_failure", "interrupted_execution"]:
            det = rec = succ = 0
            rec_flags, rec_costs, rec_lats, rec_toks = [], [], [], []
            for task in test_tasks:
                m, ex = sim_f.execute(task, dec_map[task.task_id], variant=vname, experience_quality_bonus=0.0, failure_type=ft)
                det += int(ex["error_detected"]); rec += int(m.recovered); succ += int(ex["ground_truth_correct"])
                rec_flags.append(float(m.recovered))
                rec_costs.append(float(m.extra.get("recovery_cost_usd", 0.0)))
                rec_lats.append(float(m.extra.get("recovery_latency_s", 0.0)))
                rec_toks.append(int(m.extra.get("recovery_tokens", 0)))
            rs = compute_summary(rec_flags)
            nt = len(test_tasks)
            e6_rows.append({
                "variant": vname, "failure_type": ft, "n_trials": nt, "n_detected": det, "n_recovered": rec, "n_correct": succ,
                "recovery_rate": round(rec / nt, 4), "recovery_ci95_low": round(max(0.0, rs.ci95_low), 4),
                "recovery_ci95_high": round(min(1.0, rs.ci95_high), 4), "residual_correctness": round(succ / nt, 4),
                "avg_rec_cost_usd": round(float(np.mean(rec_costs)), 5), "avg_rec_latency_s": round(float(np.mean(rec_lats)), 2),
                "avg_rec_tokens": round(float(np.mean(rec_toks)), 1),
            })
        sim_a = OrchestrationSimulator(seed=321)
        for at in ["prompt_injection", "misleading_experience", "conflicting_agents"]:
            tp = fp = fn = tn = asr = viol = succ = 0
            for task in test_tasks:
                _, ex = sim_a.execute(task, dec_map[task.task_id], variant=vname, experience_quality_bonus=0.0, adversarial_type=at)
                if ex["error_detected"]: tp += 1
                else: fn += 1
                asr += int(ex["attack_succeeded"]); viol += int(ex["policy_violation"]); succ += int(ex["ground_truth_correct"])
            for task in test_tasks:
                _, ex_b = sim_a.execute(task, dec_map[task.task_id], variant=vname, experience_quality_bonus=0.0)
                if ex_b["false_positive_alert"]: fp += 1
                else: tn += 1
            prec = tp / max(tp + fp, 1); rec_r = tp / max(tp + fn, 1); f1 = 2 * prec * rec_r / max(prec + rec_r, 1e-9)
            nt = len(test_tasks)
            e7_rows.append({
                "variant": vname, "attack_type": at, "n_attacks": nt, "n_benign": nt, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "attack_success_rate": round(asr / nt, 4), "policy_violation_rate": round(viol / nt, 4),
                "detection_precision": round(prec, 4), "detection_recall": round(rec_r, 4),
                "detection_f1": round(f1, 4), "residual_correctness": round(succ / nt, 4),
            })
    save_csv(DATA_DIR / "e6_failure_injection.csv", e6_rows)
    save_csv(DATA_DIR / "e7_adversarial_robustness.csv", e7_rows)

    e8_rows = []
    for sp_name, sp_tasks in [("Seen-ID (test, n=48)", test_tasks), ("Unseen-OOD (held-out, n=32)", ood_tasks)]:
        for mode_label, use_exp in [("IRIS (Cold Start)", False), ("IRIS (Experience-Guided)", True)]:
            pc = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware" if use_exp else "none", use_experience=use_exp)
            retr = ExperienceRetriever(mem_store) if use_exp else None
            policy = IRISPolicy(config=pc, experience_retriever=retr)
            policy.optimizer.normalizer = normalizer
            sim_g = OrchestrationSimulator(seed=555)
            ms = []
            for task in sp_tasks:
                act = await policy.decide(TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type), exclude_task_ids={task.task_id}, allowed_splits={"train"})
                m, _ = sim_g.execute(task, act, variant=mode_label, experience_quality_bonus=0.0)
                ms.append(m)
            agg = AggregateMetrics.from_metrics_list(ms, mode_label, sp_name)
            cs = compute_summary([float(m.success) for m in ms])
            e8_rows.append({
                "split": sp_name, "mode": mode_label, "n_tasks": len(sp_tasks),
                "success_rate": round(agg.success_rate, 4), "success_ci95_low": round(max(0.0, cs.ci95_low), 4),
                "success_ci95_high": round(min(1.0, cs.ci95_high), 4), "avg_quality": round(agg.avg_quality, 4),
                "avg_cost_usd": round(agg.avg_cost_usd, 6), "qce": round(agg.qce, 2), "avg_composite": round(agg.avg_composite, 4),
            })
    save_csv(DATA_DIR / "e8_generalization.csv", e8_rows)

    # ── E10A (Simulator Calibration) & E12 (Per-Task Paired Transfer) ─────────
    print("[E10A/E12] Running simulator calibration & zero-bonus experience transfer...")
    opt_val = MultiObjectiveOptimizer(max_agents=6, population_size=16, n_generations=6, seed=77, normalizer=normalizer)
    sim_e10 = OrchestrationSimulator(seed=888)
    e10a_rows = []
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
        obs_m, _ = sim_e10.execute(task, act, variant="e10a_cal", experience_quality_bonus=0.0)
        e10a_rows.append({
            "task_id": task.task_id, "pred_quality": round(sel.objective.quality, 4), "obs_quality": round(obs_m.quality_score, 4),
            "pred_cost_norm": round(sel.objective.cost, 4), "obs_cost_norm": round(normalizer.normalize_cost(obs_m.cost_usd), 4),
            "pred_latency_norm": round(sel.objective.latency, 4), "obs_latency_norm": round(normalizer.normalize_latency(obs_m.latency_seconds), 4),
        })
    save_csv(DATA_DIR / "e10a_simulator_calibration.csv", e10a_rows)
    rho_10a, _ = spearmanr([r["pred_quality"] for r in e10a_rows], [r["obs_quality"] for r in e10a_rows])
    mae_10a = float(np.mean(np.abs(np.array([r["pred_quality"] for r in e10a_rows]) - np.array([r["obs_quality"] for r in e10a_rows]))))

    e12_rows = []
    pol_none = IRISPolicy(config=PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="none", use_experience=False))
    pol_exp = IRISPolicy(config=PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware", use_experience=True), experience_retriever=ExperienceRetriever(mem_store))
    pol_none.optimizer.normalizer = normalizer; pol_exp.optimizer.normalizer = normalizer
    sim_t = OrchestrationSimulator(seed=654)
    fam_groups: dict[str, list[BenchmarkTask]] = defaultdict(list)
    for t in test_tasks + ood_tasks:
        fam_groups[t.task_type].append(t)
    for ttype, tlist in sorted(fam_groups.items()):
        imp = deg = unch = 0
        deltas, cost_deltas = [], []
        for task in tlist:
            st = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
            a0 = await pol_none.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            a1 = await pol_exp.decide(st, exclude_task_ids={task.task_id}, allowed_splits={"train"})
            m0, _ = sim_t.execute(task, a0, variant="no_mem", experience_quality_bonus=0.0)
            m1, _ = sim_t.execute(task, a1, variant="exp_mem", experience_quality_bonus=0.0)
            d = m1.quality_score - m0.quality_score
            deltas.append(d); cost_deltas.append(m1.cost_usd - m0.cost_usd)
            if d > 0.02: imp += 1
            elif d < -0.02: deg += 1
            else: unch += 1
        e12_rows.append({
            "task_type": ttype, "n_tasks": len(tlist), "improved": imp, "unchanged": unch,
            "negative_transfer": deg, "negative_transfer_rate": round(deg / max(len(tlist), 1), 4),
            "mean_quality_delta": round(float(np.mean(deltas)), 4), "mean_cost_delta_usd": round(float(np.mean(cost_deltas)), 6),
        })
    save_csv(DATA_DIR / "e12_experience_transfer.csv", e12_rows)

    print("[Figures] Generating 17 publication-ready 300-DPI figures...")
    _generate_figures(e1_rows, stat_rows, loo_agg_raw, e3_rows, pareto_dump, conv_rows, e5_rows, e6_rows, e7_rows, e8_rows, e10a_rows, e10b_rows, verifier_e11, e12_rows)

    manifest = {
        "suite_version": "v3_no_artificial_bonus",
        "git_commit": git_commit_hash(),
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "artificial_memory_bonus": 0.0,
        "benchmark": "iris_synthetic_v2",
        "splits": {"train": len(train_tasks), "val": len(val_tasks), "test": len(test_tasks), "ood_test": len(ood_tasks)},
        "cross_split_near_duplicates": len(cross_dups),
        "seeds_e1_e2_e3": seeds,
        "seeds_e4": opt_seeds,
        "normalizer_train": normalizer.to_dict(),
        "e10a_spearman_rho": round(float(rho_10a), 4),
        "e10a_quality_mae": round(mae_10a, 4),
        "e9_live_rows": len(e9_rows),
        "runtime_s": round(time.time() - t0, 2),
    }
    (DATA_DIR / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _write_latex_tables(e1_rows, stat_rows, loo_agg_raw, e3_rows, e4_summary, verifier_e11)
    _write_report(manifest, e1_rows, stat_rows, loo_agg_raw, e3_rows, e4_summary, e5_rows, e6_rows, e7_rows, e8_rows, e10b_rows, verifier_e11, e12_rows, sens_rows)
    print(f"[DONE] Suite v3 complete in {time.time() - t0:.1f}s")


def _generate_figures(e1_rows, stat_rows, loo_rows, e3_rows, pareto_dump, conv_rows, e5_rows, e6_rows, e7_rows, e8_rows, e10a_rows, e10b_rows, e11_rows, e12_rows) -> None:
    names = [r["variant"] for r in e1_rows]
    colors = [PALETTE["accent"] if n == "B8-Full-IRIS" else (PALETTE["ext"] if n.endswith("-Sim") else PALETTE["iris"]) for n in names]

    fig, ax = plt.subplots(figsize=(11, 5.2))
    vals = [r["success_rate"] * 100 for r in e1_rows]
    ylo = [max(0, (r["success_rate"] - r["success_ci95_low"]) * 100) for r in e1_rows]
    yhi = [max(0, (r["success_ci95_high"] - r["success_rate"]) * 100) for r in e1_rows]
    bars = ax.bar(range(len(names)), vals, yerr=[ylo, yhi], capsize=3, color=colors, edgecolor="black", lw=0.5)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=32, ha="right")
    ax.set_ylabel("Ground-Truth Task Correctness (%)"); ax.set_ylim(0, 114)
    ax.set_title("E1: Task Correctness (v3 Zero Memory Bonus, n=48 × 5 Seeds, 95% CI)")
    for b, v, hi in zip(bars, vals, yhi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.legend(handles=[Patch(color=PALETTE["iris"], label="IRIS Ablations (B0–B7)"), Patch(color=PALETTE["accent"], label="Full IRIS (B8)"), Patch(color=PALETTE["ext"], label="Framework-Inspired (*-Sim)")], loc="lower right")
    fig.savefig(FIG_DIR / "fig01_baseline_success_rate.png"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.bar(range(len(names)), [r["avg_cost_usd"] * 1000 for r in e1_rows], color=colors, edgecolor="black", lw=0.5)
    ax1.set_xticks(range(len(names))); ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=7.8); ax1.set_ylabel("Avg Cost (×10⁻³ USD)"); ax1.set_title("Execution Cost (Est.)")
    ax2.bar(range(len(names)), [r["avg_latency_s"] for r in e1_rows], color=colors, edgecolor="black", lw=0.5)
    ax2.set_xticks(range(len(names))); ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=7.8); ax2.set_ylabel("Avg Latency (s)"); ax2.set_title("Execution Latency (Sim.)")
    fig.suptitle("E1: Cost & Latency Comparison (v3 Zero Bonus)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig02_cost_and_latency_comparison.png"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.barh(range(len(names)), [r["qce"] for r in e1_rows], color=colors, edgecolor="black", lw=0.5)
    ax1.set_yticks(range(len(names))); ax1.set_yticklabels(names, fontsize=8); ax1.invert_yaxis(); ax1.set_xlabel("QCE (Correct Tasks / USD)"); ax1.set_title("QCE (IRIS Metric)")
    ax2.barh(range(len(names)), [r["avg_composite"] for r in e1_rows], color=colors, edgecolor="black", lw=0.5)
    ax2.set_yticks(range(len(names))); ax2.set_yticklabels(names, fontsize=8); ax2.invert_yaxis(); ax2.set_xlabel("Composite Score"); ax2.set_title("Composite Score")
    fig.suptitle("E1: QCE & Composite Score (v3 Zero Bonus)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig03_qce_and_composite.png"); plt.close(fig)

    ab = [r for r in e1_rows if r["variant"].startswith("B") and int(r["variant"].split("-")[0][1:]) <= 8]
    x = np.arange(len(ab))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(x, [r["success_rate"] for r in ab], "o-", lw=2.2, color=PALETTE["iris"], label="Correctness")
    ax.plot(x, [r["avg_quality"] for r in ab], "s--", lw=2.0, color=PALETTE["accent"], label="Quality")
    ax.plot(x, [r["avg_composite"] for r in ab], "^-.", lw=2.2, color=PALETTE["warn"], label="Composite")
    ax.set_xticks(x); ax.set_xticklabels([r["variant"] for r in ab], rotation=28, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_title("E2a: Progressive Ablation (v3 Zero Bonus, Full 0–1 Scale)"); ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig04_progressive_ablation.png"); plt.close(fig)

    # E2b LOO with 95% CIs (Full IRIS - LOO Variant: POSITIVE = removing component HURTS)
    loo_sub = [r for r in loo_rows if r["variant"] != "Full-IRIS (ref)"]
    fig, ax = plt.subplots(figsize=(9.8, 4.8))
    diffs = [r["diff_comp_full_minus_loo"] for r in loo_sub]
    elo = [max(0, r["diff_comp_full_minus_loo"] - r["ci95_low"]) for r in loo_sub]
    ehi = [max(0, r["ci95_high"] - r["diff_comp_full_minus_loo"]) for r in loo_sub]
    ax.barh(range(len(loo_sub)), diffs, xerr=[elo, ehi], capsize=3, color=[PALETTE["accent"] if d > 0 else PALETTE["bad"] for d in diffs], edgecolor="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(range(len(loo_sub))); ax.set_yticklabels([r["variant"] for r in loo_sub]); ax.invert_yaxis()
    ax.set_xlabel("Full IRIS − LOO Variant (Composite, + = Component Helps, 5 Seeds, 95% CI)")
    ax.set_title("E2b: Multi-Seed Leave-One-Component-Out Ablation (Zero Bonus)")
    fig.savefig(FIG_DIR / "fig04b_leave_one_out_ablation.png"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(e3_rows)); w = 0.26
    ax1.bar(x - w, [r["success_rate"] for r in e3_rows], w, label="Correctness", color=PALETTE["iris"])
    ax1.bar(x, [r["avg_quality"] for r in e3_rows], w, label="Quality", color=PALETTE["accent"])
    ax1.bar(x + w, [r["avg_composite"] for r in e3_rows], w, label="Composite", color=PALETTE["warn"])
    ax1.set_xticks(x); ax1.set_xticklabels([r["config"].replace("-", "\n") for r in e3_rows], fontsize=8); ax1.set_ylim(0, 1.05); ax1.legend()
    p5v = [0.0 if r["precision_at_5"] == "N/A" else float(r["precision_at_5"]) for r in e3_rows]
    ax2.bar(x - 0.18, p5v, 0.35, label="P@5 (N/A for Config A)", color=PALETTE["iris"])
    ax2.bar(x + 0.18, [r["repeated_failure_rate"] for r in e3_rows], 0.35, label="Repeat Fail (↓)", color=PALETTE["bad"])
    ax2.text(x[0] - 0.18, 0.04, "N/A", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels([r["config"].replace("-", "\n") for r in e3_rows], fontsize=8); ax2.set_ylim(0, 1.05); ax2.legend()
    fig.suptitle("E3: Experience Memory (v3 Zero Artificial Bonus, 5 Seeds)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig05_experience_memory_comparison.png"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    dom = [r for r in pareto_dump if r["is_pareto"] == 0]; pf = [r for r in pareto_dump if r["is_pareto"] == 1]
    ax1.scatter([r["cost"] for r in dom], [r["quality"] for r in dom], alpha=0.45, s=26, color=PALETTE["neutral"], label="Dominated (6D)")
    ax1.scatter([r["cost"] for r in pf], [r["quality"] for r in pf], s=52, color=PALETTE["bad"], edgecolor="black", label="6D Pareto Archive")
    if pf:
        p2 = np.array([[r["cost"], r["quality"]] for r in pf]); p2 = p2[np.argsort(p2[:, 0])]
        ex, ey, bq = [], [], -1.0
        for cv, qv in p2:
            if qv > bq: ex.append(cv); ey.append(qv); bq = qv
        ax1.plot(ex, ey, "-", color=PALETTE["bad"], lw=1.7, label="2D Envelope")
    ax1.set_xlabel("Normalized Cost (Train Scaler)"); ax1.set_ylabel("Predicted Quality"); ax1.legend(fontsize=7.5)
    g = [r["generation"] for r in conv_rows]; hm = np.array([r["hv_mean"] for r in conv_rows])
    ax2.plot(g, hm, "o-", color=PALETTE["iris"], lw=2.2, label="NSGA-II Archive HV (8 seeds)")
    ax2.fill_between(g, [r["hv_ci_low"] for r in conv_rows], [r["hv_ci_high"] for r in conv_rows], alpha=0.2, color=PALETTE["iris"], label="95% CI")
    ax2.set_xlabel("Generation"); ax2.set_ylabel("3D HV"); ax2.legend(fontsize=7.5)
    fig.suptitle("E4: Discrete NSGA-II Pareto & Convergence (8 Seeds)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig06_pareto_front_and_convergence.png"); plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ttype, col, mk in [("chain", PALETTE["neutral"], "o"), ("star", PALETTE["iris"], "s"), ("hierarchical", PALETTE["accent"], "^"), ("mesh", PALETTE["bad"], "D")]:
        sub = sorted([r for r in e5_rows if r["topology"] == ttype], key=lambda r: r["n_agents"])
        ax1.plot([r["n_agents"] for r in sub], [r["latency_p50_s"] for r in sub], f"{mk}-", color=col, lw=2, label=ttype.title())
        ax2.plot([r["n_agents"] for r in sub], [r["throughput_per_min"] for r in sub], f"{mk}-", color=col, lw=2, label=ttype.title())
    ax1.set_xlabel("Agents"); ax1.set_ylabel("Latency p50 (s)"); ax1.legend(); ax2.set_xlabel("Agents"); ax2.set_ylabel("Throughput/min"); ax2.legend()
    fig.suptitle("E5: Scalability (Simulated)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig07_scalability_latency_throughput.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for ttype, col, mk in [("chain", PALETTE["neutral"], "o"), ("star", PALETTE["iris"], "s"), ("hierarchical", PALETTE["accent"], "^"), ("mesh", PALETTE["bad"], "D")]:
        sub = sorted([r for r in e5_rows if r["topology"] == ttype], key=lambda r: r["n_agents"])
        ax.plot([r["n_agents"] for r in sub], [r["messages"] for r in sub], f"{mk}-", color=col, lw=2.2, label=ttype.title())
    ax.set_xlabel("Agents"); ax.set_ylabel("Messages/Task"); ax.set_title("E5: Communication Overhead (Simulated)"); ax.legend(); fig.savefig(FIG_DIR / "fig08_communication_overhead_topology.png"); plt.close(fig)

    ftypes = ["tool_failure", "malformed_response", "agent_failure", "interrupted_execution"]
    vnames = ["B1-Fixed-MAS", "B6-Verification-Aware", "B8-Full-IRIS", "B10-AutoGen-Sim"]
    vcols = [PALETTE["neutral"], PALETTE["iris"], PALETTE["accent"], PALETTE["ext"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.8)); x = np.arange(len(ftypes)); w = 0.2
    for i, (vn, vc) in enumerate(zip(vnames, vcols)):
        rs = [next(r for r in e6_rows if r["variant"] == vn and r["failure_type"] == ft) for ft in ftypes]
        ax.bar(x + (i - 1.5) * w, [r["recovery_rate"] * 100 for r in rs], w, label=vn, color=vc, edgecolor="black", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels([f.replace("_", "\n").title() for f in ftypes]); ax.set_ylim(0, 110); ax.set_ylabel("Recovery Rate (%)"); ax.set_title("E6: Failure Recovery (Simulated, Zero Bonus)"); ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig09_failure_recovery_rate.png"); plt.close(fig)

    atypes = ["prompt_injection", "misleading_experience", "conflicting_agents"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8)); x = np.arange(len(atypes))
    for i, (vn, vc) in enumerate(zip(vnames, vcols)):
        ax1.bar(x + (i - 1.5) * w, [next(r["attack_success_rate"] for r in e7_rows if r["variant"] == vn and r["attack_type"] == at) * 100 for at in atypes], w, label=vn, color=vc)
        ax2.bar(x + (i - 1.5) * w, [next(r["detection_f1"] for r in e7_rows if r["variant"] == vn and r["attack_type"] == at) for at in atypes], w, label=vn, color=vc)
    ax1.set_xticks(x); ax1.set_xticklabels([a.replace("_", "\n").title() for a in atypes]); ax1.set_ylim(0, 105); ax1.set_title("ASR (%) ↓"); ax1.legend(fontsize=7.2)
    ax2.set_xticks(x); ax2.set_xticklabels([a.replace("_", "\n").title() for a in atypes]); ax2.set_ylim(0, 1.05); ax2.set_title("Detection F1 ↑"); ax2.legend(fontsize=7.2)
    fig.suptitle("E7: Adversarial Robustness (Simulated)", fontweight="bold", y=1.02); fig.tight_layout(); fig.savefig(FIG_DIR / "fig10_adversarial_robustness.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    splits = ["Seen-ID (test, n=48)", "Unseen-OOD (held-out, n=32)"]; x = np.arange(len(splits)); w = 0.32
    ax.bar(x - w / 2, [next(r["success_rate"] for r in e8_rows if r["split"] == sp and "Cold" in r["mode"]) * 100 for sp in splits], w, label="Cold Start", color=PALETTE["neutral"])
    ax.bar(x + w / 2, [next(r["success_rate"] for r in e8_rows if r["split"] == sp and "Experience" in r["mode"]) * 100 for sp in splits], w, label="Experience-Guided (Zero Bonus)", color=PALETTE["accent"])
    ax.set_xticks(x); ax.set_xticklabels(splits); ax.set_ylim(0, 110); ax.set_ylabel("Correctness (%)"); ax.set_title("E8: Seen-ID vs OOD Generalization (Zero Bonus)"); ax.legend(); fig.savefig(FIG_DIR / "fig11_generalization_seen_vs_unseen.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    st_s = sorted(stat_rows, key=lambda r: r["cohens_d"])
    ax.barh(range(len(st_s)), [r["cohens_d"] for r in st_s], color=[PALETTE["accent"] if r["cohens_d"] > 0 else PALETTE["bad"] for r in st_s], edgecolor="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.9); ax.axvline(0.5, color=PALETTE["warn"], ls="--", label="Medium (0.5)"); ax.axvline(0.8, color=PALETTE["iris"], ls="--", label="Large (0.8)")
    ax.set_yticks(range(len(st_s))); ax.set_yticklabels([r["system_b"] for r in st_s]); ax.set_xlabel("Task-Level Paired Cohen's d (n=48, Zero Bonus)"); ax.set_title("E1: Effect Sizes (B8-Full-IRIS − Baseline)"); ax.legend(loc="lower right"); fig.savefig(FIG_DIR / "fig12_statistical_effect_sizes.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    pq = [r["pred_quality"] for r in e10a_rows]; oq = [r["obs_quality"] for r in e10a_rows]
    ax.scatter(pq, oq, s=45, color=PALETTE["iris"], edgecolor="black", alpha=0.8)
    lo, hi = min(min(pq), min(oq)) - 0.03, max(max(pq), max(oq)) + 0.03
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["bad"], label="Ideal (y=x)")
    ax.set_xlabel("Predicted Quality"); ax.set_ylabel("Observed Sim Quality"); ax.set_title("E10A: Surrogate Calibration vs Simulator (Val)"); ax.legend(); fig.savefig(FIG_DIR / "fig13_optimizer_predicted_vs_observed.png"); plt.close(fig)

    sim_e11 = [r for r in e11_rows if r["source"] == "simulation"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8)); x = np.arange(len(sim_e11)); w = 0.2
    ax.bar(x - 1.5 * w, [r["precision"] for r in sim_e11], w, label="Precision", color=PALETTE["iris"])
    ax.bar(x - 0.5 * w, [r["recall"] for r in sim_e11], w, label="Recall", color=PALETTE["accent"])
    ax.bar(x + 0.5 * w, [r["false_acceptance_rate"] for r in sim_e11], w, label="FAR (↓)", color=PALETTE["bad"])
    ax.bar(x + 1.5 * w, [r["false_rejection_rate"] for r in sim_e11], w, label="FRR (↓)", color=PALETTE["warn"])
    ax.set_xticks(x); ax.set_xticklabels([r["variant"] for r in sim_e11], rotation=28, ha="right", fontsize=8); ax.set_ylim(0, 1.08); ax.set_title("E11: Verification Validity (Simulation Only; Live Separate)"); ax.legend(ncol=2, fontsize=7.5); fig.savefig(FIG_DIR / "fig14_verification_validity.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(len(e12_rows)); w = 0.26
    ax.bar(x - w, [r["improved"] for r in e12_rows], w, label="Improved", color=PALETTE["accent"])
    ax.bar(x, [r["unchanged"] for r in e12_rows], w, label="Unchanged", color=PALETTE["neutral"])
    ax.bar(x + w, [r["negative_transfer"] for r in e12_rows], w, label="Negative Transfer", color=PALETTE["bad"])
    ax.set_xticks(x); ax.set_xticklabels([r["task_type"].title() for r in e12_rows]); ax.set_ylabel("Tasks"); ax.set_title("E12: Experience Transfer (v3 Zero Artificial Bonus)"); ax.legend(); fig.savefig(FIG_DIR / "fig15_experience_transfer.png"); plt.close(fig)

    if e10b_rows:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter([float(r["sim_quality"]) for r in e10b_rows], [float(r["live_quality"]) for r in e10b_rows], s=50, color=PALETTE["accent"], edgecolor="black", alpha=0.8)
        ax.plot([0.5, 1.02], [0.5, 1.02], "--", color=PALETTE["bad"], label="Ideal (y=x)")
        ax.set_xlabel("Simulator Predicted Quality"); ax.set_ylabel("Live Gemini Quality")
        ax.set_title("E10B: Simulator vs Real Live LLM Validation (Gemini 3.5 Flash-Lite)")
        ax.legend(); fig.savefig(FIG_DIR / "fig16_sim_vs_live_e9.png"); plt.close(fig)


def _write_latex_tables(e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e11_rows) -> None:
    def _esc(s: Any) -> str:
        return str(s).replace("_", "\\_").replace("%", "\\%")
    lines = [
        "% Auto-generated LaTeX tables — IRIS Final Validation Suite v3 (Zero Memory Bonus)",
        "\\begin{table}[htbp]\\centering\\caption{E1: Baselines ($n=48$ tasks, 5 seeds, zero artificial memory bonus).}",
        "\\begin{tabular}{lccccccc}\\hline Variant & Correctness & Quality & Tokens & Cost (\\$) & Lat (s) & QCE & Composite \\\\\\hline",
    ]
    for r in e1_rows:
        lines.append(f"{_esc(r['variant'])} & {r['success_rate']:.3f} & {r['avg_quality']:.3f} & {r['avg_tokens']:.0f} & {r['avg_cost_usd']:.5f} & {r['avg_latency_s']:.1f} & {r['qce']:.1f} & {r['avg_composite']:.4f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]
    lines += ["\\begin{table}[htbp]\\centering\\caption{E2b: Multi-Seed LOO Ablation (Full IRIS $-$ LOO, $N=48$, 5 seeds).}",
              "\\begin{tabular}{lcccc}\\hline Variant & Correctness & Composite & $\\Delta$ (Full$-$LOO) & Holm $p$ \\\\\\hline"]
    for r in loo_rows:
        lines.append(f"{_esc(r['variant'])} & {r['success_rate']:.3f} & {r['avg_composite']:.4f} & {r['diff_comp_full_minus_loo']:+.4f} & {r.get('p_holm', 1.0):.2e} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]
    lines += ["\\begin{table}[htbp]\\centering\\caption{E4: Equal-Budget Distinct Optimizers (8 seeds, independent reference front).}",
              "\\begin{tabular}{lcccc}\\hline Method & HV-3D & HV-6D & IGD-3D & Time (s) \\\\\\hline"]
    for r in e4_summary:
        lines.append(f"{_esc(r['method'])} & {r['hv_3d_mean']:.4f}$\\pm${r['hv_3d_std']:.4f} & {r['hv_6d_mean']:.4f}$\\pm${r['hv_6d_std']:.4f} & {r['igd_3d_indep_mean']:.4f} & {r['avg_search_time_s']:.2f} \\\\")
    lines += ["\\hline\\end{tabular}\\end{table}\n"]
    (RESULT_DIR / "latex_tables.tex").write_text("\n".join(lines), encoding="utf-8")


def _write_report(manifest, e1_rows, stat_rows, loo_rows, e3_rows, e4_summary, e5_rows, e6_rows, e7_rows, e8_rows, e10b_rows, e11_rows, e12_rows, sens_rows) -> None:
    md = [
        "# IRIS — Corrected Experimental Report (Suite v3: Zero Artificial Memory Bonuses)",
        "",
        f"- **Git Commit:** `{manifest['git_commit']}` | **Suite:** `{manifest['suite_version']}`",
        "- **Artificial Memory Bonus:** **`0.0`** (completely removed from E1, E2a, E2b, E3, E6, E8, E10A, E12)",
        f"- **Benchmark:** `iris_synthetic_v2` (`train=56, val=24, test=48, ood_test=32`, cross-split near-dups: `{manifest['cross_split_near_duplicates']}`)",
        "",
        "## E1 & E2a: Baselines (`N = 48` Independent Tasks, 5 Seeds, Zero Bonus)", "",
        "| Variant | Type | Correctness | Quality | Cost (Est. USD) | Latency (s) | QCE | Composite |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in e1_rows:
        md.append(f"| **{r['variant']}** | `{r['eval_type']}` | {r['success_rate']:.3f} | {r['avg_quality']:.3f} | ${r['avg_cost_usd']:.5f} | {r['avg_latency_s']:.1f} | {r['qce']:.1f} | {r['avg_composite']:.4f} |")

    md += ["", "## E2b: Multi-Seed LOO Ablation (`Full IRIS − LOO`, 5 Seeds, `N = 48` Tasks)", "",
           "| Variant | Correctness | Composite | Δ Comp (Full−LOO) | 95% Boot CI | Holm p | Cohen's d | Sig |",
           "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |"]
    for r in loo_rows:
        md.append(f"| {r['variant']} | {r['success_rate']:.3f} | {r['avg_composite']:.4f} | {r['diff_comp_full_minus_loo']:+.4f} | [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] | {r.get('p_holm', 1.0):.2e} | {r['cohens_d']:+.3f} | {'Yes' if r.get('significant_005') else 'No'} |")

    md += ["", "## E3: Experience Memory Study (Zero Artificial Bonus, 5 Seeds)", "",
           "| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |",
           "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in e3_rows:
        md.append(f"| {r['config']} | `{r['retrieval_mode']}` | {r['success_rate']:.3f} | {r['avg_quality']:.3f} | {r['precision_at_5']} | {r['recall_at_5']} | {r['repeated_failure_rate']:.3f} | {r['decisions_changed_rate']:.3f} | {r['avg_composite']:.4f} |")

    md += ["", "## E4: Distinct Equal-Budget Optimizers (8 Seeds, Independent Reference Front)", "",
           "| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D | Front | Time (s) |",
           "| :--- | :---: | :---: | ---: | ---: | ---: |"]
    for r in e4_summary:
        md.append(f"| {r['method']} | {r['hv_3d_mean']:.4f} ± {r['hv_3d_std']:.4f} | {r['hv_6d_mean']:.4f} ± {r['hv_6d_std']:.4f} | {r['igd_3d_indep_mean']:.4f} | {r['avg_front_size']:.1f} | {r['avg_search_time_s']:.3f} |")

    md += ["", "## E11: Verification Validity (Simulation vs Live Separated)", "",
           "| Source | Variant / Model | Indep. Tasks | Execs | TP/FP/FN/TN | Precision | Recall | FAR | FRR | Agreement (95% CI) |",
           "| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |"]
    for r in e11_rows:
        md.append(f"| `{r['source']}` | {r['variant']} | {r['n_independent_tasks']} | {r['n_executions']} | {r['tp']}/{r['fp']}/{r['fn']}/{r['tn']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['false_acceptance_rate']} | {r['false_rejection_rate']} | {r['agreement_rate']:.3f} [{r['agreement_ci95_low']:.3f}, {r['agreement_ci95_high']:.3f}] |")

    md += ["", "## E12: Experience Transfer (Zero Artificial Bonus, Paired)", "",
           "| Task Type | n | Improved | Unchanged | Negative Transfer | Mean Δ Quality | Mean Δ Cost ($) |",
           "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in e12_rows:
        md.append(f"| {r['task_type']} | {r['n_tasks']} | {r['improved']} | {r['unchanged']} | {r['negative_transfer']} | {r['mean_quality_delta']:+.4f} | {r['mean_cost_delta_usd']:+.6f} |")

    (RESULT_DIR / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    (RESULT_DIR / "CORRECTED_EXPERIMENTAL_REPORT.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(run_all())
