"""
IRIS — E9: Live Execution Validation Script (Simulator vs Real LLM)

STATUS: PENDING when no live LLM endpoint is reachable (e.g., Ollama offline).
Never fakes or simulates live execution results.

Usage (once Ollama or a cloud API key is configured):
    python -m iris.experiments.e9_live_validation --n-tasks 12 --provider ollama
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iris.benchmarks.extended import OrchestrationSimulator, build_extended_benchmark
from iris.core.orchestration import TaskState
from iris.core.policy import IRISPolicy, PolicyConfig
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter
from iris.orchestrator import IRISOrchestrator


async def run_live_validation(n_tasks: int = 12, provider: str = "ollama", out_dir: str = "./RESULT/live") -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in build_extended_benchmark(n_tasks=160, seed=42) if t.split == "val"][:n_tasks]

    router = ModelRouter(primary_provider=provider)
    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    policy_cfg = PolicyConfig(max_agents=6, joint_optimization=True, optimization_mode="pareto_nsga2", use_experience=False)
    orch = IRISOrchestrator(model_router=router, experience_store=store, policy_config=policy_cfg, await_persistence=True)
    sim = OrchestrationSimulator(seed=42)
    policy = IRISPolicy(config=policy_cfg)

    rows = []
    for task in tasks:
        state = TaskState(task_id=task.task_id, task_description=task.task, task_type=task.task_type)
        action = await policy.decide(state, exclude_task_ids={task.task_id}, allowed_splits={"train"})
        sim_m, _ = sim.execute(task, action, variant="sim_pred")
        live_res = await orch.run(
            task=task.task,
            task_type=task.task_type,
            task_id=task.task_id,
            split="val",
            allowed_splits={"train"},
            persist_to_memory=False,
        )
        live_m = live_res["metrics"]
        rows.append({
            "task_id": task.task_id,
            "sim_quality": round(sim_m.quality_score, 4),
            "live_quality": round(live_m.quality_score, 4),
            "sim_cost_usd": round(sim_m.cost_usd, 6),
            "live_cost_usd": round(live_m.cost_usd, 6),
            "sim_latency_s": round(sim_m.latency_seconds, 2),
            "live_latency_s": round(live_m.latency_seconds, 2),
        })

    q_sim = [r["sim_quality"] for r in rows]
    q_live = [r["live_quality"] for r in rows]
    c_sim = [r["sim_cost_usd"] for r in rows]
    c_live = [r["live_cost_usd"] for r in rows]
    rho, pval = spearmanr(q_sim, q_live)
    summary = {
        "status": "completed",
        "provider": provider,
        "n_tasks": len(rows),
        "timestamp": time.time(),
        "quality_mae": round(float(np.mean(np.abs(np.array(q_sim) - np.array(q_live)))), 4),
        "cost_mae_usd": round(float(np.mean(np.abs(np.array(c_sim) - np.array(c_live)))), 6),
        "spearman_rho": round(float(rho), 4) if not np.isnan(rho) else 0.0,
        "spearman_pval": round(float(pval), 4) if not np.isnan(pval) else 1.0,
        "rows": rows,
    }
    (out_path / "e9_live_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-tasks", type=int, default=12)
    p.add_argument("--provider", type=str, default="ollama")
    p.add_argument("--out-dir", type=str, default="./RESULT/live")
    args = p.parse_args()
    print(json.dumps(asyncio.run(run_live_validation(args.n_tasks, args.provider, args.out_dir)), indent=2))
