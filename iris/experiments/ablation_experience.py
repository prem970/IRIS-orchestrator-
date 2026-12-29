"""
IRIS — Experience Ablation (Cold Start vs. Experience Enabled)
Phase 1: Tasks 1–N with no experience (cold start)
Phase 2: Tasks N+1–2N with accumulated experience
"""
from __future__ import annotations

import asyncio
import logging
import os

import typer

from iris.core.policy import PolicyConfig
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)


async def run_experience_ablation(
    tasks: list[dict],
    results_path: str = "./results",
) -> dict:
    """Run cold-start then experience-enabled phases, compare metrics."""
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics

    store_path = "./data/experience_ablation_store"
    store = ExperienceStore(store_path=store_path)
    router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))
    policy = PolicyConfig(max_agents=6, joint_optimization=True)

    mid = len(tasks) // 2
    phase1_tasks = tasks[:mid]
    phase2_tasks = tasks[mid:]

    # ── Phase 1: Cold Start ───────────────────────────────────────────────────
    logger.info("=== Phase 1: Cold Start (%d tasks) ===", len(phase1_tasks))
    # Use a fresh empty store for cold start
    cold_store = ExperienceStore(store_path="./data/tmp_cold_store")
    orchestrator_cold = IRISOrchestrator(
        model_router=router,
        experience_store=cold_store,
        policy_config=policy,
        variant="Cold-Start",
    )
    cold_metrics: list[TaskMetrics] = []
    for i, task_data in enumerate(phase1_tasks):
        logger.info("Cold [%d/%d]: %s", i + 1, len(phase1_tasks), task_data["task"][:60])
        try:
            result = await orchestrator_cold.run(
                task=task_data["task"],
                task_type=task_data.get("task_type", "general"),
            )
            m: TaskMetrics = result["metrics"]
            m.variant = "Cold-Start"
            cold_metrics.append(m)
        except Exception as exc:
            logger.error("Cold task %d error: %s", i, exc)

    # ── Phase 2: Experience Enabled ───────────────────────────────────────────
    logger.info("=== Phase 2: Experience Enabled (%d tasks) ===", len(phase2_tasks))
    # Build an orchestrator with the warm store (accumulated from Phase 1)
    # Copy traces from cold_store to warm store
    warm_store = ExperienceStore(store_path=store_path)
    for trace in await cold_store.get_all():
        await warm_store.add(trace)

    orchestrator_warm = IRISOrchestrator(
        model_router=router,
        experience_store=warm_store,
        policy_config=policy,
        variant="Experience-Enabled",
    )
    warm_metrics: list[TaskMetrics] = []
    for i, task_data in enumerate(phase2_tasks):
        logger.info("Warm [%d/%d]: %s", i + 1, len(phase2_tasks), task_data["task"][:60])
        try:
            result = await orchestrator_warm.run(
                task=task_data["task"],
                task_type=task_data.get("task_type", "general"),
            )
            m: TaskMetrics = result["metrics"]
            m.variant = "Experience-Enabled"
            warm_metrics.append(m)
        except Exception as exc:
            logger.error("Warm task %d error: %s", i, exc)

    # ── Compare ───────────────────────────────────────────────────────────────
    cold_agg = AggregateMetrics.from_metrics_list(cold_metrics, "Cold-Start", "experience_ablation")
    warm_agg = AggregateMetrics.from_metrics_list(warm_metrics, "Experience-Enabled", "experience_ablation")

    reporter = MetricsReporter(results_path)
    reporter.save(cold_agg, cold_metrics, "experience_ablation_cold")
    reporter.save(warm_agg, warm_metrics, "experience_ablation_warm")

    _print_comparison(cold_agg, warm_agg)
    return {"cold": cold_agg.to_dict(), "warm": warm_agg.to_dict()}


def _print_comparison(cold: AggregateMetrics, warm: AggregateMetrics) -> None:
    print("\n" + "=" * 60)
    print("EXPERIENCE ABLATION RESULTS")
    print("=" * 60)
    metrics = [
        ("Success Rate", "success_rate", True),
        ("Quality Score", "avg_quality", True),
        ("Avg Tokens", "avg_tokens", False),
        ("Avg Cost USD", "avg_cost_usd", False),
        ("Avg Latency (s)", "avg_latency_s", False),
        ("Avg Messages", "avg_messages", False),
        ("Avg Agents/Task", "avg_agents_per_task", False),
        ("Composite Score", "avg_composite", True),
    ]
    print(f"{'Metric':<22} {'Cold Start':>12} {'Experience':>12} {'Improvement':>12}")
    print("-" * 60)
    for label, attr, higher_better in metrics:
        c_val = getattr(cold, attr, 0)
        w_val = getattr(warm, attr, 0)
        if higher_better:
            improvement = (w_val - c_val) / max(abs(c_val), 1e-9) * 100
            arrow = "↑" if improvement > 0 else "↓"
        else:
            improvement = (c_val - w_val) / max(abs(c_val), 1e-9) * 100
            arrow = "↓" if improvement > 0 else "↑"
        print(f"{label:<22} {c_val:>12.4f} {w_val:>12.4f} {improvement:>10.1f}% {arrow}")


@app.command()
def main(
    benchmark: str = typer.Option("custom"),
    n_tasks: int = typer.Option(20, help="Total tasks (split 50/50)"),
    results_path: str = typer.Option("./results"),
):
    """Run the IRIS experience ablation study."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)
    asyncio.run(run_experience_ablation(tasks, results_path))


if __name__ == "__main__":
    app()
