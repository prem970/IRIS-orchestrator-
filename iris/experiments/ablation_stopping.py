"""IRIS — Stopping Ablation: Fixed vs Confidence vs IRIS"""
from __future__ import annotations
import asyncio, logging, os
import typer
from iris.core.orchestration import StoppingMode, StoppingPolicy
from iris.core.policy import PolicyConfig
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)

async def run_stopping_ablation(tasks, results_path="./results"):
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics

    router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))
    stopping_variants = {
        "stopping-fixed":       StoppingMode.FIXED,
        "stopping-confidence":  StoppingMode.CONFIDENCE,
        "stopping-iris":        StoppingMode.IRIS,
    }
    all_aggs = []

    for variant_name, mode in stopping_variants.items():
        logger.info("Stopping variant: %s", variant_name)
        policy = PolicyConfig(max_agents=4, joint_optimization=True)
        store = ExperienceStore(store_path=f"./data/stopping_ablation/{variant_name}")
        orchestrator = IRISOrchestrator(
            model_router=router, experience_store=store,
            policy_config=policy, variant=variant_name,
        )
        # Patch the stopping mode at runtime via constraints
        metrics_list: list[TaskMetrics] = []
        for i, task_data in enumerate(tasks):
            constraints = task_data.get("constraints", {})
            constraints["stopping_mode"] = mode.value
            try:
                result = await orchestrator.run(
                    task=task_data["task"],
                    task_type=task_data.get("task_type", "general"),
                    constraints=constraints,
                )
                m = result["metrics"]; m.variant = variant_name
                metrics_list.append(m)
            except Exception as exc:
                logger.error("[%s] task %d error: %s", variant_name, i, exc)

        agg = AggregateMetrics.from_metrics_list(metrics_list, variant_name, "stopping_ablation")
        MetricsReporter(results_path).save(agg, metrics_list, f"stopping_ablation_{variant_name}")
        all_aggs.append(agg)
        logger.info("[%s] rounds=%.2f tokens=%.0f success=%.3f",
                    variant_name, agg.avg_rounds, agg.avg_tokens, agg.success_rate)

    print("\n" + "=" * 70)
    print("STOPPING ABLATION RESULTS")
    print(f"{'Variant':<28} {'Rounds':>7} {'Tokens':>9} {'Success':>8} {'Composite':>10}")
    print("-" * 70)
    for agg in all_aggs:
        print(f"{agg.variant:<28} {agg.avg_rounds:>7.2f} {agg.avg_tokens:>9.0f} "
              f"{agg.success_rate:>8.3f} {agg.avg_composite:>10.4f}")
    return all_aggs

@app.command()
def main(
    benchmark: str = typer.Option("custom"),
    n_tasks: int = typer.Option(10),
    results_path: str = typer.Option("./results"),
):
    """Run IRIS stopping ablation study."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)
    asyncio.run(run_stopping_ablation(tasks, results_path))

if __name__ == "__main__":
    app()
