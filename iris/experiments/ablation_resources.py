"""IRIS — Resource / Model Allocation Ablation"""
from __future__ import annotations
import asyncio, logging, os
import typer
from iris.core.policy import PolicyConfig
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)

RESOURCE_VARIANTS = {
    "resource-fixed-model":   {"joint": False, "fixed_tier": "default"},
    "resource-static-route":  {"joint": False, "fixed_tier": None},
    "resource-iris":          {"joint": True,  "fixed_tier": None},
}

async def run_resource_ablation(tasks, results_path="./results"):
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics

    all_aggs = []
    for variant_name, cfg in RESOURCE_VARIANTS.items():
        logger.info("Resource variant: %s", variant_name)
        router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))

        policy = PolicyConfig(max_agents=4, joint_optimization=cfg["joint"])
        store = ExperienceStore(store_path=f"./data/resource_ablation/{variant_name}")
        orchestrator = IRISOrchestrator(
            model_router=router, experience_store=store,
            policy_config=policy, variant=variant_name,
        )

        metrics_list: list[TaskMetrics] = []
        for i, task_data in enumerate(tasks):
            try:
                result = await orchestrator.run(
                    task=task_data["task"],
                    task_type=task_data.get("task_type", "general"),
                )
                m = result["metrics"]; m.variant = variant_name
                metrics_list.append(m)
            except Exception as exc:
                logger.error("[%s] task %d error: %s", variant_name, i, exc)

        agg = AggregateMetrics.from_metrics_list(metrics_list, variant_name, "resource_ablation")
        MetricsReporter(results_path).save(agg, metrics_list, f"resource_ablation_{variant_name}")
        all_aggs.append(agg)

    print("\n" + "=" * 70)
    print("RESOURCE ABLATION RESULTS")
    print(f"{'Variant':<30} {'Tokens':>9} {'Cost USD':>10} {'Success':>8} {'Quality':>8}")
    print("-" * 70)
    for agg in all_aggs:
        print(f"{agg.variant:<30} {agg.avg_tokens:>9.0f} {agg.avg_cost_usd:>10.6f} "
              f"{agg.success_rate:>8.3f} {agg.avg_quality:>8.3f}")
    return all_aggs

@app.command()
def main(
    benchmark: str = typer.Option("custom"),
    n_tasks: int = typer.Option(10),
    results_path: str = typer.Option("./results"),
):
    """Run IRIS resource optimization ablation study."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)
    asyncio.run(run_resource_ablation(tasks, results_path))

if __name__ == "__main__":
    app()
