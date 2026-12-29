"""IRIS — Communication Ablation: Full vs Static vs IRIS"""
from __future__ import annotations
import asyncio, logging, os
import typer
from iris.core.policy import PolicyConfig
from iris.core.orchestration import CommunicationMode
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)

COMM_VARIANTS = {
    "comm-full":   CommunicationMode.FULL,
    "comm-static": CommunicationMode.STATIC,
    "comm-iris":   CommunicationMode.IRIS,
}

async def run_comm_ablation(tasks, results_path="./results"):
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics
    import copy

    router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))
    policy = PolicyConfig(max_agents=4, joint_optimization=True)
    all_aggs = []

    for variant_name, comm_mode in COMM_VARIANTS.items():
        logger.info("Running communication variant: %s", variant_name)
        store = ExperienceStore(store_path=f"./data/comm_ablation/{variant_name}")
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
        agg = AggregateMetrics.from_metrics_list(metrics_list, variant_name, "communication_ablation")
        MetricsReporter(results_path).save(agg, metrics_list, f"comm_ablation_{variant_name}")
        all_aggs.append(agg)
        logger.info("[%s] messages=%.1f density=%.4f success=%.3f",
                    variant_name, agg.avg_messages, agg.avg_communication_density, agg.success_rate)
    return all_aggs

@app.command()
def main(
    benchmark: str = typer.Option("custom"),
    n_tasks: int = typer.Option(10),
    results_path: str = typer.Option("./results"),
):
    """Run IRIS communication ablation study."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)
    asyncio.run(run_comm_ablation(tasks, results_path))

if __name__ == "__main__":
    app()
