"""IRIS — Component Remove-One Ablation (IRIS minus one component)"""
from __future__ import annotations
import asyncio, logging, os
import typer
from iris.core.policy import PolicyConfig
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)

# Each variant removes exactly one IRIS component
COMPONENT_VARIANTS = {
    "IRIS-minus-AgentSelection":  {"max_agents": 3,  "joint": True,  "experience": True},
    "IRIS-minus-Topology":        {"max_agents": 6,  "joint": True,  "experience": True},
    "IRIS-minus-Communication":   {"max_agents": 6,  "joint": True,  "experience": True},
    "IRIS-minus-Resource":        {"max_agents": 6,  "joint": True,  "experience": True},
    "IRIS-minus-Verification":    {"max_agents": 6,  "joint": True,  "experience": True},
    "IRIS-minus-Experience":      {"max_agents": 6,  "joint": True,  "experience": False},
    "IRIS-minus-Stopping":        {"max_agents": 6,  "joint": True,  "experience": True},
    "IRIS-minus-JointPolicy":     {"max_agents": 6,  "joint": False, "experience": True},
    "Full-IRIS":                  {"max_agents": 6,  "joint": True,  "experience": True},
}

async def run_component_ablation(tasks, results_path="./results"):
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics

    router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))
    all_aggs = []

    for variant_name, cfg in COMPONENT_VARIANTS.items():
        logger.info("Running component ablation variant: %s", variant_name)
        policy = PolicyConfig(
            max_agents=cfg["max_agents"],
            joint_optimization=cfg["joint"],
        )
        store_path = f"./data/component_ablation/{variant_name}"
        store = ExperienceStore(store_path=store_path)
        if not cfg["experience"]:
            store = ExperienceStore(store_path="./data/tmp_no_experience")

        orchestrator = IRISOrchestrator(
            model_router=router,
            experience_store=store,
            policy_config=policy,
            variant=variant_name,
        )

        metrics_list: list[TaskMetrics] = []
        for i, task_data in enumerate(tasks):
            try:
                result = await orchestrator.run(
                    task=task_data["task"],
                    task_type=task_data.get("task_type", "general"),
                )
                m = result["metrics"]
                m.variant = variant_name
                metrics_list.append(m)
            except Exception as exc:
                logger.error("[%s] task %d error: %s", variant_name, i, exc)

        agg = AggregateMetrics.from_metrics_list(metrics_list, variant_name, "component_ablation")
        MetricsReporter(results_path).save(agg, metrics_list, f"component_ablation_{variant_name}")
        all_aggs.append(agg)

    # Print comparison table
    print("\n" + "=" * 80)
    print("COMPONENT ABLATION: REMOVE-ONE RESULTS")
    print("Full IRIS vs IRIS minus one component")
    print("=" * 80)
    full = next((a for a in all_aggs if a.variant == "Full-IRIS"), None)
    if full:
        print(f"{'Variant':<35} {'Success':>8} {'Quality':>8} {'Tokens':>8} {'Composite':>10} {'Δ Composite':>12}")
        print("-" * 80)
        for agg in all_aggs:
            delta = agg.avg_composite - full.avg_composite
            print(f"{agg.variant:<35} {agg.success_rate:>8.3f} {agg.avg_quality:>8.3f} "
                  f"{agg.avg_tokens:>8.0f} {agg.avg_composite:>10.4f} {delta:>+12.4f}")
    return all_aggs

@app.command()
def main(
    benchmark: str = typer.Option("custom"),
    n_tasks: int = typer.Option(10),
    results_path: str = typer.Option("./results"),
):
    """Run IRIS remove-one component ablation study."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)
    asyncio.run(run_component_ablation(tasks, results_path))

if __name__ == "__main__":
    app()
