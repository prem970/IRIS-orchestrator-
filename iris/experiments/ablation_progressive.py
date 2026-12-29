"""
IRIS — Progressive Ablation Experiment (B0 → B8)
Systematically adds one IRIS component at a time to measure each component's contribution.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import typer

from iris.core.policy import PolicyConfig
from iris.core.orchestration import (
    StoppingMode, CommunicationMode,
    VerificationPolicy, VerificationStrategy,
)
from iris.evaluation.metrics import AggregateMetrics, MetricsReporter
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter

app = typer.Typer()
logger = logging.getLogger(__name__)

# ─── Ablation Variant Configurations ─────────────────────────────────────────

VARIANTS = {
    "B0-Single-LLM": {
        "description": "Single LLM, no multi-agent",
        "policy": PolicyConfig(
            max_agents=1, min_agents=1, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=False, use_comm_control=False,
            use_resource_optimization=False, use_verification=False,
            use_experience=False, stopping_mode=StoppingMode.FIXED,
            comm_mode=CommunicationMode.FULL,
        ),
        "use_verification": False,
        "use_experience": False,
        "stopping_mode": StoppingMode.FIXED,
        "comm_mode": CommunicationMode.FULL,
    },
    "B1-Fixed-MAS": {
        "description": "Fixed multi-agent system, no adaptation",
        "policy": PolicyConfig(
            max_agents=3, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=False, use_comm_control=False,
            use_resource_optimization=False, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.FIXED,
            comm_mode=CommunicationMode.FULL,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.FIXED,
        "comm_mode": CommunicationMode.FULL,
    },
    "B2-Dynamic-Team": {
        "description": "Dynamic agent selection only",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=False, use_comm_control=False,
            use_resource_optimization=False, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.FIXED,
            comm_mode=CommunicationMode.FULL,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.FIXED,
        "comm_mode": CommunicationMode.FULL,
    },
    "B3-Dynamic-Topology": {
        "description": "Dynamic team + topology adaptation",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=True, use_comm_control=False,
            use_resource_optimization=False, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.FIXED,
            comm_mode=CommunicationMode.STATIC,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.FIXED,
        "comm_mode": CommunicationMode.STATIC,
    },
    "B4-Communication-Aware": {
        "description": "Dynamic team + topology + communication control",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=True, use_comm_control=True,
            use_resource_optimization=False, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.IRIS,
            comm_mode=CommunicationMode.IRIS,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.IRIS,
        "comm_mode": CommunicationMode.IRIS,
    },
    "B5-Resource-Aware": {
        "description": "All above + resource/model optimization",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="heuristic", retrieval_mode="none",
            use_dynamic_topology=True, use_comm_control=True,
            use_resource_optimization=True, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.IRIS,
            comm_mode=CommunicationMode.IRIS,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.IRIS,
        "comm_mode": CommunicationMode.IRIS,
    },
    "B6-Verification-Aware": {
        "description": "All above + adaptive verification",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="weighted_scalarization", retrieval_mode="none",
            use_dynamic_topology=True, use_comm_control=True,
            use_resource_optimization=True, use_verification=True,
            use_experience=False, stopping_mode=StoppingMode.IRIS,
            comm_mode=CommunicationMode.IRIS,
        ),
        "use_verification": True,
        "use_experience": False,
        "stopping_mode": StoppingMode.IRIS,
        "comm_mode": CommunicationMode.IRIS,
    },
    "B7-Experience-Aware": {
        "description": "All above + outcome-aware experience memory",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=False,
            optimization_mode="weighted_scalarization", retrieval_mode="outcome_aware",
            use_dynamic_topology=True, use_comm_control=True,
            use_resource_optimization=True, use_verification=True,
            use_experience=True, stopping_mode=StoppingMode.IRIS,
            comm_mode=CommunicationMode.IRIS,
        ),
        "use_verification": True,
        "use_experience": True,
        "stopping_mode": StoppingMode.IRIS,
        "comm_mode": CommunicationMode.IRIS,
    },
    "B8-Full-IRIS": {
        "description": "Complete IRIS with joint NSGA-II optimization + outcome-aware memory",
        "policy": PolicyConfig(
            max_agents=6, joint_optimization=True,
            optimization_mode="pareto_nsga2", retrieval_mode="outcome_aware",
            use_dynamic_topology=True, use_comm_control=True,
            use_resource_optimization=True, use_verification=True,
            use_experience=True, stopping_mode=StoppingMode.IRIS,
            comm_mode=CommunicationMode.IRIS,
        ),
        "use_verification": True,
        "use_experience": True,
        "stopping_mode": StoppingMode.IRIS,
        "comm_mode": CommunicationMode.IRIS,
    },
}


async def run_variant(
    variant_name: str,
    variant_cfg: dict,
    tasks: list[dict],
    results_path: str = "./results",
) -> AggregateMetrics:
    """Run a single ablation variant across all benchmark tasks."""
    from iris.orchestrator import IRISOrchestrator
    from iris.core.objectives import TaskMetrics

    logger.info("Running variant: %s — %s", variant_name, variant_cfg["description"])

    policy_config: PolicyConfig = variant_cfg["policy"]
    store = ExperienceStore(store_path=f"./data/experience_store/{variant_name}")
    router = ModelRouter(primary_provider=os.getenv("IRIS_PRIMARY_PROVIDER", "ollama"))

    orchestrator = IRISOrchestrator(
        model_router=router,
        experience_store=store if variant_cfg["use_experience"] else ExperienceStore(store_path="./data/tmp_store"),
        policy_config=policy_config,
        variant=variant_name,
    )

    task_metrics: list[TaskMetrics] = []

    for i, task_data in enumerate(tasks):
        logger.info("[%s] Task %d/%d: %s", variant_name, i + 1, len(tasks),
                    task_data["task"][:60])
        try:
            result = await orchestrator.run(
                task=task_data["task"],
                task_type=task_data.get("task_type", "general"),
                constraints=task_data.get("constraints", {}),
            )
            metrics: TaskMetrics = result["metrics"]
            metrics.variant = variant_name
            task_metrics.append(metrics)
        except Exception as exc:
            logger.error("[%s] Task %d failed: %s", variant_name, i, exc)
            from iris.core.objectives import TaskMetrics
            task_metrics.append(TaskMetrics(
                task_id=task_data.get("task_id", f"task_{i}"),
                success=False, variant=variant_name
            ))

    aggregate = AggregateMetrics.from_metrics_list(task_metrics, variant_name, "ablation")
    reporter = MetricsReporter(results_path)
    paths = reporter.save(aggregate, task_metrics, f"ablation_progressive_{variant_name}")
    logger.info("[%s] Results saved: %s", variant_name, paths)
    return aggregate


@app.command()
def main(
    benchmark: str = typer.Option("custom", help="Benchmark: gsm8k|humaneval|gaia|custom"),
    n_tasks: int = typer.Option(10, help="Number of tasks per variant"),
    variants: str = typer.Option("all", help="Comma-separated variant names or 'all'"),
    results_path: str = typer.Option("./results", help="Output directory"),
):
    """Run the IRIS progressive ablation study (B0 → B8)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load tasks
    tasks = _load_tasks(benchmark, n_tasks)

    # Select variants
    if variants == "all":
        selected = list(VARIANTS.items())
    else:
        names = [v.strip() for v in variants.split(",")]
        selected = [(k, v) for k, v in VARIANTS.items() if k in names]

    # Run all variants
    async def _run_all():
        all_aggregates = []
        for variant_name, variant_cfg in selected:
            agg = await run_variant(variant_name, variant_cfg, tasks, results_path)
            all_aggregates.append(agg)
            _print_aggregate(agg)

        # Print comparison table
        print("\n" + "=" * 80)
        print("ABLATION COMPARISON TABLE")
        print("=" * 80)
        header = f"{'Variant':<28} {'Success':>8} {'Quality':>8} {'Tokens':>9} "
        header += f"{'Cost':>8} {'Latency':>8} {'Messages':>9} {'Composite':>10}"
        print(header)
        print("-" * 80)
        for agg in all_aggregates:
            row = (
                f"{agg.variant:<28} {agg.success_rate:>8.3f} {agg.avg_quality:>8.3f} "
                f"{agg.avg_tokens:>9.0f} {agg.avg_cost_usd:>8.5f} "
                f"{agg.avg_latency_s:>8.1f} {agg.avg_messages:>9.1f} "
                f"{agg.avg_composite:>10.4f}"
            )
            print(row)

    asyncio.run(_run_all())


def _load_tasks(benchmark: str, n_tasks: int) -> list[dict]:
    """Load benchmark tasks. Falls back to synthetic tasks if dataset unavailable."""
    if benchmark == "custom":
        return _synthetic_tasks(n_tasks)
    try:
        if benchmark == "gsm8k":
            from iris.benchmarks.gsm8k import GSM8KBenchmark
            return GSM8KBenchmark().load(n_tasks)
        elif benchmark == "humaneval":
            from iris.benchmarks.humaneval import HumanEvalBenchmark
            return HumanEvalBenchmark().load(n_tasks)
    except Exception as exc:
        logger.warning("Failed to load %s benchmark: %s. Using synthetic tasks.", benchmark, exc)
    return _synthetic_tasks(n_tasks)


def _synthetic_tasks(n: int) -> list[dict]:
    """Generate synthetic tasks for quick testing."""
    templates = [
        {"task": "Solve: What is 15% of 840?", "task_type": "math"},
        {"task": "Write a Python function to check if a number is prime.", "task_type": "code"},
        {"task": "Explain the key differences between supervised and unsupervised learning.", "task_type": "research"},
        {"task": "What are the main causes of the 2008 financial crisis?", "task_type": "research"},
        {"task": "Calculate the compound interest on $5000 at 6% annual rate for 3 years.", "task_type": "math"},
        {"task": "Write a Python class implementing a binary search tree with insert and search.", "task_type": "code"},
        {"task": "Summarize the key benefits of transformer architectures in NLP.", "task_type": "research"},
        {"task": "Solve the quadratic equation: 2x² + 5x - 3 = 0", "task_type": "math"},
        {"task": "Implement a rate limiter in Python using a token bucket algorithm.", "task_type": "code"},
        {"task": "Compare reinforcement learning approaches: Q-learning vs PPO.", "task_type": "research"},
    ]
    tasks = []
    for i in range(n):
        t = templates[i % len(templates)].copy()
        t["task_id"] = f"synthetic_{i:04d}"
        tasks.append(t)
    return tasks


def _print_aggregate(agg: AggregateMetrics) -> None:
    print(f"\n[{agg.variant}]")
    print(f"  Success:   {agg.success_rate:.1%}")
    print(f"  Quality:   {agg.avg_quality:.3f}")
    print(f"  Tokens:    {agg.avg_tokens:.0f}")
    print(f"  Latency:   {agg.avg_latency_s:.1f}s")
    print(f"  Messages:  {agg.avg_messages:.1f}")
    print(f"  Composite: {agg.avg_composite:.4f}")


if __name__ == "__main__":
    app()
