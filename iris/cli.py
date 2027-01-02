"""IRIS — Command Line Interface"""
from __future__ import annotations
import asyncio
import logging
import os

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

app = typer.Typer(
    name="iris",
    help="IRIS: Experience-Guided Multi-Objective Orchestration Framework",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    task: str = typer.Argument(..., help="Task to execute"),
    task_type: str = typer.Option("general", "--type", "-t",
                                  help="Task type: math|code|research|web|general"),
    provider: str = typer.Option(
        None, "--provider", "-p", help="LLM provider: nvidia|ollama|openai|anthropic|google"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Run a single task through the IRIS orchestration pipeline."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    if provider:
        os.environ["IRIS_PRIMARY_PROVIDER"] = provider

    console.print(Panel.fit(
        f"[bold cyan]IRIS[/bold cyan] — Orchestrating task...\n[dim]{task[:100]}[/dim]",
        border_style="cyan"
    ))

    async def _run():
        from iris.orchestrator import IRISOrchestrator
        orch = IRISOrchestrator()
        result = await orch.run(task=task, task_type=task_type)
        return result

    result = asyncio.run(_run())

    # Display results
    console.print(Panel(
        result["answer"],
        title="[green]Answer[/green]",
        border_style="green",
    ))

    metrics = result["metrics"]
    orch_info = result["orchestration"]
    verif = result["verification"]

    table = Table(title="Orchestration Summary", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Agents Used", ", ".join(orch_info["agents"]))
    table.add_row("Topology", orch_info["topology"])
    table.add_row("Rounds", str(orch_info["rounds"]))
    table.add_row("Total Tokens", str(metrics.total_tokens))
    table.add_row("Latency", f"{metrics.latency_seconds:.2f}s")
    table.add_row("Messages", str(metrics.total_messages))
    table.add_row("Composite Score", f"{metrics.composite_score:.4f}")
    table.add_row("Verification", "[PASS]" if verif["passed"] else "[FAIL]")
    table.add_row("Confidence", f"{verif['confidence']:.2f}")

    console.print(table)


def _free_port(port: int) -> None:
    """Helper to free a port if it is already in use."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", port)) != 0:
            return

    try:
        if os.name == "nt":
            import subprocess
            out = subprocess.check_output(
                f"netstat -ano | findstr LISTENING | findstr :{port}",
                shell=True,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in out.strip().splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    pid = parts[-1]
                    if pid.isdigit() and int(pid) > 0 and int(pid) != os.getpid():
                        subprocess.run(
                            f"taskkill /F /PID {pid}",
                            shell=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
        else:
            import subprocess
            subprocess.run(
                f"fuser -k {port}/tcp",
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception as exc:
        logging.warning("Could not automatically free port %d: %s", port, exc)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
):
    """Start the IRIS API server for the dashboard."""
    import uvicorn
    _free_port(port)
    console.print(f"[cyan]Starting IRIS API server on http://{host}:{port}[/cyan]")
    uvicorn.run("iris.api.main:app", host=host, port=port, reload=reload)


@app.command()
def experiment(
    exp_type: str = typer.Argument("progressive",
                                   help="Experiment: progressive|component|experience|communication|stopping|resources"),
    benchmark: str = typer.Option("custom", "--benchmark", "-b"),
    n_tasks: int = typer.Option(10, "--n-tasks", "-n"),
    results_path: str = typer.Option("./results", "--results", "-o"),
):
    """Run an ablation experiment."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    console.print(f"[cyan]Running {exp_type} ablation experiment on {benchmark} ({n_tasks} tasks)[/cyan]")

    from iris.experiments.ablation_progressive import _load_tasks
    tasks = _load_tasks(benchmark, n_tasks)

    async def _run():
        if exp_type == "progressive":
            from iris.experiments.ablation_progressive import run_variant, VARIANTS
            for v_name, v_cfg in VARIANTS.items():
                await run_variant(v_name, v_cfg, tasks, results_path)
        elif exp_type == "component":
            from iris.experiments.ablation_component import run_component_ablation
            await run_component_ablation(tasks, results_path)
        elif exp_type == "experience":
            from iris.experiments.ablation_experience import run_experience_ablation
            await run_experience_ablation(tasks, results_path)
        elif exp_type == "communication":
            from iris.experiments.ablation_communication import run_comm_ablation
            await run_comm_ablation(tasks, results_path)
        elif exp_type == "stopping":
            from iris.experiments.ablation_stopping import run_stopping_ablation
            await run_stopping_ablation(tasks, results_path)
        elif exp_type == "resources":
            from iris.experiments.ablation_resources import run_resource_ablation
            await run_resource_ablation(tasks, results_path)
        else:
            console.print(f"[red]Unknown experiment type: {exp_type}[/red]")

    asyncio.run(_run())
    console.print(f"[green]Results saved to {results_path}[/green]")


@app.command()
def memory(
    action: str = typer.Argument("stats", help="stats|list|search|clear"),
    query: str = typer.Option("", "--query", "-q", help="Search query"),
):
    """Inspect the experience memory store."""
    async def _run():
        from iris.memory.store import ExperienceStore
        store = ExperienceStore(
            store_path=os.getenv("IRIS_EXPERIENCE_STORE_PATH", "./data/experience_store")
        )
        if action == "stats":
            stats = store.stats()
            table = Table(title="Experience Memory Stats", box=box.ROUNDED)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")
            for k, v in stats.items():
                table.add_row(str(k), str(v))
            console.print(table)
        elif action == "list":
            traces = await store.get_all()
            traces.sort(key=lambda t: t.created_at, reverse=True)
            for t in traces[:10]:
                console.print(f"[dim]{t.trace_id[:8]}[/dim] [{t.task_type}] "
                               f"{'✓' if t.success else '✗'} "
                               f"score={t.composite_score:.3f} — {t.task_description[:60]}")
        elif action == "search" and query:
            results = await store.search_by_text(query, top_k=5)
            for trace, score in results:
                console.print(f"[cyan]{score:.3f}[/cyan] — {trace.task_description[:80]}")
    asyncio.run(_run())


if __name__ == "__main__":
    app()
