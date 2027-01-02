"""
IRIS — E14: Live External Framework Baselines (LangGraph, AutoGen, CrewAI)

Executes genuine multi-agent runs using the ACTUAL installed packages:
  - LangGraph  (StateGraph: Planner -> Solver -> Reviewer)
  - AutoGen    (autogen_agentchat RoundRobinGroupChat: Planner, Solver, Reviewer)
  - CrewAI     (Crew sequential process: Planner, Solver, Reviewer — if installed)

All frameworks receive:
  - The EXACT same tasks (`e9_ground_truth_live.ORACLE_TASKS`, or subset `--n-tasks`)
  - The EXACT same live model (`nvidia/nemotron-3.5-super-vl-120b-a12b`) and endpoint
  - The EXACT same independent programmatic correctness oracles
  - The EXACT same shared `CostLedger` pricing rates (`2026-12-v1`, `ModelTier.STRONG`)

Saves raw per-task results and framework versions to `<out_dir>/e14_live_frameworks.{json,csv}`.
Never fabricates results; if a framework package is unavailable or raises an error,
it is recorded honestly with its exact error string.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iris.core.cost_accounting import DEFAULT_TIER_PRICING_PER_1K, PRICING_VERSION
from iris.core.orchestration import ModelTier
from iris.experiments.e9_ground_truth_live import ORACLE_TASKS


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not_installed"


def _est_cost(prompt_tokens: int, completion_tokens: int, tier: ModelTier = ModelTier.STRONG) -> float:
    p_rate, c_rate = DEFAULT_TIER_PRICING_PER_1K.get(tier, (0.006, 0.009))
    return (prompt_tokens / 1000.0) * p_rate + (completion_tokens / 1000.0) * c_rate


def _get_nvidia_config() -> tuple[str, str, str]:
    api_key = os.getenv("NVIDIA_API_KEY", "")
    base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
    model = os.getenv("NVIDIA_DEFAULT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY environment variable is required.")
    return api_key, base_url, model


async def _run_langgraph_task(task: str, task_type: str, api_key: str, base_url: str, model: str,
                              max_tokens: int = 1536) -> dict[str, Any]:
    from typing import TypedDict
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, StateGraph

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.2,
        max_tokens=max_tokens,
        timeout=120,
    )

    class GraphState(TypedDict):
        task: str
        plan: str
        draft: str
        final: str
        prompt_tokens: int
        completion_tokens: int

    def _add_usage(resp, pt: int, ct: int) -> tuple[int, int]:
        meta = getattr(resp, "usage_metadata", None) or {}
        if meta:
            return pt + int(meta.get("input_tokens", 0)), ct + int(meta.get("output_tokens", 0))
        return pt + 150, ct + len(str(resp.content).split()) * 4 // 3

    async def planner(state: GraphState) -> dict[str, Any]:
        r = await llm.ainvoke(f"Briefly plan how to solve this {task_type} task:\n{state['task']}")
        pt, ct = _add_usage(r, state["prompt_tokens"], state["completion_tokens"])
        return {"plan": str(r.content), "prompt_tokens": pt, "completion_tokens": ct}

    async def solver(state: GraphState) -> dict[str, Any]:
        r = await llm.ainvoke(
            f"Solve the task following this plan.\nPlan:\n{state['plan']}\n\nTask:\n{state['task']}"
        )
        pt, ct = _add_usage(r, state["prompt_tokens"], state["completion_tokens"])
        return {"draft": str(r.content), "prompt_tokens": pt, "completion_tokens": ct}

    async def reviewer(state: GraphState) -> dict[str, Any]:
        r = await llm.ainvoke(
            "Review the solution for correctness. If correct, output the clean final solution "
            "(keeping `FINAL_ANSWER: <number>` or the single ```python code block). If wrong, fix it.\n\n"
            f"Task:\n{state['task']}\n\nDraft:\n{state['draft']}"
        )
        pt, ct = _add_usage(r, state["prompt_tokens"], state["completion_tokens"])
        return {"final": str(r.content), "prompt_tokens": pt, "completion_tokens": ct}

    g = StateGraph(GraphState)
    g.add_node("planner", planner)
    g.add_node("solver", solver)
    g.add_node("reviewer", reviewer)
    g.set_entry_point("planner")
    g.add_edge("planner", "solver")
    g.add_edge("solver", "reviewer")
    g.add_edge("reviewer", END)
    app = g.compile()

    out = await app.ainvoke({"task": task, "plan": "", "draft": "", "final": "", "prompt_tokens": 0, "completion_tokens": 0})
    return {
        "answer": out["final"],
        "prompt_tokens": out["prompt_tokens"],
        "completion_tokens": out["completion_tokens"],
    }


async def _run_autogen_task(task: str, task_type: str, api_key: str, base_url: str, model: str,
                              max_tokens: int = 1536) -> dict[str, Any]:
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.conditions import MaxMessageTermination
    from autogen_agentchat.teams import RoundRobinGroupChat
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    client = OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "family": "unknown",
            "structured_output": False,
        },
        max_tokens=max_tokens,
        temperature=0.2,
        timeout=120,
    )
    try:
        planner = AssistantAgent(
            name="planner",
            model_client=client,
            system_message=f"Briefly plan how to solve this {task_type} task. Keep it concise.",
        )
        solver = AssistantAgent(
            name="solver",
            model_client=client,
            system_message="Solve the task accurately. End math with FINAL_ANSWER: <number>; output code in one ```python block.",
        )
        reviewer = AssistantAgent(
            name="reviewer",
            model_client=client,
            system_message="Review and output the final verified solution (preserve FINAL_ANSWER: <number> or the single ```python block).",
        )
        team = RoundRobinGroupChat(
            [planner, solver, reviewer],
            termination_condition=MaxMessageTermination(max_messages=4),
        )
        result = await team.run(task=task)
        pt = ct = 0
        final_text = ""
        for msg in result.messages:
            usage = getattr(msg, "models_usage", None)
            if usage:
                pt += int(getattr(usage, "prompt_tokens", 0) or 0)
                ct += int(getattr(usage, "completion_tokens", 0) or 0)
            content = getattr(msg, "content", "")
            if isinstance(content, str) and content.strip():
                final_text = content
        if pt == 0 and ct == 0:
            pt = len(task.split()) * 4
            ct = len(final_text.split()) * 4 // 3
        return {"answer": final_text, "prompt_tokens": pt, "completion_tokens": ct}
    finally:
        await client.close()


async def _run_crewai_task(task: str, task_type: str, api_key: str, base_url: str, model: str,
                              max_tokens: int = 1536) -> dict[str, Any]:
    from crewai import Agent, Crew, LLM, Process, Task

    def _sync() -> dict[str, Any]:
        llm = LLM(
            model=f"openai/{model}",
            api_key=api_key,
            base_url=base_url,
            temperature=0.2,
            max_tokens=max_tokens,
        )
        planner = Agent(
            role="Planner",
            goal=f"Plan how to solve the {task_type} task accurately.",
            backstory="Concise technical planner.",
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        solver = Agent(
            role="Solver",
            goal="Produce the exact solution.",
            backstory="Expert engineer and mathematician.",
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        reviewer = Agent(
            role="Reviewer",
            goal="Verify and emit the clean final answer.",
            backstory="Strict code and math reviewer.",
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        t1 = Task(description=f"Briefly plan this {task_type} task:\n{task}", expected_output="A short step-by-step plan.", agent=planner)
        t2 = Task(description=f"Solve the task:\n{task}", expected_output="Solution ending with FINAL_ANSWER: <number> or a single ```python block.", agent=solver, context=[t1])
        t3 = Task(description="Verify correctness and output ONLY the final solution preserving FINAL_ANSWER: <number> or the single ```python block.", expected_output="Verified final answer.", agent=reviewer, context=[t2])
        crew = Crew(agents=[planner, solver, reviewer], tasks=[t1, t2, t3], process=Process.sequential, verbose=False)
        out = crew.kickoff()
        answer = str(getattr(out, "raw", out))
        usage = getattr(out, "token_usage", None)
        if usage is not None:
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
        else:
            pt = len(task.split()) * 4
            ct = len(answer.split()) * 4 // 3
        return {"answer": answer, "prompt_tokens": pt, "completion_tokens": ct}

    return await asyncio.to_thread(_sync)


async def run_framework_baselines(
    frameworks: list[str],
    n_tasks: int = 6,
    out_dir: str = "./RESULT/live_frameworks_e14",
) -> dict[str, Any]:
    api_key, base_url, model = _get_nvidia_config()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Balanced subset across math and code when n_tasks < len(ORACLE_TASKS)
    math_tasks = [t for t in ORACLE_TASKS if t["task_type"] == "math"]
    code_tasks = [t for t in ORACLE_TASKS if t["task_type"] == "code"]
    selected: list[dict[str, Any]] = []
    half = n_tasks // 2
    selected.extend(math_tasks[:half])
    selected.extend(code_tasks[: n_tasks - len(selected)])

    runners = {
        "langgraph": _run_langgraph_task,
        "autogen": _run_autogen_task,
        "crewai": _run_crewai_task,
    }
    versions = {
        "langgraph": _pkg_version("langgraph"),
        "langchain_openai": _pkg_version("langchain-openai"),
        "autogen_agentchat": _pkg_version("autogen-agentchat"),
        "autogen_ext": _pkg_version("autogen-ext"),
        "crewai": _pkg_version("crewai"),
    }

    rows: list[dict[str, Any]] = []
    per_fw: dict[str, Any] = {}

    for fw in frameworks:
        if fw not in runners:
            print(f"[E14] Skipping unknown framework: {fw}", flush=True)
            continue
        runner = runners[fw]
        fw_rows: list[dict[str, Any]] = []
        for i, item in enumerate(selected, 1):
            t0 = time.time()
            print(f"[E14 {fw} {i}/{len(selected)}] {item['task_id']} ({item['task_type']})...", flush=True)
            try:
                out = await runner(item["task"], item["task_type"], api_key, base_url, model)
                pt = int(out["prompt_tokens"])
                ct = int(out["completion_tokens"])
                cost = _est_cost(pt, ct, ModelTier.STRONG)
                gt = bool(item["oracle"](out["answer"]))
                row = {
                    "framework": fw,
                    "model": model,
                    "task_id": item["task_id"],
                    "task_type": item["task_type"],
                    "gt_correct": int(gt),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "cost_usd": round(cost, 6),
                    "latency_s": round(time.time() - t0, 2),
                    "pricing_version": PRICING_VERSION,
                    "error": "",
                }
                print(
                    f"  -> gt={gt} tokens={pt+ct} cost=${cost:.5f} lat={row['latency_s']:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                row = {
                    "framework": fw,
                    "model": model,
                    "task_id": item["task_id"],
                    "task_type": item["task_type"],
                    "gt_correct": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_s": round(time.time() - t0, 2),
                    "pricing_version": PRICING_VERSION,
                    "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                }
                print(f"  -> ERROR: {row['error']}", flush=True)
            rows.append(row)
            fw_rows.append(row)

        n = len(fw_rows)
        nc = sum(r["gt_correct"] for r in fw_rows)
        tc = sum(r["cost_usd"] for r in fw_rows)
        per_fw[fw] = {
            "n_tasks": n,
            "gt_correct_count": nc,
            "gt_accuracy": round(nc / max(n, 1), 4),
            "total_cost_usd": round(tc, 6),
            "qce_live": round(nc / max(tc, 1e-9), 2),
            "avg_latency_s": round(sum(r["latency_s"] for r in fw_rows) / max(n, 1), 2),
            "total_tokens": sum(r["total_tokens"] for r in fw_rows),
            "errors": sum(1 for r in fw_rows if r["error"]),
        }

    summary = {
        "status": "completed",
        "experiment": "E14_live_framework_baselines",
        "provider": "nvidia",
        "model": model,
        "pricing_version": PRICING_VERSION,
        "framework_versions": versions,
        "n_tasks_per_framework": len(selected),
        "task_ids": [t["task_id"] for t in selected],
        "frameworks": per_fw,
        "rows": rows,
    }
    (out_path / "e14_live_frameworks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        with open(out_path / "e14_live_frameworks.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frameworks", nargs="+", default=["langgraph", "autogen", "crewai"])
    p.add_argument("--n-tasks", type=int, default=6)
    p.add_argument("--out-dir", type=str, default="./RESULT/live_frameworks_e14")
    args = p.parse_args()
    out = asyncio.run(run_framework_baselines(args.frameworks, args.n_tasks, args.out_dir))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
