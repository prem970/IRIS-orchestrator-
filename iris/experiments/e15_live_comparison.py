"""
IRIS — E15: Matched live comparison without ground-truth feedback.

Systems: single (one call), iris_cascade, iris_team, langgraph.
Every system gets the same tasks, model and endpoint. The benchmark's gold answer or
hidden tests are used only to score the final output. All tokens are priced at one rate.
Results are appended per task, so an interrupted run resumes where it stopped.

    python -m iris.experiments.e15_live_comparison --n-gsm8k 100 --n-humaneval 164
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from iris.core.orchestration import ModelTier, StoppingMode
from iris.core.policy import PolicyConfig
from iris.experiments.e13_external_benchmarks_live import load_external_tasks
from iris.experiments.e14_live_framework_baselines import (
    _est_cost,
    _get_nvidia_config,
    _run_autogen_task,
    _run_crewai_task,
    _run_langgraph_task,
)
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter
from iris.orchestrator import IRISOrchestrator

MAX_TOKENS = 4096  # same output cap for every system
IRIS_MAX_OUTPUT_TOKENS: int | None = None  # None: the policy's own per-agent cap
SYSTEMS = ["single", "iris_cascade", "iris_team", "langgraph", "autogen", "crewai"]
FRAMEWORKS = {"langgraph": _run_langgraph_task, "autogen": _run_autogen_task,
              "crewai": _run_crewai_task}
# no usage telemetry from third-party frameworks
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
FIELDS = ["system", "benchmark", "task_id", "gt_correct", "total_tokens", "cost_usd",
          "latency_s", "llm_calls", "escalated", "verified", "error"]


def _iris(router: ModelRouter, mode: str) -> IRISOrchestrator:
    return IRISOrchestrator(
        model_router=router,
        experience_store=ExperienceStore(use_vector_db=False, persist_to_disk=False),
        policy_config=PolicyConfig(max_agents=3, use_experience=False, execution_mode=mode,
                                   stopping_mode=StoppingMode.CONFIDENCE,
                                   max_output_tokens=IRIS_MAX_OUTPUT_TOKENS),
    )


async def run_one(system: str, item: dict[str, Any], router: ModelRouter) -> dict[str, Any]:
    t0 = time.time()
    row = {"system": system, "benchmark": item["benchmark"], "task_id": item["task_id"],
           "gt_correct": 0, "total_tokens": 0, "cost_usd": 0.0, "llm_calls": 0,
           "escalated": 0, "verified": "", "error": ""}
    try:
        if system == "single":
            prompt = (
                "Solve the task. Be concise. Follow the task's output format exactly.\n\n"
                f"Task:\n{item['task']}"
            )
            resp = await router.get_provider(ModelTier.DEFAULT).complete(
                prompt, max_tokens=MAX_TOKENS, temperature=0.2)
            answer, pt, ct, calls = resp.content, resp.prompt_tokens, resp.completion_tokens, 1
        elif system in FRAMEWORKS:
            out = await FRAMEWORKS[system](item["task"], item["task_type"], *_get_nvidia_config(),
                                            max_tokens=MAX_TOKENS)
            answer, pt, ct, calls = out["answer"], out["prompt_tokens"], out["completion_tokens"], 3
        else:
            res = await _iris(router, system.removeprefix("iris_")).run(
                item["task"], task_type=item["task_type"], task_id=item["task_id"],
                split="test", persist_to_memory=False)
            ledger = res["cost_ledger"]
            answer, calls = res["answer"], res["llm_calls"]
            pt, ct = ledger["total_prompt_tokens"], ledger["total_completion_tokens"]
            row["escalated"] = int(res["escalated"])
            row["verified"] = int(res["verification"]["passed"])
            row["error"] = "; ".join(res["errors"])[:200]
            row["first_correct"] = int(item["oracle"](res["original_answer"]))
        row.update(answer=answer, gt_correct=int(item["oracle"](answer)), total_tokens=pt + ct,
                   cost_usd=round(_est_cost(pt, ct), 6), llm_calls=calls)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    row["latency_s"] = round(time.time() - t0, 2)
    return row


def _mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(rows: list[dict[str, Any]], baseline: str = "single") -> dict[str, Any]:
    """Per-system totals and paired comparisons on tasks where no system hit an error."""
    systems = list(dict.fromkeys(r["system"] for r in rows))
    table = {(r["system"], r["task_id"]): r for r in rows}
    tasks = [t for t in dict.fromkeys(r["task_id"] for r in rows)
             if all((s, t) in table and not table[s, t]["error"] for s in systems)]
    out: dict[str, Any] = {"n_paired_tasks": len(tasks), "n_rows_with_errors":
                           sum(1 for r in rows if r["error"]), "systems": {}}
    if not tasks:
        return out
    rng = random.Random(42)
    for s in systems:
        mine = [table[s, t] for t in tasks]
        entry = {
            "accuracy": round(sum(int(r["gt_correct"]) for r in mine) / len(mine), 4),
            "mean_tokens": round(sum(int(r["total_tokens"]) for r in mine) / len(mine), 1),
            "mean_latency_s": round(sum(float(r["latency_s"]) for r in mine) / len(mine), 2),
            "total_cost_usd": round(sum(float(r["cost_usd"]) for r in mine), 4),
            "escalation_rate": round(sum(int(r["escalated"]) for r in mine) / len(mine), 4),
        }
        checked = [r for r in mine if str(r.get("verified", "")) != ""]
        if checked:  # how good is the runtime check, judged by the ground truth
            cm = {k: sum(1 for r in checked if (int(r["verified"]), int(r["gt_correct"])) == v)
                  for k, v in {"tp": (1, 1), "fp": (1, 0), "fn": (0, 1), "tn": (0, 0)}.items()}
            cm["false_accept_rate"] = round(cm["fp"] / (cm["fp"] + cm["tn"]), 4) if cm["fp"] + cm["tn"] else None
            cm["false_reject_rate"] = round(cm["fn"] / (cm["fn"] + cm["tp"]), 4) if cm["fn"] + cm["tp"] else None
            entry["verifier"] = cm
        if s != baseline and baseline in systems:
            pairs = [(table[s, t], table[baseline, t]) for t in tasks]
            wins = sum(1 for a, b in pairs if int(a["gt_correct"]) > int(b["gt_correct"]))
            losses = sum(1 for a, b in pairs if int(a["gt_correct"]) < int(b["gt_correct"]))
            boots = sorted(
                sum(int(a["total_tokens"]) - int(b["total_tokens"]) for a, b in
                    (pairs[rng.randrange(len(pairs))] for _ in pairs)) / len(pairs)
                for _ in range(2000))
            entry[f"vs_{baseline}"] = {
                "only_this_correct": wins, "only_baseline_correct": losses,
                "mcnemar_p": round(_mcnemar_p(wins, losses), 4),
                "token_diff_ci95": [round(boots[49], 1), round(boots[1949], 1)],
            }
        out["systems"][s] = entry
    return out


async def main(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "e15_rows.csv"
    rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if not r["error"]]
    done = {(r["system"], r["task_id"]) for r in rows}

    router = ModelRouter(primary_provider="nvidia")
    model = router.get_provider(ModelTier.DEFAULT).model_name()
    stamp = out / "model.txt"
    if rows and stamp.exists() and stamp.read_text(encoding="utf-8") != model:
        raise SystemExit(f"{out} holds results for {stamp.read_text(encoding='utf-8')}, not {model}; use another --out-dir")
    stamp.write_text(model, encoding="utf-8")
    tasks = load_external_tasks(args.n_gsm8k, args.n_humaneval, args.seed)
    gate, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    # Fail now on a bad key or retired model, before spending hours on failed calls.
    await router.get_provider(ModelTier.DEFAULT).complete("Reply OK.", max_tokens=16)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

        async def job(system: str, item: dict[str, Any]) -> None:
            async with gate:
                row = await run_one(system, item, router)
            async with lock:
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(f"[{len(rows)}/{len(tasks) * len(args.systems)}] {system} {item['task_id']} "
                      f"ok={row['gt_correct']} tok={row['total_tokens']} {row['error']}", flush=True)

        await asyncio.gather(*[job(s, t) for t in tasks for s in args.systems
                               if (s, t["task_id"]) not in done])

    summary = {
        "model": router.get_provider(ModelTier.DEFAULT).model_name(),
        "seed": args.seed, "n_gsm8k": args.n_gsm8k, "n_humaneval": args.n_humaneval,
        "overall": summarize(rows),
        **{b: summarize([r for r in rows if r["benchmark"] == b]) for b in ("gsm8k", "humaneval")},
    }
    (out / "e15_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-gsm8k", type=int, default=25)
    p.add_argument("--n-humaneval", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    p.add_argument("--out-dir", default="./RESULT/live_e15")
    asyncio.run(main(p.parse_args()))
