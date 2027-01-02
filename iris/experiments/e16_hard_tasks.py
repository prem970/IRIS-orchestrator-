"""
IRIS — E16: hard mathematics tasks, where one agent often fails.

Tasks: AIME 1983-2024 problems numbered 8 or higher, then MATH level-5 test problems with a
numeric answer. Both are shuffled with a fixed seed and interleaved, so that a partial run is
still a representative sample. Every system gets the same model and output cap.

The run waits out rate limits and resumes from the saved rows:
    python -m iris.experiments.e16_hard_tasks
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

from iris.core.orchestration import ModelTier
from iris.experiments import e15_live_comparison as e15
from iris.models.router import ModelRouter
from iris.verification.engine import extract_final_number

SYSTEMS = ["single", "single_sc3", "iris_cascade", "iris_team", "langgraph"]
FIELDS = e15.FIELDS + ["first_correct", "answer"]
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus"]
PROMPT = "{q}\n\nSolve step by step and end with `FINAL_ANSWER: <number>`."


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def _boxed(solution: str) -> str:
    """Content of the last \\boxed{...}, braces balanced."""
    start = solution.rfind("\\boxed{")
    if start < 0:
        return ""
    depth, out = 1, []
    for ch in solution[start + 7:]:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth == 0:
            break
        out.append(ch)
    return "".join(out)


def _task(task_id: str, benchmark: str, question: str, gold: float) -> dict[str, Any]:
    def oracle(answer: str) -> bool:
        got = extract_final_number(answer or "")
        return got is not None and abs(got - gold) <= 1e-6
    return {"task_id": task_id, "benchmark": benchmark, "task_type": "math",
            "task": PROMPT.format(q=question.strip()), "oracle": oracle}


def load_hard_tasks(seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    aime = []
    for ex in load_dataset("di-zhang-fdu/AIME_1983_2024", split="train"):
        gold = _number(str(ex["Answer"]))
        if gold is not None and int(ex["Problem Number"]) >= 8:
            aime.append(_task(f"aime_{ex['ID']}", "aime", ex["Question"], gold))
    math5 = []
    for subject in SUBJECTS:
        for i, ex in enumerate(load_dataset("EleutherAI/hendrycks_math", subject, split="test")):
            gold = _number(_boxed(ex["solution"]))
            if ex["level"] == "Level 5" and gold is not None:
                math5.append(_task(f"math5_{subject}_{i}", "math5", ex["problem"], gold))
    rng.shuffle(aime)
    rng.shuffle(math5)
    mixed = [t for pair in zip(aime, math5) for t in pair]
    longer = aime if len(aime) > len(math5) else math5
    return mixed + longer[min(len(aime), len(math5)):]


async def _self_consistency(item: dict[str, Any], router: ModelRouter) -> dict[str, Any]:
    """Baseline at a comparable budget: three independent attempts, majority answer."""
    t0 = time.time()
    provider = router.get_provider(ModelTier.DEFAULT)
    prompt = ("Solve the task. Be concise. Follow the task's output format exactly.\n\n"
              f"Task:\n{item['task']}")
    row = {"system": "single_sc3", "benchmark": item["benchmark"], "task_id": item["task_id"],
           "gt_correct": 0, "total_tokens": 0, "cost_usd": 0.0, "llm_calls": 3,
           "escalated": 0, "verified": "", "error": ""}
    try:
        replies = [await provider.complete(prompt, max_tokens=e15.MAX_TOKENS, temperature=0.7)
                   for _ in range(3)]
        numbers = [extract_final_number(r.content) for r in replies]
        counts = collections.Counter(n for n in numbers if n is not None)
        best = counts.most_common(1)[0][0] if counts else None
        answer = replies[numbers.index(best)].content if best is not None else replies[0].content
        pt = sum(r.prompt_tokens for r in replies)
        ct = sum(r.completion_tokens for r in replies)
        row.update(answer=answer, first_correct=int(item["oracle"](replies[0].content)),
                   gt_correct=int(item["oracle"](answer)), total_tokens=pt + ct,
                   cost_usd=round(e15._est_cost(pt, ct), 6))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
    row["latency_s"] = round(time.time() - t0, 2)
    return row


async def _run(system: str, item: dict[str, Any], router: ModelRouter) -> dict[str, Any]:
    if system == "single_sc3":
        return await _self_consistency(item, router)
    row = await e15.run_one(system, item, router)
    # A reply cut off by the output cap is a failure of that system, not a reason to drop the task.
    parts = [p for p in row["error"].split("; ") if p]
    if parts and all(p.endswith("empty model response") for p in parts):
        row["error"] = ""
    return row


def _write_summary(out: Path, rows: list[dict[str, Any]], model: str) -> None:
    summary: dict[str, Any] = {"model": model, "max_output_tokens": e15.MAX_TOKENS,
                               "overall": e15.summarize(rows)}
    for bench in ("aime", "math5"):
        summary[bench] = e15.summarize([r for r in rows if r["benchmark"] == bench])
    # What the escalation did, judged against the first answer of the same run.
    done = [r for r in rows if r["system"] == "iris_cascade" and not r["error"]
            and str(r.get("first_correct", "")) != ""]
    first_wrong = [r for r in done if not int(r["first_correct"])]
    summary["cascade"] = {
        "runs": len(done),
        "first_answer_wrong": len(first_wrong),
        "wrong_detected": sum(int(r["escalated"]) for r in first_wrong),
        "wrong_repaired": sum(int(r["gt_correct"]) for r in first_wrong),
        "right_broken": sum(1 for r in done if int(r["first_correct"]) and not int(r["gt_correct"])),
    }
    (out / "e16_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


async def run_pass(args: argparse.Namespace, tasks: list[dict[str, Any]]) -> int:
    """One pass over the unfinished (task, system) pairs. Returns how many are still unfinished."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e16_rows.csv"
    rows: list[dict[str, Any]] = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if not r["error"]]
    done = {(r["system"], r["task_id"]) for r in rows}
    todo = [(s, t) for t in tasks for s in args.systems if (s, t["task_id"]) not in done]
    router = ModelRouter(primary_provider="nvidia")
    model = router.get_provider(ModelTier.DEFAULT).model_name()
    await router.get_provider(ModelTier.DEFAULT).complete("Reply OK.", max_tokens=256)

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        queue = iter(todo)
        failures = 0

        async def worker() -> None:
            nonlocal failures
            for system, item in queue:
                row = await _run(system, item, router)
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(f"[{len(rows)}] {system} {item['task_id']} ok={row['gt_correct']} "
                      f"tok={row['total_tokens']} {row['error'][:80]}", flush=True)
                if len(rows) % 25 == 0:
                    _write_summary(out, rows, model)
                failures = failures + 1 if row["error"] else 0
                if failures >= 8:  # the service is refusing: stop and wait
                    return

        await asyncio.gather(*[worker() for _ in range(args.concurrency)])
    _write_summary(out, rows, model)
    good = sum(1 for r in rows if not r["error"])
    return len(tasks) * len(args.systems) - good


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--limit", type=int, default=0, help="number of tasks; 0 means all")
    p.add_argument("--max-hours", type=float, default=48.0)
    p.add_argument("--wait-minutes", type=float, default=10.0)
    p.add_argument("--out-dir", default="./RESULT/live_e16")
    args = p.parse_args()

    e15.MAX_TOKENS = args.max_tokens
    e15.IRIS_MAX_OUTPUT_TOKENS = args.max_tokens
    tasks = load_hard_tasks()
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} tasks: {collections.Counter(t['benchmark'] for t in tasks)}", flush=True)
    deadline = time.time() + args.max_hours * 3600
    while time.time() < deadline:
        try:
            left = asyncio.run(run_pass(args, tasks))
        except Exception as exc:
            print(f"{time.strftime('%H:%M')} service unavailable: {str(exc)[:120]}", flush=True)
            left = -1
        if left == 0:
            print("all runs finished", flush=True)
            return
        print(f"{time.strftime('%H:%M')} waiting {args.wait_minutes} min", flush=True)
        time.sleep(args.wait_minutes * 60)


if __name__ == "__main__":
    main()
