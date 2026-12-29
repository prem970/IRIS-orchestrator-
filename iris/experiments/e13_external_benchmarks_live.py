"""
IRIS — E13: Live External Benchmark Evaluation (GSM8K & HumanEval)

Loads genuine external benchmark items via HuggingFace `datasets`:
  - GSM8K    (`openai/gsm8k`, config `main`, split `test`)
  - HumanEval (`openai/openai_humaneval`, split `test`)

Executes real multi-agent `IRISOrchestrator.run()` against a live LLM provider
with deterministic verification wired into the runtime and independent
programmatic correctness oracles (exact numeric answer for GSM8K; official
`check(entry_point)` unit-test execution in an isolated subprocess for HumanEval).

Usage:
    python -u -m iris.experiments.e13_external_benchmarks_live \
        --provider nvidia --n-gsm8k 10 --n-humaneval 10 --out-dir ./RESULT/live_external
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iris.core.orchestration import ModelTier, StoppingMode
from iris.core.policy import PolicyConfig
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter
from iris.orchestrator import IRISOrchestrator


def _extract_gsm8k_gold(answer_text: str) -> float:
    m = re.search(r"####\s*(-?[\d,]+\.?\d*)", answer_text)
    if not m:
        raise ValueError(f"Could not extract GSM8K gold answer from: {answer_text[:80]!r}")
    return float(m.group(1).replace(",", ""))


def _extract_last_number(text: str) -> float | None:
    m = re.search(r"FINAL[_\s]*ANSWER\s*[:=]\s*\$?(-?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    m_hash = re.search(r"####\s*\$?(-?\d[\d,]*\.?\d*)", text)
    if m_hash:
        try:
            return float(m_hash.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def _math_oracle(expected: float, tol: float = 0.01) -> Callable[[str], bool]:
    def _check(answer: str) -> bool:
        val = _extract_last_number(answer)
        return val is not None and abs(val - expected) <= tol
    return _check


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        code_blocks = [b for b in blocks if ("def " in b or "class " in b)]
        return max(code_blocks or blocks, key=len)
    return text


def _humaneval_oracle(prompt: str, test_code: str, entry_point: str, timeout_s: float = 6.0) -> Callable[[str], bool]:
    def _check(answer: str) -> bool:
        code = _extract_python_code(answer)
        # If the model only emitted the function body or omitted helper imports, prepend prompt safely
        if f"def {entry_point}" not in code:
            candidate = f"{prompt}\n{code}"
        else:
            # Keep imports/typing from prompt if missing in code
            header_lines = [
                ln for ln in prompt.splitlines()
                if ln.startswith(("from ", "import "))
            ]
            candidate = "\n".join(header_lines) + "\n\n" + code if header_lines else code
        full_src = f"{candidate}\n\n{test_code}\n\ncheck({entry_point})\nprint('ORACLE_PASS')\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(full_src)
            tmp_path = Path(tmp.name)
        try:
            res = subprocess.run(
                [sys.executable, str(tmp_path)],
                capture_output=True, text=True, timeout=timeout_s,
            )
            return res.returncode == 0 and "ORACLE_PASS" in res.stdout
        except Exception:
            return False
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
    return _check


def load_external_tasks(n_gsm8k: int = 10, n_humaneval: int = 10, seed: int = 42) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    if n_gsm8k > 0:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        indices = sorted(rng.sample(range(len(ds_gsm)), min(n_gsm8k, len(ds_gsm))))
        for idx in indices:
            ex = ds_gsm[idx]
            gold = _extract_gsm8k_gold(ex["answer"])
            tasks.append({
                "task_id": f"gsm8k_{idx}",
                "benchmark": "gsm8k",
                "task_type": "math",
                "task": (
                    f"{ex['question'].strip()}\n\n"
                    "Solve step by step and end with `FINAL_ANSWER: <number>`."
                ),
                "expected_math": gold,
                "unit_tests": None,
                "oracle": _math_oracle(gold, tol=0.01),
            })

    if n_humaneval > 0:
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        indices = sorted(rng.sample(range(len(ds_he)), min(n_humaneval, len(ds_he))))
        for idx in indices:
            ex = ds_he[idx]
            entry = ex["entry_point"]
            prompt_src = ex["prompt"]
            test_src = ex["test"]
            # Provide unit test string for deterministic verification inside orchestrator
            full_test_str = f"{test_src}\ncheck({entry})"
            tasks.append({
                "task_id": ex["task_id"].replace("/", "_").lower(),
                "benchmark": "humaneval",
                "task_type": "code",
                "task": (
                    "Complete the following Python function according to its docstring. "
                    "Output a single ```python code block containing the complete function "
                    "and any required imports.\n\n"
                    f"```python\n{prompt_src.rstrip()}\n```"
                ),
                "expected_math": None,
                "unit_tests": [full_test_str],
                "oracle": _humaneval_oracle(prompt_src, test_src, entry),
            })

    return tasks


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_tasks": 0}
    tp = sum(1 for r in rows if r["verif_passed"] and r["gt_correct"])
    fp = sum(1 for r in rows if r["verif_passed"] and not r["gt_correct"])
    fn = sum(1 for r in rows if not r["verif_passed"] and r["gt_correct"])
    tn = sum(1 for r in rows if not r["verif_passed"] and not r["gt_correct"])
    n_correct = sum(r["gt_correct"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n_tasks": n,
        "gt_correct_count": n_correct,
        "gt_accuracy": round(n_correct / n, 4),
        "total_cost_usd": round(total_cost, 6),
        "qce_live": round(n_correct / max(total_cost, 1e-9), 2),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "verifier_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "verifier_precision": round(prec, 4),
        "verifier_recall": round(rec, 4),
        "verifier_f1": round(f1, 4),
        "false_acceptance_rate": round(fp / max(fp + tn, 1), 4) if (fp + tn) > 0 else None,
        "false_rejection_rate": round(fn / max(fn + tp, 1), 4) if (fn + tp) > 0 else None,
        "errors": sum(1 for r in rows if r.get("error")),
    }


async def run_external_benchmarks(
    provider: str = "nvidia",
    n_gsm8k: int = 10,
    n_humaneval: int = 10,
    seed: int = 42,
    out_dir: str = "./RESULT/live_external",
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tasks = load_external_tasks(n_gsm8k=n_gsm8k, n_humaneval=n_humaneval, seed=seed)
    router = ModelRouter(primary_provider=provider)
    model_name = router.get_provider(ModelTier.DEFAULT).model_name()
    store = ExperienceStore(use_vector_db=False, persist_to_disk=False)
    policy_cfg = PolicyConfig(
        max_agents=3,
        joint_optimization=True,
        optimization_mode="pareto_nsga2",
        use_experience=False,
        stopping_mode=StoppingMode.CONFIDENCE,
    )
    orch = IRISOrchestrator(
        model_router=router,
        experience_store=store,
        policy_config=policy_cfg,
        await_persistence=True,
    )

    rows: list[dict[str, Any]] = []
    for i, item in enumerate(tasks, 1):
        t0 = time.time()
        print(f"[E13 {i}/{len(tasks)}] {item['benchmark']}:{item['task_id']}...", flush=True)
        try:
            res = await orch.run(
                task=item["task"],
                task_type=item["task_type"],
                task_id=item["task_id"],
                split="test",
                allowed_splits={"train"},
                persist_to_memory=False,
                correctness_oracle=item["oracle"],
                unit_tests=item["unit_tests"],
                expected_math=item["expected_math"],
            )
            m = res["metrics"]
            gt = bool(res["ground_truth_correct"])
            vp = bool(res["verification"]["passed"])
            row = {
                "benchmark": item["benchmark"],
                "task_id": item["task_id"],
                "task_type": item["task_type"],
                "provider": provider,
                "model": model_name,
                "seed": seed,
                "gt_correct": int(gt),
                "verif_passed": int(vp),
                "verif_confidence": round(float(res["verification"]["confidence"]), 4),
                "total_tokens": int(m.total_tokens),
                "cost_usd": round(float(m.cost_usd), 6),
                "latency_s": round(time.time() - t0, 2),
                "agents": ",".join(res["orchestration"]["agents"]),
                "topology": res["orchestration"]["topology"],
                "rounds": int(res["orchestration"]["rounds"]),
                "recovery_attempts": int(res["verification"]["recovery_attempts"]),
                "error": "",
            }
            print(
                f"  -> gt={gt} verif={vp} tokens={row['total_tokens']} "
                f"cost=${row['cost_usd']:.5f} lat={row['latency_s']:.1f}s recov={row['recovery_attempts']}",
                flush=True,
            )
        except Exception as exc:
            row = {
                "benchmark": item["benchmark"],
                "task_id": item["task_id"],
                "task_type": item["task_type"],
                "provider": provider,
                "model": model_name,
                "seed": seed,
                "gt_correct": 0,
                "verif_passed": 0,
                "verif_confidence": 0.0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "latency_s": round(time.time() - t0, 2),
                "agents": "",
                "topology": "",
                "rounds": 0,
                "recovery_attempts": 0,
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }
            print(f"  -> ERROR: {row['error']}", flush=True)
        rows.append(row)

    summary = {
        "status": "completed",
        "experiment": "E13_external_benchmarks_live",
        "provider": provider,
        "model": model_name,
        "seed": seed,
        "datasets": {
            "gsm8k": "openai/gsm8k (main, test)",
            "humaneval": "openai/openai_humaneval (test)",
        },
        "overall": _summarize_subset(rows),
        "gsm8k": _summarize_subset([r for r in rows if r["benchmark"] == "gsm8k"]),
        "humaneval": _summarize_subset([r for r in rows if r["benchmark"] == "humaneval"]),
        "rows": rows,
    }

    (out_path / "e13_external_benchmarks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        with open(out_path / "e13_external_benchmarks.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider", type=str, default="nvidia")
    p.add_argument("--n-gsm8k", type=int, default=10)
    p.add_argument("--n-humaneval", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="./RESULT/live_external")
    args = p.parse_args()
    out = asyncio.run(run_external_benchmarks(args.provider, args.n_gsm8k, args.n_humaneval, args.seed, args.out_dir))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
