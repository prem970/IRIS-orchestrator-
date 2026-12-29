"""
IRIS — Live Ground-Truth Oracle Evaluation (No LLM-Judge Ceiling Bias)

Executes real multi-agent IRIS runs against a live LLM provider using
10 tasks with exact, independent programmatic correctness oracles:
  - 5 multi-step math tasks   (exact numerical answer extraction)
  - 5 Python coding tasks     (real unit-test execution in isolated subprocess)

Measures TRUE ground-truth correctness separately from IRIS verifier approval
(TP, FP, FN, TN, Precision, Recall, FAR, FRR), plus real tokens, cost, and latency.

Usage:
    python -u -m iris.experiments.e9_ground_truth_live --provider google --out-dir ./RESULT/live
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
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

from iris.core.orchestration import StoppingMode
from iris.core.policy import PolicyConfig
from iris.memory.store import ExperienceStore
from iris.models.router import ModelRouter
from iris.orchestrator import IRISOrchestrator


def _extract_last_number(text: str) -> float | None:
    # Prefer explicit "FINAL_ANSWER: <num>" if present
    m = re.search(r"FINAL[_\s]*ANSWER\s*[:=]\s*\$?(-?\d[\d,]*\.?\d*)", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            pass
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def _math_oracle(expected: float, tol: float = 0.05) -> Callable[[str], bool]:
    def _check(answer: str) -> bool:
        val = _extract_last_number(answer)
        if val is not None and abs(val - expected) <= tol:
            return True
        # Fallback: check if formatted expected value appears explicitly in answer
        return bool(re.search(rf"\b{re.escape(str(int(expected) if expected == int(expected) else round(expected, 2)))}\b", answer.replace(",", "")))
    return _check


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the largest block containing def or class
        code_blocks = [b for b in blocks if ("def " in b or "class " in b)]
        return max(code_blocks or blocks, key=len)
    return text


def _code_oracle(test_code: str, timeout_s: float = 6.0) -> Callable[[str], bool]:
    def _check(answer: str) -> bool:
        code = _extract_python_code(answer)
        full_src = f"{code}\n\n{test_code}\nprint('ORACLE_PASS')\n"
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


ORACLE_TASKS: list[dict[str, Any]] = [
    # 5 exact math tasks
    {
        "task_id": "gt_math_01",
        "task_type": "math",
        "task": "A store sells apples for $0.50 each and oranges for $0.75 each. You buy 16 apples and 12 oranges, then apply a 10% discount. What is the exact final total cost? End with FINAL_ANSWER: <number>.",
        "oracle": _math_oracle(15.30, tol=0.05),
    },
    {
        "task_id": "gt_math_02",
        "task_type": "math",
        "task": "What is 18% of 450 plus 35% of 240? End with FINAL_ANSWER: <number>.",
        "oracle": _math_oracle(165.0, tol=0.05),
    },
    {
        "task_id": "gt_math_03",
        "task_type": "math",
        "task": "A train travels 180 km in 2 hours and then 120 km in 3 hours. What is the average speed in km/h for the entire trip? End with FINAL_ANSWER: <number>.",
        "oracle": _math_oracle(60.0, tol=0.05),
    },
    {
        "task_id": "gt_math_04",
        "task_type": "math",
        "task": "Calculate compound interest (TOTAL FINAL AMOUNT, principal + interest) on $10,000 at 5% annual interest compounded annually for 2 years. End with FINAL_ANSWER: <number>.",
        "oracle": _math_oracle(11025.0, tol=0.5),
    },
    {
        "task_id": "gt_math_05",
        "task_type": "math",
        "task": "Solve for x: 3x + 7 = 2x + 19. End with FINAL_ANSWER: <number>.",
        "oracle": _math_oracle(12.0, tol=0.01),
    },
    # 5 executable Python coding tasks
    {
        "task_id": "gt_code_01",
        "task_type": "code",
        "task": "Write a Python function `even_sorted_desc(nums)` that returns only even integers from `nums` sorted in descending order. Output a single ```python code block.",
        "oracle": _code_oracle("assert even_sorted_desc([5, 2, 8, 1, 4]) == [8, 4, 2]\nassert even_sorted_desc([1, 3, 5]) == []\nassert even_sorted_desc([0, -2, 6]) == [6, 0, -2]"),
    },
    {
        "task_id": "gt_code_02",
        "task_type": "code",
        "task": "Write a Python function `is_palindrome(s)` that returns True if string `s` is a palindrome ignoring case, spaces, and punctuation. Output a single ```python code block.",
        "oracle": _code_oracle("assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True"),
    },
    {
        "task_id": "gt_code_03",
        "task_type": "code",
        "task": "Write a Python function `two_sum(nums, target)` returning a tuple/list of two distinct indices whose values sum to `target`. Output a single ```python code block.",
        "oracle": _code_oracle("res = two_sum([2, 7, 11, 15], 9)\nassert sorted(res) == [0, 1]\nres2 = two_sum([3, 2, 4], 6)\nassert sorted(res2) == [1, 2]"),
    },
    {
        "task_id": "gt_code_04",
        "task_type": "code",
        "task": "Write a Python function `factorial(n)` for non-negative integer `n` (raise ValueError if n < 0). Output a single ```python code block.",
        "oracle": _code_oracle("assert factorial(0) == 1\nassert factorial(5) == 120\ntry:\n    factorial(-1)\n    assert False\nexcept ValueError:\n    pass"),
    },
    {
        "task_id": "gt_code_05",
        "task_type": "code",
        "task": "Write a Python function `merge_sorted(a, b)` merging two sorted lists into one sorted list without mutating inputs. Output a single ```python code block.",
        "oracle": _code_oracle("x, y = [1, 3, 5], [2, 4, 6]\nassert merge_sorted(x, y) == [1, 2, 3, 4, 5, 6]\nassert x == [1, 3, 5] and y == [2, 4, 6]\nassert merge_sorted([], [7]) == [7]"),
    },
]


async def run_live_oracle(provider: str = "google", out_dir: str = "./RESULT/live", n_tasks: int = 10) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    router = ModelRouter(primary_provider=provider)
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

    rows = []
    tp = fp = fn = tn = 0

    for item in ORACLE_TASKS[:n_tasks]:
        t0 = time.time()
        print(f"[Oracle] Running {item['task_id']} ({item['task_type']})...", flush=True)
        res = await orch.run(
            task=item["task"],
            task_type=item["task_type"],
            task_id=item["task_id"],
            split="test",
            allowed_splits={"train"},
            persist_to_memory=False,
            correctness_oracle=item["oracle"],
        )
        m = res["metrics"]
        gt = bool(res["ground_truth_correct"])
        vp = bool(res["verification"]["passed"])
        if vp and gt:
            tp += 1
        elif vp and not gt:
            fp += 1
        elif not vp and gt:
            fn += 1
        else:
            tn += 1

        row = {
            "task_id": item["task_id"],
            "task_type": item["task_type"],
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
        }
        rows.append(row)
        print(f"  -> gt_correct={gt} verif_passed={vp} tokens={m.total_tokens} cost=${m.cost_usd:.5f} lat={row['latency_s']:.1f}s", flush=True)

    n = len(rows)
    n_correct = sum(r["gt_correct"] for r in rows)
    total_cost = sum(r["cost_usd"] for r in rows)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    summary = {
        "status": "completed",
        "provider": provider,
        "model": router.get_provider(
            __import__("iris.core.orchestration", fromlist=["ModelTier"]).ModelTier.DEFAULT
        ).model_name(),
        "n_tasks": n,
        "gt_correct_count": n_correct,
        "gt_accuracy": round(n_correct / max(n, 1), 4),
        "math_accuracy": round(sum(r["gt_correct"] for r in rows if r["task_type"] == "math") / max(sum(1 for r in rows if r["task_type"] == "math"), 1), 4),
        "code_accuracy": round(sum(r["gt_correct"] for r in rows if r["task_type"] == "code") / max(sum(1 for r in rows if r["task_type"] == "code"), 1), 4),
        "total_cost_usd": round(total_cost, 6),
        "qce_live": round(n_correct / max(total_cost, 1e-9), 2),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / max(n, 1), 2),
        "verifier_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "verifier_precision": round(prec, 4),
        "verifier_recall": round(rec, 4),
        "verifier_f1": round(f1, 4),
        "false_acceptance_rate": round(fp / max(fp + tn, 1), 4) if (fp + tn) > 0 else None,
        "false_rejection_rate": round(fn / max(fn + tp, 1), 4) if (fn + tp) > 0 else None,
        "rows": rows,
    }

    (out_path / "e9_ground_truth_oracle.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        with open(out_path / "e9_ground_truth_oracle.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--provider", type=str, default="google")
    p.add_argument("--out-dir", type=str, default="./RESULT/live")
    p.add_argument("--n-tasks", type=int, default=10)
    args = p.parse_args()
    print(json.dumps(asyncio.run(run_live_oracle(args.provider, args.out_dir, args.n_tasks)), indent=2))
