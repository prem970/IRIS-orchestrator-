# IRIS — Final Reproducibility Manifest (Suite v3)

- **Working Branch:** `fix/final-research-validation`
- **Base Commit:** `12d6fc33744587898b4503a0c452800b695a3e93`
- **Suite Version:** `v3_no_artificial_bonus`
- **Artificial Memory Bonus:** `0.0` (removed from E1, E2a, E2b, E3, E6, E8, E10A, E12)
- **OS / Runtime:** Windows, Python `3.13.14`
- **Benchmark:** `iris_synthetic_v2` (`160` tasks: `train=56, val=24, test=48, ood_test=32`; cross-split near-duplicates at Jaccard ≥ 0.85: `0`)
- **Seeds (E1, E2a, E2b, E3):** `[11, 22, 33, 44, 55]` (aggregated per task → `N = 48` independent tasks)
- **Seeds (E4 Optimizers):** `[1, 2, 3, 4, 5, 6, 7, 8]` (equal budget: `64` evaluations)
- **Train-Fitted ObjectiveNormalizer:** `{"cost_max_usd": 0.164433, "latency_max_s": 22.15, "messages_max": 13.8, "fitted_on_split": "train", "n_train_samples": 56}`
- **Pricing Version:** `2026-12-v1` (estimated, USD, `iris/core/cost_accounting.py`)
- **Real Live E9 Providers:**
  - Google `gemini-3.5-flash-lite` (`RESULT/live/`)
  - NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` (`RESULT/live_nvidia/`, `RESULT/live_nvidia_v2/`)
- **Preserved Historical Archives:** `RESULT/archive_v1/`, `RESULT/archive_v2/`

## Exact Verification & Reproduction Commands

```powershell
$env:PYTHONPATH="d:\prem\Priyanka\IRIS"

# Unit tests (23 passed, 2 slow ChromaDB tests deselected)
python -m pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v

# Final zero-bonus suite v3 (276.3s)
python -u iris/experiments/run_publication_suite.py

# Live ground-truth oracle (requires active provider key in env)
python -u -m iris.experiments.e9_ground_truth_live --provider nvidia --out-dir ./RESULT/live_nvidia_v2 --n-tasks 10
```
