# IRIS Reproducibility Manifest

- **Git Commit:** `6e8e0f8`
- **Timestamp:** `2026-12-29T12:46:04+0530`
- **OS:** `Windows-11-10.0.26300-SP0`
- **Python:** `3.13.14`
- **Benchmark:** `iris_synthetic_v2` (`n=160`)
- **Splits:** `{'train': 56, 'val': 24, 'test': 48, 'ood_test': 32}`
- **Cross-split Near-Duplicates (Jaccard >= 0.85):** `0`
- **Seeds (E1/E2):** `[11, 22, 33, 44, 55]`
- **Seeds (E4 Optimizer):** `[1, 2, 3, 4, 5]`
- **Train-Fitted Normalizer:** `{"cost_max_usd": 0.164433, "latency_max_s": 22.15, "messages_max": 13.8, "fitted_on_split": "train", "n_train_samples": 56}`
- **Pricing Version:** `2026-12-v1` (estimated, USD, `iris/core/cost_accounting.py`)
- **E9 Live LLM Validation:** `PENDING`
- **Suite Runtime:** `293.68s`

## Exact Reproduction Commands
```powershell
$env:PYTHONPATH="d:\prem\Priyanka\IRIS"
python -m pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v
python -u iris/experiments/run_publication_suite.py
# Once Ollama or cloud provider is active:
python -m iris.experiments.e9_live_validation --n-tasks 12 --provider ollama
```