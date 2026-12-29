# IRIS — Final Reproducibility Manifest (Synced to `main`)

- **Published Branch:** `main`
- **Synced Base Commit:** `911903f` (deterministic verification wired into `IRISOrchestrator.run()`; followed by `live_nvidia_v3` oracle run)
- **Suite Version:** `v3_no_artificial_bonus` + targeted 10 fixes + E11 runtime integration + `live_nvidia_v3`
- **Artificial Memory Bonus:** `0.0` everywhere
- **CI Workflow:** `.github/workflows/ci.yml` (secret pattern scan + pytest)
- **Latest Test Run:** `pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v` → `25 passed, 2 deselected in 7.94s` (`RESULT/data/pytest_run_log.txt`)
- **OS / Runtime:** Windows, Python `3.13.14`
- **Benchmark:** `iris_synthetic_v2` (`160` tasks: `train=56, val=24, test=48, ood_test=32`; cross-split near-dups: `0`)
- **E2b Clarity:** `n_independent_tasks=48`, `n_seeds=5`, `n_executions=240` (stats strictly aggregated per task)
- **Separated E9 / E10B Provider CSVs:**
  - `RESULT/data/e9_sim_vs_live_gemini.csv`
  - `RESULT/data/e9_ground_truth_gemini.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v1.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v2.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v3.csv` (`10/10` completed, `9/10` GT accurate [`4/5` math, `5/5` code], `TP=9, FP=0, FN=0, TN=1`, `FAR=0.000`, `FRR=0.000`, `$0.312`, QCE `28.88`, avg latency `53.73s`)
  - `RESULT/data/e10b_live_optimizer_gemini.csv` (task-aggregated across repeated runs)
  - `RESULT/data/e10b_live_optimizer_nvidia.csv` (real live measurements only)
- **Paired Statistical Tables:**
  - `RESULT/data/e3_statistical_tests.csv` *(not significant on correctness, `p_holm = 0.6292`)*
  - `RESULT/data/e4_statistical_tests.csv` *(no pairwise difference significant, `p_holm = 1.00`)*
  - `RESULT/data/e12_statistical_tests.csv` *(val-tuned `same=True, minC=0.72`; not significant, `p_holm = 0.3069`)*
- **Remaining Open Items Before Q1 Submission:**
  1. Scale live evaluation beyond `n=10` pilot tasks per provider onto standard external benchmarks (`GSM8K` / `HumanEval`; `datasets` package not installed in current environment).
  2. Implement live `LangGraph` / `AutoGen` / `CrewAI` baselines before claiming direct superiority (`B9–B11-Sim` remain simulated; packages not installed in current environment).
  3. Owner must revoke and rotate previously exposed `NVIDIA_API_KEY` and `GOOGLE_API_KEY` in provider dashboards (deferred by owner).
