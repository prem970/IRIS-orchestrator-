# IRIS — Final Reproducibility Manifest (Synced to `main`)

- **Published Branch:** `main`
- **Synced Base Commit:** `6098f5d` (followed by live E13 `GSM8K`/`HumanEval` and live E14 `LangGraph`/`AutoGen`/`CrewAI` runs)
- **Suite Version:** `v3_no_artificial_bonus` + targeted 10 fixes + E11 runtime integration + `live_nvidia_v3` + `E13` + `E14`
- **Artificial Memory Bonus:** `0.0` everywhere
- **CI Workflow:** `.github/workflows/ci.yml` (secret pattern scan + pytest)
- **Latest Test Run:** `pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v` → `25 passed, 2 deselected in 7.94s` (`RESULT/data/pytest_run_log.txt`)
- **OS / Runtime:** Windows, Python `3.13.14`
- **Installed External Packages:** `datasets 5.2.0`, `langgraph 1.3.6`, `langchain-openai 1.8.11`, `autogen-agentchat 0.7.5`, `autogen-ext 0.7.5`, `crewai 1.15.56`
- **Benchmark:** `iris_synthetic_v2` (`160` tasks: `train=56, val=24, test=48, ood_test=32`; cross-split near-dups: `0`)
- **E2b Clarity:** `n_independent_tasks=48`, `n_seeds=5`, `n_executions=240` (stats strictly aggregated per task)
- **Separated E9 / E10B / E13 / E14 Provider CSVs:**
  - `RESULT/data/e9_sim_vs_live_gemini.csv`
  - `RESULT/data/e9_ground_truth_gemini.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v1.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v2.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v3.csv` (`10/10` completed, `9/10` GT accurate [`4/5` math, `5/5` code], `TP=9, FP=0, FN=0, TN=1`, `FAR=0.000`, `FRR=0.000`, `$0.312`, QCE `28.88`, avg latency `53.73s`)
  - `RESULT/data/e10b_live_optimizer_gemini.csv` (task-aggregated across repeated runs)
  - `RESULT/data/e10b_live_optimizer_nvidia.csv` (real live measurements only)
  - `RESULT/data/e13_external_benchmarks_nvidia.csv` (real HuggingFace `openai/gsm8k` `n=5` [`3/5`, `60%`] + `openai/openai_humaneval` `n=5` [`5/5`, `100%`], overall `8/10`, `TP=8, FP=0, FN=0, TN=2`, `FAR=0.000`, `FRR=0.000`, `$0.305`, QCE `26.21`, `0` errors)
  - `RESULT/data/e14_live_frameworks_nvidia.csv` (real live `LangGraph 1.3.6` `6/6` `$0.066` QCE `90.43`, `AutoGen 0.7.5` `6/6` `$0.086` QCE `69.42`, `CrewAI 1.15.56` `6/6` `$0.122` QCE `49.30` vs matched IRIS `live_nvidia_v3` `5/6` `$0.218` QCE `22.96`)
- **Paired Statistical Tables:**
  - `RESULT/data/e3_statistical_tests.csv` *(not significant on correctness, `p_holm = 0.6292`)*
  - `RESULT/data/e4_statistical_tests.csv` *(no pairwise difference significant, `p_holm = 1.00`)*
  - `RESULT/data/e12_statistical_tests.csv` *(val-tuned `same=True, minC=0.72`; not significant, `p_holm = 0.3069`)*
- **Remaining Open Items Before Q1 Submission:**
  1. Scale `E13` (`GSM8K` / `HumanEval`) and `E14` (live frameworks) beyond pilot sizes (`n=5–6`) to `n ≥ 50–100` tasks per benchmark for statistical power.
  2. Investigate and reduce IRIS's cold-start multi-agent/recovery token overhead observed in `E14` (lean 3-node live pipelines outperformed IRIS on all metrics on the 6 easy pilot tasks).
  3. Owner must revoke and rotate previously exposed `NVIDIA_API_KEY` and `GOOGLE_API_KEY` in provider dashboards (deferred by owner).
