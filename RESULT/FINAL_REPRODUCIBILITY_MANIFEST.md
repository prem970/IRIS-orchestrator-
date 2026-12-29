# IRIS — Final Reproducibility Manifest (Synced to `main`)

- **Published Branch:** `main`
- **Synced Reference Commit (pre-patch):** `78c6e6b` (latest patch wires deterministic verification directly into `IRISOrchestrator.run()`)
- **Suite Version:** `v3_no_artificial_bonus` + targeted 10 fixes + E11 runtime integration
- **Artificial Memory Bonus:** `0.0` everywhere
- **CI Workflow:** `.github/workflows/ci.yml` (secret pattern scan + pytest)
- **OS / Runtime:** Windows, Python `3.13.14`
- **Benchmark:** `iris_synthetic_v2` (`160` tasks: `train=56, val=24, test=48, ood_test=32`; cross-split near-dups: `0`)
- **E2b Clarity:** `n_independent_tasks=48`, `n_seeds=5`, `n_executions=240` (stats strictly aggregated per task)
- **Separated E9 / E10B Provider CSVs:**
  - `RESULT/data/e9_sim_vs_live_gemini.csv`
  - `RESULT/data/e9_ground_truth_gemini.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v1.csv`
  - `RESULT/data/e9_ground_truth_nvidia_v2.csv`
  - `RESULT/data/e10b_live_optimizer_gemini.csv` (task-aggregated across repeated runs)
  - `RESULT/data/e10b_live_optimizer_nvidia.csv` (real live measurements only)
- **Paired Statistical Tables:**
  - `RESULT/data/e3_statistical_tests.csv` *(not significant on correctness, `p_holm = 0.6292`)*
  - `RESULT/data/e4_statistical_tests.csv` *(no pairwise difference significant, `p_holm = 1.00`)*
  - `RESULT/data/e12_statistical_tests.csv` *(val-tuned `same=True, minC=0.72`; not significant, `p_holm = 0.3069`)*
- **Remaining Open Items Before Q1 Submission:**
  1. Scale live evaluation beyond `n=10` pilot tasks per provider onto standard external benchmarks (GSM8K / HumanEval).
  2. Re-run live code/math oracle with newly wired deterministic verification inside `IRISOrchestrator.run()` to measure reduced `FRR`.
  3. Implement live LangGraph / AutoGen / CrewAI baselines before claiming direct superiority (`B9–B11-Sim` remain simulated).
  4. Owner must revoke and rotate previously exposed `NVIDIA_API_KEY` and `GOOGLE_API_KEY` in provider dashboards.
