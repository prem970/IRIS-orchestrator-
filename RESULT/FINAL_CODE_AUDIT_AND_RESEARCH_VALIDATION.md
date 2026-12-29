# IRIS Orchestrator — Final Code Audit & Research Validation Report

**Date:** 2026-12-29  
**Audit Scope:** Full local repository (`iris/`, `tests/`, `RESULT/`, `.env.example`, `.gitignore`, Git history)  
**Original Baseline Archive:** `RESULT/archive_v1/` (preserved prior to regeneration)  
**Git Strategy:** Fixes implemented on separate local branches (`fix/security-hygiene`, `fix/optimizer-pareto`, `fix/memory-leakage`, `fix/runtime-cost-recovery`, `fix/stats-metrics-benchmarks`, `feat/experiments-validation`) and merged into local `main` (**not pushed to GitHub**).

---

## 1. Issues Found, Root Causes, Fixes & Verification

| # | Area | Original Problem | File(s) Affected | Root Cause | Modification Implemented | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Security** | Real-looking `NVIDIA_API_KEY` (`nvapi-...`) hardcoded in committed `.env.example` | `.env.example` | Template copied from active key instead of placeholder | Replaced with `your_nvidia_api_key_here`; scanned repo via `git grep` | Clean scan (0 secrets in tracked files); **key rotation still required by owner** |
| 2 | **Optimizer Representation** | Formal action claimed 8 dimensions $(A,T,M,C,U,R,V,Z)$ while `CandidateConfig` omitted tool/budget | `iris/core/optimizer.py` | Incomplete candidate encoding | Added `tool_profile` ($U$) and `budget_fraction` ($R$) so all 8 dimensions are explicitly encoded and searched | `test_discrete_nsga2_budget_crossover_mutation_monotonic` |
| 3 | **NSGA-II Validity** | Pre-evaluated full candidate pool and took final front over all candidates | `iris/core/optimizer.py` | Pseudo-evolutionary loop | Replaced with genuine discrete NSGA-II: random init, binary tournament, uniform crossover, discrete mutation, repair, duplicate skip, elitist sorting, monotonic external archive | `test_discrete_nsga2_budget_crossover_mutation_monotonic` |
| 4 | **Unit/Scale Mixing** | Normalized priors `[0,1]` blended directly with raw USD / `lat/120` | `iris/core/optimizer.py` | No fitted objective scaler | Added `ObjectiveNormalizer.fit_from_traces()` fitted strictly on `train` split only (`cost_max_usd=0.164433, latency_max_s=22.15, messages_max=13.8`) | Verified in `experiment_manifest.json` |
| 5 | **Reliability Learning** | `R(x)` prior was never updated from historical traces | `iris/core/optimizer.py` | Omitted from Bayesian blending block | Added empirical `r_obs` blending from `verification_passed`, `recovered`, `error_count` | Code & `test_discrete_nsga2_...` |
| 6 | **6D vs 3D HV / Fake IGD** | 3D HV used without labeling; self-reference front yielded `IGD = 0.0000` | `iris/core/optimizer.py`, `run_publication_suite.py` | Self-referencing front | Separated `hypervolume_6d` and `hypervolume_3d` (with Monte-Carlo SE) and computed IGD against an independent union reference front across all methods & seeds | `test_hypervolume_2d_3d_6d_and_indep_igd` |
| 7 | **Data Leakage** | `allowed_splits` and `before_timestamp` not enforced end-to-end | `iris/memory/store.py`, `retriever.py`, `policy.py`, `orchestrator.py` | Missing parameters in `decide()` / `run()` | Enforced `allowed_splits={"train"}` for eval splits, `exclude_task_ids`, and `before_timestamp` throughout the full call chain; disabled `test`/`ood_test` persistence by default | `test_strict_split_and_temporal_leakage_prevention` |
| 8 | **Memory Metrics** | Config A reported `P@5 = 0.000`; relevance checked only `task_type` + `success` | `iris/memory/retriever.py` | Broad relevance definition & numeric default | Multi-factor `is_trace_relevant()`; returns `None` (`N/A`) for `mode="none"`; logs `action_before_memory`, `action_after_memory`, `decision_changed_by_memory` | `test_strict_split_and_temporal_leakage_prevention` |
| 9 | **Oracle vs Verifier** | `success = verification.passed` conflated approval with correctness | `iris/orchestrator.py`, `extended.py` | No independent correctness oracle | Separated `ground_truth_correct` from `verification_passed`; added E11 confusion matrix (`TP/FP/FN/TN`, `FAR`, `FRR`) | `e11_verification_validity.csv` |
| 10 | **Recovery & Cost** | Blind `team[-1]` recovery; split pricing paths; background `create_task()` | `iris/core/cost_accounting.py`, `iris/orchestrator.py` | No shared ledger or specialist picker | Added versioned `CostLedger` (`2026-12-v1`), `_select_recovery_agent()`, original/recovered answer logging, `asyncio.Lock` & `flush_persistence()` | `test_cost_ledger_accounting` |
| 11 | **Pseudoreplication** | Paired tests ran on `36 × 5 = 180` correlated task-seed rows | `iris/evaluation/statistics.py` | Missing task-level aggregation | Added `aggregate_by_task()` ($N = 48$ independent tasks), `mcnemar_test()`, `cluster_bootstrap_ci()`, monotonic Holm-Bonferroni, practical-sig flag | `test_statistics_task_aggregation_mcnemar_and_holm` |
| 12 | **Benchmark Near-Dups** | Fixed topic strings caused 42 cross-split near-duplicate pairs (Jaccard > 0.85) | `iris/benchmarks/extended.py` | Reused template slot strings | Expanded to 160 tasks with disjoint split vocabularies and 32 genuinely held-out OOD domain tasks (`security_audit`, `bioinformatics`, `financial_risk`, `distributed_consensus`) | `test_benchmark_160_disjoint_ood_and_no_cross_split_dups` (`cross_split_dups = 0`) |
| 13 | **Ablation & External Labels** | No LOO ablation; external baselines not labeled as simulated | `run_publication_suite.py` | Progressive-only design & naming | Added E2b LOO ablation, module instrumentation (`e2_module_instrumentation.csv`), and renamed `B9–B11` to `*-Sim` | `e2_leave_one_out.csv`, `REPORT.md` |
| 14 | **Clipped Plot & Zig-Zag PF** | `fig04` y-axis started at `0.35`; `fig06` connected 6D points as zig-zag line | `run_publication_suite.py` | Display defaults | Set `fig04` y-axis to `[0.0, 1.05]`; plotted smooth 2D envelope + monotonic HV convergence w/ 95% CI | Visually inspected |

---

## 2. Old (v1) vs. Corrected (v2) Results Comparison

| Metric / Comparison | v1 (Archived in `RESULT/archive_v1/`) | v2 (Corrected, `N = 48` independent tasks) | Reason for Difference |
| :--- | :--- | :--- | :--- |
| `B8-Full-IRIS` vs `B4-Comm-Aware` (Wilcoxon / Holm) | `p = 2.69e-05` / `5.38e-05` (Sig: Yes — **false positive from pseudoreplication**) | `p = 0.636` / `1.000` (Sig: **No**, `d = +0.099`) | Removed `5×` pseudoreplication; aligned tests on independent tasks |
| `B8-Full-IRIS` vs `B6-Verification-Aware` (Wilcoxon / Holm) | `p = 2.69e-05` / `5.38e-05` (Sig: Yes) | `p = 0.636` / `1.000` (Sig: **No**, `d = +0.099`) | Same honest correction |
| `B8-Full-IRIS` correctness | `0.978` (verifier approval) | `0.963` (ground-truth oracle) | Separated ground-truth correctness from imperfect verifier |
| `Config-A` `Precision@5` / `Recall@5` | `0.000` / `0.000` | `N/A` / `N/A` | No retrieval is not zero retrieval precision |
| `E4` NSGA-II `IGD-3D` | `0.0000` (self-referenced) | `0.0475` (independent union reference front) | Removed circular reference front |
| `E4` NSGA-II `HV-3D` | `0.9362` (full pre-eval pool) | `0.7579 ± 0.0412` (`budget=64`, 5 seeds) | Genuine budgeted discrete NSGA-II vs equal-budget baselines |
| `E8` OOD Correctness (Cold vs Exp.) | `0.875` → `0.938` (`n=16`) | `0.938` → `0.938` (`n=32`, disjoint families) | Truly held-out OOD domain families; no inflated transfer |

---

## 3. Remaining Limitations & Experiments Pending

1. **E9 (Live LLM Execution Validation) is `PENDING`:** Local Ollama (`http://localhost:11434`) was offline during this audit. Run `python -m iris.experiments.e9_live_validation --n-tasks 12 --provider ollama` once a live endpoint is available.
2. **External Baselines (`B9–B11`) are Simulated:** They are accurately labeled `*-Sim` (framework-inspired simulated baselines), not live executions of LangGraph, AutoGen, or CrewAI.
3. **Security Remediation Required:** Although `.env.example` was scrubbed and no secrets remain in tracked files, the repository owner **must revoke/rotate** any previously exposed `NVIDIA_API_KEY` in the provider dashboard.
4. **Honest Benchmark Scope:** `iris_synthetic_v2` is an IRIS-specific synthetic benchmark (160 tasks). Third-party benchmarks (GSM8K, HumanEval, GAIA) have loader stubs in `iris/benchmarks/` that require live LLM + dataset download to execute end-to-end.

---

## 4. Honest Journal-Readiness Verdict

**Current Status: Ready as a Strong Simulation/Methodology Preprint — NOT Yet Ready for Top-Tier (Q1 SCIE / IEEE Transactions) Final Submission Without Live LLM Data.**

What **is** now publication-defensible:
- Genuine discrete 8D NSGA-II optimizer, train-only normalization, and 6D/3D HV + independent IGD evaluation.
- End-to-end leakage-free experience memory with measured decision changes and `N/A`-correct metrics.
- Pseudoreplication-free statistical pipeline (`N = 48` independent tasks, McNemar, bootstrap CIs, Holm-Bonferroni).
- Complete, reproducible E1–E8 & E10–E12 artifacts (12+ CSVs, 16 figures, LaTeX tables, manifest).

What **still must be completed** before Q1 SCIE / IEEE submission:
1. Run **E9** against real LLMs (Ollama / cloud API) to validate simulator predictions vs. live execution.
2. Run at least one standard external benchmark (**GSM8K** or **HumanEval**) with live execution.
3. Run live **LangGraph / AutoGen / CrewAI** baselines under matched models/budgets if claiming superiority over those frameworks.
4. Revoke/rotate the previously exposed `NVIDIA_API_KEY`.
