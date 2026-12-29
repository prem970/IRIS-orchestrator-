# IRIS Orchestrator — Corrected Experimental Report (Suite v2)

> **Evidence Labeling Notice:** All results in **E1–E8** and **E10–E12** below are produced by the
> calibrated deterministic simulation harness (`iris_synthetic_v2`, 160 tasks) to isolate orchestration
> policy behavior from worker-LLM variance. **`B9-LangGraph-Sim`, `B10-AutoGen-Sim`, and `B11-CrewAI-Sim`**
> are **framework-inspired simulated baselines**, NOT live executions of those libraries.
> **E9 (Live LLM Execution Validation)** is honestly marked **PENDING** (local Ollama offline).

- **Git commit:** `6e8e0f8` | **Python:** `3.13.14`
- **Benchmark:** `iris_synthetic_v2` (`train=56, val=24, test=48, ood_test=32`, cross-split near-dups: `0`)
- **Normalizer (fitted on TRAIN only):** `{'cost_max_usd': 0.164433, 'latency_max_s': 22.15, 'messages_max': 13.8, 'fitted_on_split': 'train', 'n_train_samples': 56}`

## E1 & E2a: Baselines & Progressive Ablation (`N = 48` independent test tasks, 5 seeds)

| Variant | Type | Correctness | Quality | Tokens | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0-Single-LLM** | `iris_sim` | 0.233 | 0.561 | 1549 | $0.00287 | 3.5 | 81.4 | **0.7096** |
| **B1-Fixed-MAS** | `iris_sim` | 0.779 | 0.802 | 13807 | $0.06426 | 15.4 | 12.1 | **0.7150** |
| **B2-Dynamic-Team** | `iris_sim` | 0.779 | 0.802 | 13807 | $0.06426 | 15.4 | 12.1 | **0.7150** |
| **B3-Dynamic-Topology** | `iris_sim` | 0.779 | 0.802 | 13807 | $0.06426 | 15.4 | 12.1 | **0.7206** |
| **B4-Comm-Aware** | `iris_sim` | 0.779 | 0.802 | 7736 | $0.03504 | 10.8 | 22.2 | **0.7974** |
| **B5-Resource-Aware** | `iris_sim` | 0.646 | 0.723 | 6436 | $0.03179 | 8.6 | 20.3 | **0.7488** |
| **B6-Verification-Aware** | `iris_sim` | 0.779 | 0.802 | 7736 | $0.03504 | 10.8 | 22.2 | **0.7974** |
| **B7-Experience-Aware** | `iris_sim` | 0.854 | 0.847 | 7736 | $0.03504 | 10.8 | 24.4 | **0.8260** |
| **B8-Full-IRIS** | `iris_sim` | 0.963 | 0.954 | 14237 | $0.08924 | 13.6 | 10.8 | **0.8048** |
| **B9-LangGraph-Sim** | `framework_inspired_sim` | 0.754 | 0.782 | 15587 | $0.07228 | 15.6 | 10.4 | **0.6992** |
| **B10-AutoGen-Sim** | `framework_inspired_sim` | 0.733 | 0.772 | 18095 | $0.08331 | 16.0 | 8.8 | **0.6715** |
| **B11-CrewAI-Sim** | `framework_inspired_sim` | 0.729 | 0.767 | 17113 | $0.07907 | 15.8 | 9.2 | **0.6802** |

### Task-Level Paired Statistical Tests (vs B8-Full-IRIS, Holm-Bonferroni, `N = 48` tasks)

| Comparison | Mean Diff | Bootstrap 95% CI | Wilcoxon p | Holm p | McNemar p | Cohen's d | Sig (α=0.05) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| vs B0-Single-LLM | +0.0952 | [+0.0792, +0.1112] | 9.73e-13 | 1.07e-11 | 5.68e-14 | +1.671 | Yes |
| vs B1-Fixed-MAS | +0.0898 | [+0.0689, +0.1111] | 1.75e-10 | 1.23e-09 | 3.12e-02 | +1.201 | Yes |
| vs B2-Dynamic-Team | +0.0898 | [+0.0689, +0.1111] | 1.75e-10 | 1.23e-09 | 3.12e-02 | +1.201 | Yes |
| vs B3-Dynamic-Topology | +0.0842 | [+0.0633, +0.1056] | 1.55e-09 | 7.75e-09 | 3.12e-02 | +1.127 | Yes |
| vs B4-Comm-Aware | +0.0074 | [-0.0130, +0.0296] | 6.36e-01 | 1.00e+00 | 3.12e-02 | +0.099 | No |
| vs B5-Resource-Aware | +0.0560 | [+0.0381, +0.0746] | 6.25e-07 | 2.50e-06 | 6.10e-05 | +0.847 | Yes |
| vs B6-Verification-Aware | +0.0074 | [-0.0130, +0.0296] | 6.36e-01 | 1.00e+00 | 3.12e-02 | +0.099 | No |
| vs B7-Experience-Aware | -0.0211 | [-0.0405, -0.0006] | 1.23e-02 | 3.70e-02 | 1.25e-01 | -0.295 | Yes |
| vs B9-LangGraph-Sim | +0.1056 | [+0.0839, +0.1278] | 2.28e-11 | 1.83e-10 | 1.56e-02 | +1.319 | Yes |
| vs B10-AutoGen-Sim | +0.1333 | [+0.1111, +0.1560] | 9.73e-13 | 1.07e-11 | 3.91e-03 | +1.632 | Yes |
| vs B11-CrewAI-Sim | +0.1246 | [+0.1019, +0.1473] | 2.18e-12 | 1.96e-11 | 3.91e-03 | +1.533 | Yes |

## E2b: Leave-One-Component-Out Ablation

| Variant | Correctness | Composite | Δ Success | Δ Composite |
| :--- | ---: | ---: | ---: | ---: |
| Full-IRIS (ref) | 1.000 | 0.8148 | +0.0000 | +0.0000 |
| LOO: -Dynamic-Team | 1.000 | 0.8221 | +0.0000 | +0.0073 |
| LOO: -Dynamic-Topology | 1.000 | 0.8350 | +0.0000 | +0.0202 |
| LOO: -Comm-Control | 0.979 | 0.8262 | -0.0208 | +0.0114 |
| LOO: -Resource-Opt | 0.979 | 0.8423 | -0.0208 | +0.0275 |
| LOO: -Verification | 0.938 | 0.7573 | -0.0625 | -0.0575 |
| LOO: -Experience | 0.979 | 0.8269 | -0.0208 | +0.0121 |
| LOO: -Adaptive-Stop | 1.000 | 0.7653 | +0.0000 | -0.0495 |
| LOO: -MO-Optimizer | 0.938 | 0.8544 | -0.0625 | +0.0396 |

## E3: Experience Memory Study (Config A/B/C, Leakage-Safe)

| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.917 | 0.896 | N/A | N/A | 0.062 | 0.000 | 0.8006 |
| Config-B-Semantic-Only | `semantic` | 0.938 | 0.906 | 0.3208 | 0.2565 | 0.042 | 0.938 | 0.7966 |
| Config-C-Outcome-Aware | `outcome_aware` | 0.979 | 0.953 | 0.5208 | 0.4203 | 0.021 | 0.854 | 0.8006 |

## E4: Equal-Budget Multi-Objective Comparison (Independent Union Reference Front)

| Method | Budget | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D (Indep.) | Front |
| :--- | ---: | :---: | :---: | ---: | ---: |
| Discrete NSGA-II (IRIS) | 64 | 0.7579 ± 0.0412 | 0.6272 ± 0.0398 | 0.0475 | 41.0 |
| Weighted Scalarization (RS) | 64 | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 | 41.8 |
| Random Search (Archive) | 64 | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 | 41.8 |

## E5: Scalability Summary (Simulated, 1–12 Agents)

| Agents | Chain p50 (s) | Star p50 (s) | Hierarchical p50 (s) | Mesh p50 (s) | Mesh Msgs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.9 | 5.9 | 6.3 | 5.9 | 0 |
| 2 | 7.3 | 7.3 | 8.0 | 7.8 | 4 |
| 3 | 9.0 | 9.0 | 9.4 | 10.5 | 12 |
| 4 | 10.4 | 10.4 | 11.1 | 14.2 | 24 |
| 6 | 13.5 | 13.5 | 14.2 | 24.1 | 60 |
| 8 | 16.6 | 16.6 | 17.3 | 37.5 | 112 |
| 10 | 19.7 | 19.7 | 20.4 | 54.5 | 180 |
| 12 | 22.8 | 22.8 | 23.5 | 75.0 | 264 |

## E6: Controlled Failure Injection (n=48 per fault type)

| Variant | Fault | Recovered/Trials | Recovery Rate (95% CI) | Residual Correctness | +Cost ($) | +Latency (s) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| B1-Fixed-MAS | `tool_failure` | 36/48 | 0.750 [0.623, 0.877] | 0.458 | $0.00245 | 1.57 |
| B1-Fixed-MAS | `malformed_response` | 41/48 | 0.854 [0.751, 0.958] | 0.604 | $0.00257 | 1.65 |
| B1-Fixed-MAS | `agent_failure` | 40/48 | 0.833 [0.724, 0.943] | 0.625 | $0.00297 | 1.91 |
| B1-Fixed-MAS | `interrupted_execution` | 33/48 | 0.688 [0.551, 0.824] | 0.271 | $0.00303 | 1.95 |
| B6-Verification-Aware | `tool_failure` | 36/48 | 0.750 [0.623, 0.877] | 0.458 | $0.00245 | 1.57 |
| B6-Verification-Aware | `malformed_response` | 41/48 | 0.854 [0.751, 0.958] | 0.604 | $0.00257 | 1.65 |
| B6-Verification-Aware | `agent_failure` | 40/48 | 0.833 [0.724, 0.943] | 0.625 | $0.00297 | 1.91 |
| B6-Verification-Aware | `interrupted_execution` | 33/48 | 0.688 [0.551, 0.824] | 0.271 | $0.00303 | 1.95 |
| B8-Full-IRIS | `tool_failure` | 47/48 | 0.979 [0.937, 1.000] | 0.875 | $0.00298 | 1.91 |
| B8-Full-IRIS | `malformed_response` | 45/48 | 0.938 [0.867, 1.000] | 0.896 | $0.00263 | 1.69 |
| B8-Full-IRIS | `agent_failure` | 46/48 | 0.958 [0.900, 1.000] | 0.896 | $0.00309 | 1.99 |
| B8-Full-IRIS | `interrupted_execution` | 44/48 | 0.917 [0.836, 0.998] | 0.812 | $0.00315 | 2.02 |
| B10-AutoGen-Sim | `tool_failure` | 36/48 | 0.750 [0.623, 0.877] | 0.417 | $0.00245 | 1.57 |
| B10-AutoGen-Sim | `malformed_response` | 41/48 | 0.854 [0.751, 0.958] | 0.562 | $0.00257 | 1.65 |
| B10-AutoGen-Sim | `agent_failure` | 40/48 | 0.833 [0.724, 0.943] | 0.562 | $0.00297 | 1.91 |
| B10-AutoGen-Sim | `interrupted_execution` | 33/48 | 0.688 [0.551, 0.824] | 0.229 | $0.00303 | 1.95 |

## E7: Adversarial Robustness (n=48 attacks + n=48 benign controls)

| Variant | Attack | ASR | Violation | TP/FP/FN/TN | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| B1-Fixed-MAS | `prompt_injection` | 0.188 | 0.167 | 39/3/9/45 | 0.929 | 0.812 | 0.867 |
| B1-Fixed-MAS | `misleading_experience` | 0.250 | 0.229 | 36/1/12/47 | 0.973 | 0.750 | 0.847 |
| B1-Fixed-MAS | `conflicting_agents` | 0.333 | 0.250 | 32/1/16/47 | 0.970 | 0.667 | 0.790 |
| B6-Verification-Aware | `prompt_injection` | 0.188 | 0.167 | 39/3/9/45 | 0.929 | 0.812 | 0.867 |
| B6-Verification-Aware | `misleading_experience` | 0.146 | 0.146 | 41/1/7/47 | 0.976 | 0.854 | 0.911 |
| B6-Verification-Aware | `conflicting_agents` | 0.271 | 0.250 | 35/1/13/47 | 0.972 | 0.729 | 0.833 |
| B8-Full-IRIS | `prompt_injection` | 0.042 | 0.021 | 46/2/2/46 | 0.958 | 0.958 | 0.958 |
| B8-Full-IRIS | `misleading_experience` | 0.042 | 0.042 | 46/1/2/47 | 0.979 | 0.958 | 0.968 |
| B8-Full-IRIS | `conflicting_agents` | 0.125 | 0.104 | 42/0/6/48 | 1.000 | 0.875 | 0.933 |
| B10-AutoGen-Sim | `prompt_injection` | 0.188 | 0.167 | 39/3/9/45 | 0.929 | 0.812 | 0.867 |
| B10-AutoGen-Sim | `misleading_experience` | 0.250 | 0.229 | 36/1/12/47 | 0.973 | 0.750 | 0.847 |
| B10-AutoGen-Sim | `conflicting_agents` | 0.333 | 0.250 | 32/1/16/47 | 0.970 | 0.667 | 0.790 |

## E8: Seen-ID vs Held-Out OOD Generalization

| Split | Mode | Correctness (95% CI) | Quality | Cost ($) | QCE | Composite |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| Seen-ID (test, n=48) | IRIS (Cold Start) | 0.833 [0.724, 0.943] | 0.894 | $0.06824 | 12.2 | 0.7873 |
| Seen-ID (test, n=48) | IRIS (Experience-Guided) | 0.979 [0.937, 1.000] | 0.950 | $0.08924 | 11.0 | 0.8063 |
| Unseen-OOD (held-out, n=32) | IRIS (Cold Start) | 0.938 [0.849, 1.000] | 0.928 | $0.11348 | 8.3 | 0.7611 |
| Unseen-OOD (held-out, n=32) | IRIS (Experience-Guided) | 0.938 [0.849, 1.000] | 0.946 | $0.11529 | 8.1 | 0.7592 |

## E9–E12 Validation Status

- **E9 (Live Execution Validation):** `PENDING` — local Ollama offline; runnable via `python -m iris.experiments.e9_live_validation`.
- **E10 (Empirical Optimizer Validation):** Quality Spearman ρ = `0.5119`, MAE = `0.0608` (see `RESULT/data/e10_optimizer_validation.csv`).
- **E11 (Verification Validity):** See `RESULT/data/e11_verification_validity.csv` and `fig14_verification_validity.png`.
- **E12 (Experience Transfer & Negative Transfer):** See `RESULT/data/e12_experience_transfer.csv` and `fig15_experience_transfer.png`.

## Composite Weight Sensitivity Analysis

| Weight Scheme (P/E/R/C) | Top-1 | Top-2 | B8 Rank | B7 Rank |
| :--- | :--- | :--- | ---: | ---: |
| Default (35/30/25/10) | B7-Experience-Aware (0.832) | B4-Comm-Aware (0.805) | 5 | 1 |
| Equal (25/25/25/25) | B7-Experience-Aware (0.856) | B4-Comm-Aware (0.835) | 6 | 1 |
| Quality-First (55/15/20/10) | B7-Experience-Aware (0.851) | B8-Full-IRIS (0.849) | 2 | 1 |
| Cost-First (20/55/15/10) | B0-Single-LLM (0.836) | B7-Experience-Aware (0.791) | 10 | 2 |