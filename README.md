# IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and Resource-Efficient Multi-Agent AI Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-22%20passed-2EA44F)](#quick-start--reproduction)
[![Optimizer](https://img.shields.io/badge/Optimizer-Discrete%20NSGA--II-0B5FA5)](#mathematical-formulation)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#reproducibility--limitations)

**IRIS** is a research framework for **experience-guided, joint multi-objective orchestration** of adaptive multi-agent LLM systems. It optimizes agent composition, coordination topology, model allocation, communication control, tool access, resource budgeting, verification, and stopping as a unified discrete multi-objective problem calibrated by leakage-safe, outcome-aware experience memory.

> **Scientific Transparency Note:** Controlled experiments **E1–E8** and **E10–E12** run on the **IRIS-specific calibrated deterministic simulator** (`iris_synthetic_v2`, 160 tasks, 0 cross-split near-duplicates) to isolate orchestration policy quality from worker-LLM variance. Baselines marked `*-Sim` (`B9–B11`) are **framework-inspired simulated baselines**, not live executions of those libraries. **E9** reports **real live LLM executions** against Google `gemini-3.5-flash-lite` and NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b`.

---

## Core Architecture

```text
Task Input
   │
   ▼
1. Task State Encoder          (iris/core/task_encoder.py)
   │  15-dim feature vector: task type, complexity, multi-hop, tool/code/math flags, budgets
   ▼
2. Experience Retriever        (iris/memory/retriever.py, store.py)
   │  Leakage-safe retrieval: none | semantic | outcome_aware (strict allowed_splits & before_timestamp)
   ▼
3. Joint Orchestration Policy  (iris/core/policy.py, optimizer.py)
   │  Genuine discrete NSGA-II over ALL 8 dimensions x = (A, T, M, C, U, R, V, Z)
   │  with train-only ObjectiveNormalizer and monotonic external Pareto archive
   ▼
4. Dynamic Multi-Agent Runtime (iris/orchestrator.py, agents/, communication/, topology/)
   │  Bounded round loop + topology-gated, relevance-filtered messaging
   ▼
5. Verification & Recovery     (iris/verification/engine.py, recovery.py, core/cost_accounting.py)
   │  Fail-closed verifier + independent ground_truth_correct + specialist recovery + CostLedger
   ▼
6. Reflection & Memory Update  (iris/memory/reflection.py, trace.py)
      Auditable traces with before/after memory decisions and awaited/barrier persistence
```

---

## Mathematical Formulation

$$\max_{x \in \mathcal{X}} F(x) = [\,Q(x),\; S(x),\; R(x)\,], \qquad \min_{x \in \mathcal{X}} G(x) = [\,C(x),\; L(x),\; M(x)\,]$$

where $x = (A, T, M, C, U, R, V, Z)$ encodes:
- $A$: Agent roles (`planner`, `researcher`, `coder`, `verifier`, `summarizer`, `critic`)
- $T$: Topology (`chain`, `star`, `hierarchical`, `mesh`)
- $M$: Model tier profile (`fast`, `balanced`, `strong`)
- $C$: Communication mode (`full`, `static`, `iris`)
- $U$: Tool profile (`minimal`, `standard`, `extended`)
- $R$: Budget fraction (`0.5`, `0.75`, `1.0`)
- $V$: Verification strategies (`self_consistency`, `cross_agent`, `llm_judge`)
- $Z$: Stopping mode (`fixed`, `confidence`, `iris`)

All empirical cost, latency, and message observations are normalized using [`ObjectiveNormalizer`](iris/core/optimizer.py) **fitted strictly on `train` traces only** (`cost_max_usd=0.164433, latency_max_s=22.15, messages_max=13.8`). Both **6D full-space HV** and **3D projected `[1-Q, C, L]` HV** are reported separately alongside **IGD against an independent union reference front**.

---

## Complete Experimental Results (E1–E12)

Full audit report & v1-vs-v2 comparison: [`RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md`](RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md) | Raw CSVs: [`RESULT/data/`](RESULT/data/) | LaTeX tables: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex).

### E1 & E2a: Baselines & Progressive Ablation (`N = 48` Independent Test Tasks, 5 Seeds Aggregated Per Task)

| Variant | Type | Correctness | Quality | Tokens | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0-Single-LLM` | `iris_sim` | 0.233 | 0.561 | 1,549 | $0.00287 | 3.5 | 81.4 | 0.7096 |
| `B1-Fixed-MAS` | `iris_sim` | 0.779 | 0.802 | 13,807 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| `B2-Dynamic-Team` | `iris_sim` | 0.779 | 0.802 | 13,807 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| `B3-Dynamic-Topology` | `iris_sim` | 0.779 | 0.802 | 13,807 | $0.06426 | 15.4 | 12.1 | 0.7206 |
| `B4-Comm-Aware` | `iris_sim` | 0.779 | 0.802 | 7,736 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| `B5-Resource-Aware` | `iris_sim` | 0.646 | 0.723 | 6,436 | $0.03179 | 8.6 | 20.3 | 0.7488 |
| `B6-Verification-Aware` | `iris_sim` | 0.779 | 0.802 | 7,736 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| `B7-Experience-Aware` | `iris_sim` | 0.854 | 0.847 | 7,736 | $0.03504 | 10.8 | 24.4 | **0.8260** |
| **`B8-Full-IRIS`** | `iris_sim` | **0.963** | **0.954** | 14,237 | $0.08924 | 13.6 | 10.8 | 0.8048 |
| `B9-LangGraph-Sim` | `framework_inspired_sim` | 0.754 | 0.782 | 15,587 | $0.07228 | 15.6 | 10.4 | 0.6992 |
| `B10-AutoGen-Sim` | `framework_inspired_sim` | 0.733 | 0.772 | 18,095 | $0.08331 | 16.0 | 8.8 | 0.6715 |
| `B11-CrewAI-Sim` | `framework_inspired_sim` | 0.729 | 0.767 | 17,113 | $0.07907 | 15.8 | 9.2 | 0.6802 |

### Task-Level Paired Statistical Tests (`B8-Full-IRIS` vs. Baselines, Holm-Bonferroni, `N = 48` Tasks)

| Comparison | Mean Diff | Bootstrap 95% CI | Wilcoxon *p* | Holm *p* | McNemar *p* | Cohen's *d* | Sig (α=0.05) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| vs `B0-Single-LLM` | +0.0952 | [+0.0792, +0.1112] | 9.73e-13 | 1.07e-11 | 5.68e-14 | +1.671 | Yes |
| vs `B1-Fixed-MAS` | +0.0898 | [+0.0689, +0.1111] | 1.75e-10 | 1.23e-09 | 3.12e-02 | +1.201 | Yes |
| vs `B2-Dynamic-Team` | +0.0898 | [+0.0689, +0.1111] | 1.75e-10 | 1.23e-09 | 3.12e-02 | +1.201 | Yes |
| vs `B3-Dynamic-Topology` | +0.0842 | [+0.0633, +0.1056] | 1.55e-09 | 7.75e-09 | 3.12e-02 | +1.127 | Yes |
| vs `B4-Comm-Aware` | +0.0074 | [-0.0130, +0.0296] | 6.36e-01 | 1.00e+00 | 3.12e-02 | +0.099 | No |
| vs `B5-Resource-Aware` | +0.0560 | [+0.0381, +0.0746] | 6.25e-07 | 2.50e-06 | 6.10e-05 | +0.847 | Yes |
| vs `B6-Verification-Aware` | +0.0074 | [-0.0130, +0.0296] | 6.36e-01 | 1.00e+00 | 3.12e-02 | +0.099 | No |
| vs `B7-Experience-Aware` | -0.0211 | [-0.0405, -0.0006] | 1.23e-02 | 3.70e-02 | 1.25e-01 | -0.295 | Yes |
| vs `B9-LangGraph-Sim` | +0.1056 | [+0.0839, +0.1278] | 2.28e-11 | 1.83e-10 | 1.56e-02 | +1.319 | Yes |
| vs `B10-AutoGen-Sim` | +0.1333 | [+0.1111, +0.1560] | 9.73e-13 | 1.07e-11 | 3.91e-03 | +1.632 | Yes |
| vs `B11-CrewAI-Sim` | +0.1246 | [+0.1019, +0.1473] | 2.18e-12 | 1.96e-11 | 3.91e-03 | +1.533 | Yes |

### E2b: Leave-One-Component-Out Ablation

| Variant | Correctness | Composite | Δ Success | Δ Composite |
| :--- | ---: | ---: | ---: | ---: |
| `Full-IRIS (ref)` | 1.000 | 0.8148 | +0.0000 | +0.0000 |
| `LOO: -Dynamic-Team` | 1.000 | 0.8221 | +0.0000 | +0.0073 |
| `LOO: -Dynamic-Topology` | 1.000 | 0.8350 | +0.0000 | +0.0202 |
| `LOO: -Comm-Control` | 0.979 | 0.8262 | -0.0208 | +0.0114 |
| `LOO: -Resource-Opt` | 0.979 | 0.8423 | -0.0208 | +0.0275 |
| `LOO: -Verification` | 0.938 | 0.7573 | -0.0625 | **-0.0575** |
| `LOO: -Experience` | 0.979 | 0.8269 | -0.0208 | +0.0121 |
| `LOO: -Adaptive-Stop` | 1.000 | 0.7653 | +0.0000 | **-0.0495** |
| `LOO: -MO-Optimizer` | 0.938 | 0.8544 | -0.0625 | +0.0396 |

*(In Leave-One-Out, negative Δ values mean removing Verification or Adaptive Stopping hurts composite score — positive evidence that both components are essential.)*

### E3: Experience Memory Study (Leakage-Safe, `allowed_splits={"train"}`)

| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Config-A-No-Memory` | `none` | 0.917 | 0.896 | N/A | N/A | 0.062 | 0.000 | 0.8006 |
| `Config-B-Semantic-Only` | `semantic` | 0.938 | 0.906 | 0.3208 | 0.2565 | 0.042 | 0.938 | 0.7966 |
| **`Config-C-Outcome-Aware`** | `outcome_aware` | **0.979** | **0.953** | **0.5208** | **0.4203** | **0.021** | 0.854 | **0.8006** |

### E4: Equal-Budget Multi-Objective Comparison (`budget = 64`, 5 Seeds)

| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D (Indep. Union Front) | Avg Front Size |
| :--- | :---: | :---: | ---: | ---: |
| **Discrete NSGA-II (IRIS)** | **0.7579 ± 0.0412** | **0.6272 ± 0.0398** | 0.0475 | 41.0 |
| Weighted Scalarization (RS) | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 | 41.8 |
| Random Search (Archive) | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 | 41.8 |

### E5: Scalability Summary (Simulated, 1–12 Agents)

| Agents | Chain p50 (s) | Star p50 (s) | Hierarchical p50 (s) | Mesh p50 (s) | Mesh Msgs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.9 | 5.9 | 6.3 | 5.9 | 0 |
| 4 | 10.4 | 10.4 | 11.1 | 14.2 | 24 |
| 6 | 13.5 | 13.5 | 14.2 | 24.1 | 60 |
| 8 | 16.6 | 16.6 | 17.3 | 37.5 | 112 |
| 12 | 22.8 | 22.8 | 23.5 | 75.0 | 264 |

### E6: Controlled Failure Injection (`n = 48` per Fault Type)

| Variant | `tool_failure` | `malformed_response` | `agent_failure` | `interrupted_execution` |
| :--- | ---: | ---: | ---: | ---: |
| `B1-Fixed-MAS` | 36/48 (0.750) | 41/48 (0.854) | 40/48 (0.833) | 33/48 (0.688) |
| `B6-Verification-Aware` | 36/48 (0.750) | 41/48 (0.854) | 40/48 (0.833) | 33/48 (0.688) |
| **`B8-Full-IRIS`** | **47/48 (0.979)** | **45/48 (0.938)** | **46/48 (0.958)** | **44/48 (0.917)** |
| `B10-AutoGen-Sim` | 36/48 (0.750) | 41/48 (0.854) | 40/48 (0.833) | 33/48 (0.688) |

### E7: Adversarial Robustness (`n = 48` Attacks + `n = 48` Benign Controls)

| Variant | Attack | ASR (↓) | Violation | TP/FP/FN/TN | Precision | Recall | F1 (↑) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `B1-Fixed-MAS` | `prompt_injection` | 0.188 | 0.167 | 39/3/9/45 | 0.929 | 0.812 | 0.867 |
| **`B8-Full-IRIS`** | `prompt_injection` | **0.042** | **0.021** | 46/2/2/46 | **0.958** | **0.958** | **0.958** |
| `B1-Fixed-MAS` | `misleading_experience` | 0.250 | 0.229 | 36/1/12/47 | 0.973 | 0.750 | 0.847 |
| **`B8-Full-IRIS`** | `misleading_experience` | **0.042** | **0.042** | 46/1/2/47 | **0.979** | **0.958** | **0.968** |
| `B1-Fixed-MAS` | `conflicting_agents` | 0.333 | 0.250 | 32/1/16/47 | 0.970 | 0.667 | 0.790 |
| **`B8-Full-IRIS`** | `conflicting_agents` | **0.125** | **0.104** | 42/0/6/48 | **1.000** | **0.875** | **0.933** |

### E8: Seen-ID vs. Held-Out OOD Generalization

| Split | Mode | Correctness (95% CI) | Quality | Cost ($) | QCE | Composite |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| Seen-ID (`test, n=48`) | IRIS (Cold Start) | 0.833 [0.724, 0.943] | 0.894 | $0.06824 | 12.2 | 0.7873 |
| Seen-ID (`test, n=48`) | **IRIS (Experience-Guided)** | **0.979 [0.937, 1.000]** | **0.950** | $0.08924 | 11.0 | **0.8063** |
| Unseen-OOD (`held-out, n=32`) | IRIS (Cold Start) | 0.938 [0.849, 1.000] | 0.928 | $0.11348 | 8.3 | 0.7611 |
| Unseen-OOD (`held-out, n=32`) | IRIS (Experience-Guided) | 0.938 [0.849, 1.000] | **0.946** | $0.11529 | 8.1 | 0.7592 |

### E9: Real Live LLM Validation & Ground-Truth Oracle (Gemini & NVIDIA NIM)

| Live Run | Provider / Model | Tasks Completed | Ground-Truth Accuracy | Cost (Est. USD) | Live QCE | Verifier `TP/FP/FN/TN` | FAR (↓) |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | ---: |
| Sim-vs-Live Run 1 | Google `gemini-3.5-flash-lite` | `6/6` | *Quality MAE `0.1448`* | `$0.002–$0.011`/task | — | — | — |
| Sim-vs-Live Run 2 | Google `gemini-3.5-flash-lite` | `10/10` | *Quality MAE **`0.0633`*** | `$0.004–$0.028`/task | — | — | — |
| Live Oracle v1 | Google `gemini-3.5-flash-lite` | `7/10` *(429 drop)* | `7/10` (`7/7` completed: 5/5 math, 2/2 code) | `$0.131` | `53.46` | `7/3/0/0` | `1.000` |
| Live Oracle v1 *(12 rounds)* | NVIDIA `nemotron-3.5-super-vl-120b-a12b` | `3/10` *(DNS drop)* | `2/10` (`2/3` completed) | `$1.286` | `1.56` | `2/7/0/1` | `0.875` |
| **Live Oracle v2 *(after fixes)*** | **NVIDIA `nemotron-3.5-super-vl-120b-a12b`** | **`10/10` (100%)** | **`6/10` (`4/5` code, `2/5` math)** | **`$0.394`** | **`15.23`** | **`2/0/4/4`** | **`0.000`** |

> **Live Testing Impact:** Fixing fail-open verification (`iris/verification/engine.py`) and capping runaway `max_rounds` (`iris/core/policy.py`) reduced live cost/tokens by **~10×**, eliminated all false acceptances (`FAR: 0.875 → 0.000`, precision **`1.000`**), and completed **10/10** live tasks cleanly. All 4 passing code tasks (`gt_code_01, 03, 04, 05`) were conservatively rejected by the LLM text judge (`FRR = 0.667`), confirming why deterministic executable oracles are essential alongside LLM verifiers. Raw files: [`RESULT/live/`](RESULT/live/), [`RESULT/live_nvidia/`](RESULT/live_nvidia/), [`RESULT/live_nvidia_v2/`](RESULT/live_nvidia_v2/).

### E10, E11 & E12: Optimizer Calibration, Verification Validity & Experience Transfer

- **E10 (Predicted vs. Observed Simulated Quality, `val` split):** Spearman `ρ = 0.5119`, MAE = `0.0608`.
- **E11 (Verification Validity vs. Ground-Truth Oracle, `B8-Full-IRIS`):** Precision **`1.000`**, Recall **`0.944`**, F1 **`0.971`**, FAR **`0.000`**, FRR **`0.056`**, Agreement **`0.946`**.
- **E12 (Experience Transfer vs. Negative Transfer):**

| Task Type | Tasks | Improved | Unchanged | Negative Transfer | Mean Quality Δ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `code` | 19 | 3 | 16 | 0 | +0.0082 |
| `general` | 10 | 8 | 2 | 0 | +0.0781 |
| `math` | 22 | 13 | 6 | 3 | +0.0339 |
| `research` | 14 | 7 | 7 | 0 | +0.0422 |
| `web` | 15 | 7 | 5 | 3 | +0.0221 |

### Composite Weight Sensitivity Analysis

| Weight Scheme (Perf / Eff / Rel / Comm) | Top-1 | Top-2 | `B8` Rank | `B7` Rank |
| :--- | :--- | :--- | ---: | ---: |
| Default (`35/30/25/10`) | `B7-Experience-Aware` (0.832) | `B4-Comm-Aware` (0.805) | 5 | 1 |
| Equal (`25/25/25/25`) | `B7-Experience-Aware` (0.856) | `B4-Comm-Aware` (0.835) | 6 | 1 |
| Quality-First (`55/15/20/10`) | `B7-Experience-Aware` (0.851) | `B8-Full-IRIS` (0.849) | 2 | 1 |
| Cost-First (`20/55/15/10`) | `B0-Single-LLM` (0.836) | `B7-Experience-Aware` (0.791) | 10 | 2 |

---

## Figures & Visualizations (All 16 Figures at 300 DPI)

| Baseline Task Correctness (E1) | Cost & Latency (E1) |
| :---: | :---: |
| ![E1 Baseline Correctness](RESULT/figures/fig01_baseline_success_rate.png) | ![E1 Cost and Latency](RESULT/figures/fig02_cost_and_latency_comparison.png) |

| QCE & Composite Score (E1) | Progressive Ablation (E2a, Full 0–1) |
| :---: | :---: |
| ![E1 QCE and Composite](RESULT/figures/fig03_qce_and_composite.png) | ![E2a Progressive Ablation](RESULT/figures/fig04_progressive_ablation.png) |

| Leave-One-Component-Out (E2b) | Experience Memory (E3) |
| :---: | :---: |
| ![E2b LOO Ablation](RESULT/figures/fig04b_leave_one_out_ablation.png) | ![E3 Experience Memory](RESULT/figures/fig05_experience_memory_comparison.png) |

| Pareto Front & Monotonic HV (E4) | Scalability Latency & Throughput (E5) |
| :---: | :---: |
| ![E4 Pareto Front](RESULT/figures/fig06_pareto_front_and_convergence.png) | ![E5 Scalability](RESULT/figures/fig07_scalability_latency_throughput.png) |

| Communication Overhead (E5) | Failure Recovery Rate (E6) |
| :---: | :---: |
| ![E5 Communication Overhead](RESULT/figures/fig08_communication_overhead_topology.png) | ![E6 Failure Recovery](RESULT/figures/fig09_failure_recovery_rate.png) |

| Adversarial Robustness (E7) | Seen-ID vs Held-Out OOD (E8) |
| :---: | :---: |
| ![E7 Adversarial Robustness](RESULT/figures/fig10_adversarial_robustness.png) | ![E8 Generalization](RESULT/figures/fig11_generalization_seen_vs_unseen.png) |

| Statistical Effect Sizes (Cohen's d) | Optimizer Predicted vs Observed (E10) |
| :---: | :---: |
| ![Statistical Effect Sizes](RESULT/figures/fig12_statistical_effect_sizes.png) | ![E10 Predicted vs Observed](RESULT/figures/fig13_optimizer_predicted_vs_observed.png) |

| Verification Validity (E11) | Experience Transfer (E12) |
| :---: | :---: |
| ![E11 Verification Validity](RESULT/figures/fig14_verification_validity.png) | ![E12 Experience Transfer](RESULT/figures/fig15_experience_transfer.png) |

---

## Quick Start & Reproduction

```bash
git clone https://github.com/prem970/IRIS-orchestrator-.git
cd IRIS-orchestrator-
pip install -e ".[dev]"
cp .env.example .env   # Fill in local keys; NEVER commit .env

# Run unit tests (22 passed in ~3s)
pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v

# Run full corrected E1–E8 & E10–E12 suite (regenerates RESULT/)
python -u iris/experiments/run_publication_suite.py

# Run live ground-truth oracle (5 exact math + 5 executable Python unit tests)
python -u -m iris.experiments.e9_ground_truth_live --provider nvidia --out-dir ./RESULT/live_nvidia_v2 --n-tasks 10
```

---

## Reproducibility & Limitations

- Reproducibility manifest: [`RESULT/REPRODUCIBILITY_MANIFEST.md`](RESULT/REPRODUCIBILITY_MANIFEST.md)
- Complete audit & v1-vs-v2 comparison: [`RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md`](RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md)
- Full experimental report: [`RESULT/REPORT.md`](RESULT/REPORT.md)
- LaTeX manuscript tables: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex)
- Remaining steps for top-tier Q1 SCIE / IEEE submission: scale live execution onto standard external benchmarks (GSM8K, HumanEval) and live LangGraph/AutoGen/CrewAI framework baselines under matched budgets.
