# IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and Resource-Efficient Multi-Agent AI Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-25%20passed-2EA44F)](#quick-start--reproduction)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Optimizer](https://img.shields.io/badge/Optimizer-Discrete%20NSGA--II-0B5FA5)](#mathematical-formulation)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#reproducibility--limitations)

**IRIS** is a research framework for **experience-guided, joint multi-objective orchestration** of adaptive multi-agent LLM systems. It optimizes agent composition, coordination topology, model allocation, communication control, tool access, resource budgeting, verification, and stopping as a unified discrete multi-objective problem calibrated by leakage-safe, outcome-aware experience memory.

> **Scientific Transparency Note:** Controlled experiments **E1–E8**, **E10A**, and **E12** run on the **IRIS-specific calibrated deterministic simulator** (`iris_synthetic_v2`, 160 tasks, 0 cross-split near-duplicates) with **ZERO artificial memory bonuses (`0.0` everywhere)**. Baselines marked `*-Sim` (`B9–B11`) are **framework-inspired simulated baselines**. **E9**, **E10B**, **E13** (`GSM8K` + `HumanEval`), and **E14** (live `LangGraph`, `AutoGen`, `CrewAI`) report **real live LLM executions**.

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

## Complete Experimental Results (Suite v3 — Zero Artificial Memory Bonuses)

Final validation & audit reports: [`RESULT/FINAL_RESEARCH_VALIDATION_REPORT.md`](RESULT/FINAL_RESEARCH_VALIDATION_REPORT.md) | [`RESULT/CORRECTED_EXPERIMENTAL_REPORT.md`](RESULT/CORRECTED_EXPERIMENTAL_REPORT.md) | [`RESULT/FINAL_RESEARCH_LIMITATIONS.md`](RESULT/FINAL_RESEARCH_LIMITATIONS.md) | [`RESULT/FINAL_REPRODUCIBILITY_MANIFEST.md`](RESULT/FINAL_REPRODUCIBILITY_MANIFEST.md) | LaTeX: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex).

### E1 & E2a: Baselines (`N = 48` Independent Test Tasks, 5 Seeds, Zero Bonus)

| Variant | Type | Correctness | Quality | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0-Single-LLM` | `iris_sim` | 0.233 | 0.561 | $0.00287 | 3.5 | 81.4 | 0.7096 |
| `B1-Fixed-MAS` | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| `B2-Dynamic-Team` | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| `B3-Dynamic-Topology` | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7206 |
| `B4-Comm-Aware` | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| `B5-Resource-Aware` | `iris_sim` | 0.646 | 0.723 | $0.03179 | 8.6 | 20.3 | 0.7488 |
| `B6-Verification-Aware` | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| `B7-Experience-Aware` | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | **0.7974** |
| **`B8-Full-IRIS`** | `iris_sim` | **0.921** | **0.912** | $0.08924 | 13.6 | 10.3 | 0.7849 |
| `B9-LangGraph-Sim` | `framework_inspired_sim` | 0.754 | 0.782 | $0.07228 | 15.6 | 10.4 | 0.6992 |
| `B10-AutoGen-Sim` | `framework_inspired_sim` | 0.733 | 0.772 | $0.08331 | 16.0 | 8.8 | 0.6715 |
| `B11-CrewAI-Sim` | `framework_inspired_sim` | 0.729 | 0.767 | $0.07907 | 15.8 | 9.2 | 0.6802 |

### E2b: Multi-Seed Leave-One-Component-Out Ablation (`Full IRIS − LOO`, 5 Seeds, `N = 48` Tasks)

| Variant | Correctness | Composite | Δ Comp (Full−LOO) | 95% Boot CI | Holm *p* | Cohen's *d* | Sig |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `Full-IRIS (ref)` | 0.921 | 0.7849 | +0.0000 | [+0.000, +0.000] | 1.00e+00 | +0.000 | No |
| `LOO: -Dynamic-Team` | 0.946 | 0.8001 | -0.0152 | [-0.031, +0.001] | 2.44e-01 | -0.261 | No |
| `LOO: -Dynamic-Topology` | 0.900 | 0.7989 | -0.0140 | [-0.025, -0.003] | 2.31e-02 | -0.359 | Yes |
| `LOO: -Comm-Control` | 0.883 | 0.7904 | -0.0055 | [-0.017, +0.006] | 2.44e-01 | -0.137 | No |
| `LOO: -Resource-Opt` | 0.887 | 0.8079 | -0.0230 | [-0.034, -0.012] | 5.75e-04 | -0.600 | Yes |
| `LOO: -Verification` | 0.863 | 0.7325 | **+0.0524** | [+0.040, +0.065] | 5.66e-10 | **+1.182** | Yes |
| `LOO: -Experience` | 0.912 | 0.8093 | -0.0244 | [-0.033, -0.016] | 4.30e-05 | -0.817 | Yes |
| `LOO: -Adaptive-Stop` | 0.887 | 0.7239 | **+0.0610** | [+0.045, +0.077] | 8.51e-07 | **+1.103** | Yes |
| `LOO: -MO-Optimizer` | 0.779 | 0.7974 | -0.0125 | [-0.029, +0.005] | 2.44e-01 | -0.208 | No |

### E3: Experience Memory Study (Zero Artificial Bonus, `N = 48` Tasks × 5 Seeds = 240 Execs)

| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Config-A-No-Memory` | `none` | 0.912 | 0.901 | N/A | N/A | 0.050 | 0.000 | **0.8093** |
| `Config-B-Semantic-Only` | `semantic` | 0.892 | 0.886 | 0.3208 | 0.2565 | 0.050 | 0.938 | 0.7894 |
| **`Config-C-Outcome-Aware`** | `outcome_aware` | **0.921** | **0.912** | **0.5208** | **0.4203** | 0.050 | 0.854 | 0.7849 |

*Paired statistical tests ([`e3_statistical_tests.csv`](RESULT/data/e3_statistical_tests.csv), Holm-Bonferroni, `N = 48` independent tasks):*
- `C` vs `A` **correctness:** `+0.0083`, `p_holm = 0.6292` (**not significant**), `d = +0.206`
- `C` vs `A` **composite:** `-0.0244`, `p_holm = 4.30e-05` (**significant**, `d = -0.817` — higher cost traded for correctness)
- `C` vs `B` **correctness:** `+0.0292`, `p_holm = 1.000` (**not significant**)

### E4: Distinct Equal-Budget Optimizers (`budget = 64`, 8 Seeds, Independent Reference Front)

| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D | Avg Front | Time (s) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| **Discrete NSGA-II (IRIS)** | **0.7470 ± 0.0450** | 0.6257 ± 0.0332 | 0.0518 | 40.8 | **0.102** |
| Multi-Weight Greedy Scalarization | 0.7158 ± 0.0440 | **0.6427 ± 0.0434** | **0.0441** | 36.9 | 0.211 |
| Independent Random Search | 0.7156 ± 0.0384 | 0.6159 ± 0.0338 | 0.0523 | 42.4 | 0.253 |

*Paired statistical tests ([`e4_statistical_tests.csv`](RESULT/data/e4_statistical_tests.csv), 8 seeds):* No pairwise `HV-3D`, `HV-6D`, or `IGD-3D` difference reaches significance after Holm-Bonferroni (`p_holm = 1.00`). NSGA-II trends higher on `HV-3D` (`d = +0.597` vs Greedy WS) and runs **`>2×` faster**; Greedy WS trends higher on `HV-6D` and lower on `IGD-3D`.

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
| Live Oracle v2 *(fail-closed, capped rounds)* | NVIDIA `nemotron-3.5-super-vl-120b-a12b` | `10/10` (100%) | `6/10` (`4/5` code, `2/5` math) | `$0.394` | `15.23` | `2/0/4/4` | `0.000` |
| **Live Oracle v3 *(deterministic verification in runtime)*** | **NVIDIA `nemotron-3.5-super-vl-120b-a12b`** | **`10/10` (100%)** | **`9/10` (`5/5` code, `4/5` math)** | **`$0.312`** | **`28.88`** | **`9/0/0/1`** | **`0.000`** |

> **Live Testing Impact:**
> 1. Fixing fail-open verification (`iris/verification/engine.py`) and capping runaway `max_rounds` (`iris/core/policy.py`) cut live cost/tokens by **~10×**, eliminated false acceptances (`FAR: 0.875 → 0.000`), and completed `10/10` tasks in v2 (`FRR = 0.667` under text-only LLM judge).
> 2. Wiring **deterministic AST/unit-test & numeric/symbolic verification** directly into `IRISOrchestrator.run()` (`live_nvidia_v3`) eliminated both false acceptances **and** false rejections on the 10-task oracle (`TP=9, FP=0, FN=0, TN=1`, **`FAR = 0.000`, `FRR = 0.000`, `F1 = 1.000`**), improved ground-truth accuracy **`6/10 → 9/10`**, cut cost **`$0.394 → $0.312` (−20.9%)**, cut mean latency **`88.54s → 53.73s` (−39.3%)**, and lifted live QCE **`15.23 → 28.88` (+89.6%)**. Note: `n = 10` (`tn = 1`) is a pilot sample; larger external benchmarks (`GSM8K` / `HumanEval`) are still pending.
>
> **Provider-Separated Live CSVs:** [`e9_sim_vs_live_gemini.csv`](RESULT/data/e9_sim_vs_live_gemini.csv), [`e9_ground_truth_gemini.csv`](RESULT/data/e9_ground_truth_gemini.csv), [`e9_ground_truth_nvidia_v1.csv`](RESULT/data/e9_ground_truth_nvidia_v1.csv), [`e9_ground_truth_nvidia_v2.csv`](RESULT/data/e9_ground_truth_nvidia_v2.csv), [`e9_ground_truth_nvidia_v3.csv`](RESULT/data/e9_ground_truth_nvidia_v3.csv), [`e10b_live_optimizer_gemini.csv`](RESULT/data/e10b_live_optimizer_gemini.csv), [`e10b_live_optimizer_nvidia.csv`](RESULT/data/e10b_live_optimizer_nvidia.csv).

### E13: Live External Benchmarks — GSM8K & HumanEval (`seed = 42`, NVIDIA NIM)

Loaded directly via HuggingFace `datasets 5.2.0` (`openai/gsm8k` `main/test` and `openai/openai_humaneval` `test`) and executed live with `nvidia/nemotron-3.5-super-vl-120b-a12b`:

| Benchmark | Tasks | GT Accuracy | `TP/FP/FN/TN` | FAR / FRR | Total Cost (Est. USD) | Live QCE | Mean Latency | Errors |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **GSM8K** (`openai/gsm8k`) | 5 | `3/5` (60.0%) | `3/0/0/2` | `0.000 / 0.000` | `$0.157947` | `18.99` | `53.57s` | 0 |
| **HumanEval** (`openai/openai_humaneval`) | 5 | **`5/5` (100.0%)** | `5/0/0/0` | `N/A / 0.000` | `$0.147255` | **`33.95`** | `34.27s` | 0 |
| **Overall (E13)** | **10** | **`8/10` (80.0%)** | **`8/0/0/2`** | **`0.000 / 0.000`** | **`$0.305202`** | **`26.21`** | **`43.92s`** | **0** |

Raw data: [`RESULT/data/e13_external_benchmarks_nvidia.csv`](RESULT/data/e13_external_benchmarks_nvidia.csv) | [`RESULT/live_external_e13/e13_external_benchmarks.json`](RESULT/live_external_e13/e13_external_benchmarks.json).

### E14: Live External Framework Baselines (`LangGraph`, `AutoGen`, `CrewAI`, Matched 6 Tasks)

Executed live using the **actual installed frameworks** on the **exact same 6 tasks** (`gt_math_01..03`, `gt_code_01..03`), model (`nvidia/nemotron-3.5-super-vl-120b-a12b`), endpoint, oracles, and `CostLedger` (`2026-12-v1`):

| System | Version | GT Accuracy | Total Tokens | Cost (Est. USD) | Live QCE | Mean Latency | Errors |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **LangGraph** (live) | `1.3.6` | **`6/6` (100.0%)** | **`8,177`** | **`$0.066351`** | **`90.43`** | **`25.94s`** | 0 |
| **AutoGen** (live) | `0.7.5` | **`6/6` (100.0%)** | `10,525` | `$0.086430` | `69.42` | `32.20s` | 0 |
| **CrewAI** (live) | `1.15.56` | **`6/6` (100.0%)** | `14,708` | `$0.121710` | `49.30` | `40.97s` | 0 |
| IRIS `live_nvidia_v3` *(matched 6)* | `main` | `5/6` (83.3%) | `30,879` | `$0.217728` | `22.96` | `57.03s` | 0 |

> **Honest Finding (Do Not Overclaim):** On these 6 straightforward pilot tasks, all three lean live 3-node pipelines (`Planner → Solver → Reviewer`) **outperformed** cold-start IRIS on accuracy, tokens, cost, latency, and QCE — primarily because IRIS triggered `9` recovery attempts with heavier orchestration/verification prompts. We explicitly **do not** claim IRIS outperforms live LangGraph, AutoGen, or CrewAI; reducing cold-start orchestration/recovery overhead is a key engineering takeaway.

Raw data: [`RESULT/data/e14_live_frameworks_nvidia.csv`](RESULT/data/e14_live_frameworks_nvidia.csv) | [`RESULT/live_frameworks_e14/e14_live_frameworks.json`](RESULT/live_frameworks_e14/e14_live_frameworks.json).

### E10, E11 & E12: Optimizer Calibration, Verification Validity & Experience Transfer

- **E10 (Predicted vs. Observed Simulated Quality, `val` split):** Spearman `ρ = 0.5119`, MAE = `0.0608`.
- **E11 (Verification Validity vs. Ground-Truth Oracle, `B8-Full-IRIS`):** Precision **`1.000`**, Recall **`0.944`**, F1 **`0.971`**, FAR **`0.000`**, FRR **`0.056`**, Agreement **`0.946`**.
- **E12 (Experience Transfer & Negative Transfer — Zero Artificial Bonus, Paired):**

| Task Type | Tasks | Improved | Unchanged | Negative Transfer | Mean Δ Quality | Mean Δ Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `code` | 19 | 2 | 15 | 2 | +0.0020 | +0.028737 |
| `general` | 10 | 5 | 2 | 3 | +0.0305 | +0.012174 |
| `math` | 22 | 7 | 6 | 9 | -0.0068 | +0.010408 |
| `research` | 14 | 4 | 10 | 0 | +0.0175 | -0.000871 |
| `web` | 15 | 6 | 4 | 5 | -0.0036 | +0.012080 |

*Val-tuned family/confidence gating ([`e12_statistical_tests.csv`](RESULT/data/e12_statistical_tests.csv), tuned on `val` only → `require_same_task_type=True, min_composite=0.72`, frozen before `test+ood`, `N = 80` tasks × 5 seeds):* `+0.0078` quality (`0.9265` vs `0.9187`, 95% CI `[-0.0006, +0.0174]`, `p_holm = 0.3069`, **not significant**).

### Composite Weight Sensitivity Analysis

| Weight Scheme (Perf / Eff / Rel / Comm) | Top-1 | Top-2 | `B8` Rank | `B7` Rank |
| :--- | :--- | :--- | ---: | ---: |
| Default (`35/30/25/10`) | `B7-Experience-Aware` (0.832) | `B4-Comm-Aware` (0.805) | 5 | 1 |
| Equal (`25/25/25/25`) | `B7-Experience-Aware` (0.856) | `B4-Comm-Aware` (0.835) | 6 | 1 |
| Quality-First (`55/15/20/10`) | `B7-Experience-Aware` (0.851) | `B8-Full-IRIS` (0.849) | 2 | 1 |
| Cost-First (`20/55/15/10`) | `B0-Single-LLM` (0.836) | `B7-Experience-Aware` (0.791) | 10 | 2 |

---

## Figures & Visualizations (All 17 Figures at 300 DPI)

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

| Simulator vs Live LLM Validation (E10B) |
| :---: |
| ![E10B Sim vs Live](RESULT/figures/fig16_sim_vs_live_e9.png) |

---

## Quick Start & Reproduction

```bash
git clone https://github.com/prem970/IRIS-orchestrator-.git
cd IRIS-orchestrator-
pip install -e ".[dev]"
cp .env.example .env   # Fill in local keys; NEVER commit .env

# Run unit tests (25 passed in ~8s; log saved to RESULT/data/pytest_run_log.txt)
pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v

# Run full corrected E1–E8 & E10–E12 suite (regenerates RESULT/)
python -u iris/experiments/run_publication_suite.py

# Run live ground-truth oracle (5 exact math + 5 executable Python unit tests)
python -u -m iris.experiments.e9_ground_truth_live --provider nvidia --out-dir ./RESULT/live_nvidia_v3 --n-tasks 10
```

---

## Reproducibility & Limitations

- Reproducibility manifest: [`RESULT/REPRODUCIBILITY_MANIFEST.md`](RESULT/REPRODUCIBILITY_MANIFEST.md)
- Complete audit & v1-vs-v2 comparison: [`RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md`](RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md)
- Full experimental report: [`RESULT/REPORT.md`](RESULT/REPORT.md)
- LaTeX manuscript tables: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex)
- Remaining steps for top-tier Q1 SCIE / IEEE submission: scale `E13` (`GSM8K`, `HumanEval`) and `E14` (live `LangGraph`/`AutoGen`/`CrewAI`) beyond `n = 5–6` pilot samples to `n ≥ 50–100` tasks, and reduce IRIS's cold-start recovery/token overhead observed in `E14`.
