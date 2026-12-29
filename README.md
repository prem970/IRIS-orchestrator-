# IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and Resource-Efficient Multi-Agent AI Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-22%20passed-2EA44F)](#running-tests)
[![Optimizer](https://img.shields.io/badge/Optimizer-Discrete%20NSGA--II-0B5FA5)](#mathematical-formulation)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#reproducibility--limitations)

**IRIS** is a research framework for **experience-guided, joint multi-objective orchestration** of adaptive multi-agent LLM systems. It formulates agent composition, coordination topology, model allocation, communication control, tool access, resource budgeting, verification, and stopping as a unified discrete multi-objective optimization problem calibrated by leakage-safe, outcome-aware experience memory.

> **Scientific Transparency Note:** Current benchmark results in [`RESULT/`](RESULT/) are produced by the **IRIS-specific calibrated deterministic simulator** (`iris_synthetic_v2`, 160 tasks) to isolate orchestration policy behavior from worker-LLM variance. External baselines labeled `*-Sim` are **framework-inspired simulated baselines**, not live framework runs. **E9 (Live LLM Execution Validation)** is currently **`PENDING`** (local Ollama offline; runnable via [`iris/experiments/e9_live_validation.py`](iris/experiments/e9_live_validation.py)).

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
   │  Asynchronous role execution with topology-gated, relevance-filtered messaging
   ▼
5. Verification & Recovery     (iris/verification/engine.py, recovery.py, core/cost_accounting.py)
   │  Independent ground_truth_correct vs verification_passed + specialist recovery + CostLedger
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

All empirical cost, latency, and message observations are normalized using [`ObjectiveNormalizer`](iris/core/optimizer.py) **fitted strictly on `train` traces only**. Both **6D full-space HV** and **3D projected `[1-Q, C, L]` HV** are reported separately alongside **IGD computed against an independent union reference front**.

---

## Summary of Corrected Results (Suite v2 — Simulated Benchmark)

Full tables, raw CSVs, LaTeX tables, and audit comparisons against archived `v1` results are in [`RESULT/REPORT.md`](RESULT/REPORT.md) and [`RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md`](RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md).

### E1: Baselines (`n = 48` Independent Test Tasks, 5 Seeds Aggregated Per Task)

| Variant | Type | Correctness | Quality | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0-Single-LLM` | `iris_sim` | 0.233 | 0.561 | $0.00287 | 3.5 | 81.4 | 0.7096 |
| `B1-Fixed-MAS` | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| `B4-Comm-Aware` | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| `B7-Experience-Aware` | `iris_sim` | 0.854 | 0.847 | $0.03504 | 10.8 | 24.4 | **0.8260** |
| **`B8-Full-IRIS`** | `iris_sim` | **0.963** | **0.954** | $0.08924 | 13.6 | 10.8 | 0.8048 |
| `B9-LangGraph-Sim` | `framework_inspired_sim` | 0.754 | 0.782 | $0.07228 | 15.6 | 10.4 | 0.6992 |
| `B10-AutoGen-Sim` | `framework_inspired_sim` | 0.733 | 0.772 | $0.08331 | 16.0 | 8.8 | 0.6715 |
| `B11-CrewAI-Sim` | `framework_inspired_sim` | 0.729 | 0.767 | $0.07907 | 15.8 | 9.2 | 0.6802 |

> **Honest Trade-Off & Statistics:** After removing pseudoreplication (aggregating 5 seeds within each of the 48 independent tasks), `B8-Full-IRIS` significantly outperforms `B0`, `B1`, `B5`, `B9-Sim`, `B10-Sim`, and `B11-Sim` on composite score (Holm-Bonferroni Wilcoxon `p < 0.001`), while `B8` vs `B4` / `B6` is **not significant** on composite score (`p_holm = 1.00`, `d = +0.099`) and `B7-Experience-Aware` leads composite score under default/equal/quality-first weights due to lower cost.

### E3: Experience Memory Study (Leakage-Safe, `allowed_splits={"train"}`)

| Config | Mode | Correctness | P@5 | R@5 | Repeat Fail | Decisions Changed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.917 | N/A | N/A | 0.062 | 0.000 |
| Config-B-Semantic-Only | `semantic` | 0.938 | 0.3208 | 0.2565 | 0.042 | 0.938 |
| **Config-C-Outcome-Aware** | `outcome_aware` | **0.979** | **0.5208** | **0.4203** | **0.021** | 0.854 |

### E4: Equal-Budget Multi-Objective Comparison (`budget = 64`, 5 Seeds)

| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D (Indep. Union Front) |
| :--- | :---: | :---: | ---: |
| **Discrete NSGA-II (IRIS)** | **0.7579 ± 0.0412** | **0.6272 ± 0.0398** | 0.0475 |
| Random Search (Archive) | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 |
| Weighted Scalarization (RS) | 0.7313 ± 0.0367 | 0.6172 ± 0.0274 | 0.0431 |

---

## Figures & Visualizations

All 16 publication-ready 300-DPI figures are stored in [`RESULT/figures/`](RESULT/figures/):

| Baseline Task Correctness (E1) | Cost & Latency (E1) |
| :---: | :---: |
| ![E1 Baseline Correctness](RESULT/figures/fig01_baseline_success_rate.png) | ![E1 Cost and Latency](RESULT/figures/fig02_cost_and_latency_comparison.png) |

| Progressive Ablation (E2a, Full 0–1) | Leave-One-Component-Out (E2b) |
| :---: | :---: |
| ![E2a Progressive Ablation](RESULT/figures/fig04_progressive_ablation.png) | ![E2b LOO Ablation](RESULT/figures/fig04b_leave_one_out_ablation.png) |

| Experience Memory (E3) | Pareto Front & Monotonic HV (E4) |
| :---: | :---: |
| ![E3 Experience Memory](RESULT/figures/fig05_experience_memory_comparison.png) | ![E4 Pareto Front](RESULT/figures/fig06_pareto_front_and_convergence.png) |

| Failure Recovery (E6) | Adversarial Robustness (E7) |
| :---: | :---: |
| ![E6 Failure Recovery](RESULT/figures/fig09_failure_recovery_rate.png) | ![E7 Adversarial Robustness](RESULT/figures/fig10_adversarial_robustness.png) |

| Seen-ID vs Held-Out OOD (E8) | Verification Validity (E11) |
| :---: | :---: |
| ![E8 Generalization](RESULT/figures/fig11_generalization_seen_vs_unseen.png) | ![E11 Verification Validity](RESULT/figures/fig14_verification_validity.png) |

Additional figures: `fig03_qce_and_composite.png`, `fig07_scalability_latency_throughput.png`, `fig08_communication_overhead_topology.png`, `fig12_statistical_effect_sizes.png`, `fig13_optimizer_predicted_vs_observed.png`, `fig15_experience_transfer.png`.

---

## Quick Start & Reproduction

```bash
git clone https://github.com/prem970/IRIS-orchestrator-.git
cd IRIS-orchestrator-
pip install -e ".[dev]"
cp .env.example .env   # Fill in local keys; NEVER commit .env

# Run unit tests (22 fast tests covering optimizer, leakage, CostLedger, stats, benchmark)
pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v

# Run full corrected E1–E8 & E10–E12 suite (regenerates RESULT/)
python -u iris/experiments/run_publication_suite.py

# Run E9 live LLM validation once Ollama or a cloud provider is active
python -m iris.experiments.e9_live_validation --n-tasks 12 --provider ollama
```

---

## Reproducibility & Limitations

- Full manifest: [`RESULT/REPRODUCIBILITY_MANIFEST.md`](RESULT/REPRODUCIBILITY_MANIFEST.md)
- Complete audit & validation report: [`RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md`](RESULT/FINAL_CODE_AUDIT_AND_RESEARCH_VALIDATION.md)
- LaTeX manuscript tables: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex)
- Key remaining steps before Q1 SCIE / IEEE submission: run **E9** against live LLMs, evaluate on at least one standard external benchmark (GSM8K/HumanEval), run live LangGraph/AutoGen/CrewAI baselines, and rotate any previously exposed API credentials.
