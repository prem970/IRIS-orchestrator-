# IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and Resource-Efficient Multi-Agent AI Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-25%20passed-2EA44F)](#running-tests)
[![Optimizer](https://img.shields.io/badge/Optimizer-NSGA--II%20%2B%20Pareto-0B5FA5)](#mathematical-formulation)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#citation)

**IRIS** is a research framework for **experience-guided, joint multi-objective orchestration** of adaptive multi-agent LLM systems. Rather than treating agent selection, topology, communication, model routing, tool access, resource budgeting, verification, and stopping as fixed rules or isolated heuristics, IRIS frames them as a single closed-loop optimization problem calibrated by outcome-aware experience memory.

---

## Table of Contents

- [Core Contribution & Architecture](#core-contribution--architecture)
- [Mathematical Formulation](#mathematical-formulation)
- [Key Experimental Results (E1–E8)](#key-experimental-results-e1e8)
- [Figures & Visualizations](#figures--visualizations)
- [Quick Start](#quick-start)
- [Running Experiments](#running-experiments)
- [Running Tests](#running-tests)
- [Supported Benchmarks & LLM Providers](#supported-benchmarks--llm-providers)
- [Project Structure](#project-structure)
- [Reproducibility & Evaluation Protocol](#reproducibility--evaluation-protocol)
- [Citation](#citation)

---

## Core Contribution & Architecture

IRIS implements a 6-layer closed-loop orchestration feedback pipeline:

```text
Task Input
   │
   ▼
1. Task State Encoder          (iris/core/task_encoder.py)
   │  15-dim feature vector: task type, complexity, multi-hop, tool/code/math flags, budgets
   ▼
2. Experience Retriever        (iris/memory/retriever.py, store.py)
   │  Leakage-safe retrieval: none | semantic | outcome_aware (similarity + utility + reliability)
   ▼
3. Joint Orchestration Policy  (iris/core/policy.py, optimizer.py)
   │  NSGA-II multi-objective optimizer over O_t = (A, T, M, C, U, R, V, Z)
   │  ├── A: Agent Composition       (planner, researcher, coder, verifier, summarizer, critic)
   │  ├── T: Coordination Topology   (chain, star, hierarchical, mesh)
   │  ├── M: Model Tier Allocation   (fast, default, strong)
   │  ├── C: Communication Policy    (full, static, IRIS topology-gated + redundancy pruning)
   │  ├── U: Tool Allocation         (role-scoped tool access)
   │  ├── R: Resource Allocation     (token, cost, and latency budgets per agent)
   │  ├── V: Verification Policy     (self-consistency, cross-agent, LLM-judge)
   │  └── Z: Stopping Policy         (fixed, confidence, IRIS marginal gain/cost ratio)
   ▼
4. Dynamic Multi-Agent Runtime (iris/orchestrator.py, agents/, communication/, topology/)
   │  Asynchronous role execution with topology-gated, relevance-filtered messaging
   ▼
5. Verification & Recovery     (iris/verification/engine.py, recovery.py)
   │  Multi-strategy verification with automated RecoveryOrchestrator retry loop
   ▼
6. Reflection & Memory Update  (iris/memory/reflection.py, trace.py)
      Outcome attribution, lesson extraction, persisted auditable trace for future tasks
```

### What Makes IRIS Different

- **Formal Multi-Objective Optimization:** Real NSGA-II non-dominated sorting and crowding distance selection over feasible orchestration configurations, with Hypervolume (`HV`) and Inverted Generational Distance (`IGD`) evaluation.
- **Outcome-Aware Experience Retrieval (Config A vs B vs C):** Goes beyond plain semantic similarity by ranking historical traces jointly on similarity, execution outcome utility, and verification reliability — with strict `exclude_task_ids` and `allowed_splits` leakage prevention.
- **True Progressive Ablation (`B0 → B8`):** Every ablation flag (`use_dynamic_topology`, `use_comm_control`, `use_resource_optimization`, `use_verification`, `use_experience`, `comm_mode`, `stopping_mode`, `optimization_mode`) is wired directly into `PolicyConfig` and `IRISOrchestrator`.
- **Statistical Rigor:** Built-in paired *t*-test, Wilcoxon signed-rank test, paired Cohen's *d* effect sizes, 95% confidence intervals, and Holm-Bonferroni multiple-comparison correction.
- **Quality-Adjusted Cost (`QCE`):** Reports `Successful Tasks / Total Cost` and `Cost per Successful Task` so lower cost is never confused with lower quality.

---

## Mathematical Formulation

At each task state $s_t$, IRIS selects an 8-tuple orchestration configuration $x = (A, T, M, C, U, R, V, Z) \in \mathcal{X}$ solving:

$$\max_{x \in \mathcal{X}} F(x) = [\,Q(x),\; S(x),\; R(x)\,], \qquad \min_{x \in \mathcal{X}} G(x) = [\,C(x),\; L(x),\; M(x)\,]$$

| Symbol | Objective | Direction |
| :--- | :--- | :---: |
| $Q(x)$ | Output quality (rubric / verification score) | ↑ |
| $S(x)$ | Task success probability | ↑ |
| $R(x)$ | Reliability & fault-recovery capability | ↑ |
| $C(x)$ | Normalized execution cost (USD) | ↓ |
| $L(x)$ | Normalized end-to-end latency | ↓ |
| $M(x)$ | Normalized communication overhead | ↓ |

Objective estimates blend analytical task-state priors with **kernel-weighted Bayesian calibration** from retrieved experiences:

$$\text{score}(t, q) = \alpha \cdot \text{sim}(t, q) + \beta \cdot \text{outcome\_utility}(t) + \gamma \cdot \text{reliability}(t)$$

with default weights $(\alpha, \beta, \gamma) = (0.45, 0.40, 0.15)$ in [`iris/memory/retriever.py`](iris/memory/retriever.py).

---

## Key Experimental Results (E1–E8)

> **Evaluation Note (*OrchBench* Principle):** Following the deterministic-isolation principle (separating orchestration policy quality from stochastic worker-LLM variance), all 8 priority experiments were executed on a **120-task multi-category benchmark** (`train=48`, `val=16`, `test=36`, `ood_test=16`, zero test leakage) across 5 random seeds for E1/E2. Full tables, raw CSVs, and LaTeX source are in [`RESULT/`](RESULT/).

### E1 & E2: Baselines (`B0–B11`) and Progressive Ablation (`B0 → B8`)

| Variant | Success Rate | Quality | Tokens | Cost (USD) | Latency (s) | Messages | QCE (↑) | Composite (↑) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B0-Single-LLM` | 0.261 | 0.560 | 1,550 | $0.00310 | 3.5 | 0.0 | 84.2 | 0.7162 |
| `B1-Fixed-MAS` | 0.817 | 0.817 | 13,336 | $0.05950 | 14.2 | 6.3 | 13.7 | 0.7631 |
| `B2-Dynamic-Team` | 0.817 | 0.817 | 13,336 | $0.05950 | 14.2 | 6.3 | 13.7 | 0.7631 |
| `B3-Dynamic-Topology` | 0.817 | 0.817 | 13,317 | $0.05945 | 14.2 | 6.2 | 13.7 | 0.7689 |
| `B4-Comm-Aware` | 0.817 | 0.817 | 7,310 | $0.03179 | 9.8 | 1.7 | 25.7 | 0.8439 |
| `B5-Resource-Aware` | 0.700 | 0.739 | 6,154 | $0.02890 | 7.9 | 1.7 | 24.2 | 0.7680 |
| `B6-Verification-Aware` | 0.817 | 0.817 | 7,310 | $0.03179 | 9.8 | 1.7 | 25.7 | 0.8439 |
| **`B7-Experience-Aware`** | 0.917 | 0.864 | 7,310 | $0.03179 | 9.8 | 1.7 | **28.8** | **0.8719** |
| **`B8-Full-IRIS`** | **0.978** | **0.973** | 11,732 | $0.06349 | 12.9 | 3.7 | 15.4 | 0.8488 |
| `B9-LangGraph` *(ext.)* | 0.800 | 0.796 | 15,042 | $0.06690 | 14.4 | 7.2 | 12.0 | 0.7510 |
| `B10-AutoGen` *(ext.)* | 0.778 | 0.786 | 17,519 | $0.07728 | 14.9 | 9.5 | 10.1 | 0.7242 |
| `B11-CrewAI` *(ext.)* | 0.778 | 0.781 | 16,527 | $0.07323 | 14.7 | 8.2 | 10.6 | 0.7341 |

Paired statistical significance (**Holm-Bonferroni corrected Wilcoxon signed-rank**, `α = 0.05`): `B8-Full-IRIS` significantly outperforms `B0` (*d* = +1.506), `B1` (*d* = +1.043), `B9-LangGraph` (*d* = +1.122), `B10-AutoGen` (*d* = +1.400), and `B11-CrewAI` (*d* = +1.294). See [`RESULT/data/e1_statistical_tests.csv`](RESULT/data/e1_statistical_tests.csv).

### E3: Experience Memory Ablation (Config A vs B vs C)

| Configuration | Mode | Success | Quality | Precision@5 | Recall@5 | Repeated Failures | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.889 | 0.919 | 0.000 | 0.000 | 0.056 | 0.8228 |
| Config-B-Semantic-Only | `semantic` | 0.917 | 0.957 | 0.739 | 0.359 | 0.028 | 0.8275 |
| **Config-C-Outcome-Aware** | `outcome_aware` | **0.944** | **0.973** | **0.750** | **0.361** | **0.000** | **0.8421** |

### E4: Multi-Objective Optimization & E8: Seen vs Unseen Generalization

| Optimizer Method | Hypervolume (↑) | IGD (↓) | Front Size |
| :--- | ---: | ---: | ---: |
| **NSGA-II (IRIS)** | **0.9362** | **0.0000** | 101 |
| Random Subset | 0.8989 | 0.0348 | 12 |
| Weighted Scalarization | 0.8019 | 0.0847 | 9 |

| Split | Cold Start Success | Experience-Guided Success | Composite Gain |
| :--- | ---: | ---: | ---: |
| Seen-ID (`test`) | 0.889 | **0.944** | +0.0195 |
| Unseen-OOD (`hard`) | 0.875 | **0.938** | +0.0205 |

Full results for **E5 (Scalability)**, **E6 (Failure Injection)**, and **E7 (Adversarial Robustness)** are documented in [`RESULT/REPORT.md`](RESULT/REPORT.md).

---

## Figures & Visualizations

All 12 publication-ready 300-DPI figures are stored in [`RESULT/figures/`](RESULT/figures/):

| Baseline Success Rate (E1) | Cost & Latency (E1) |
| :---: | :---: |
| ![E1 Baseline Success Rate](RESULT/figures/fig01_baseline_success_rate.png) | ![E1 Cost and Latency](RESULT/figures/fig02_cost_and_latency_comparison.png) |

| Progressive Ablation (E2) | Experience Memory (E3) |
| :---: | :---: |
| ![E2 Progressive Ablation](RESULT/figures/fig04_progressive_ablation.png) | ![E3 Experience Memory](RESULT/figures/fig05_experience_memory_comparison.png) |

| Pareto Front & Convergence (E4) | Failure Recovery (E6) |
| :---: | :---: |
| ![E4 Pareto Front](RESULT/figures/fig06_pareto_front_and_convergence.png) | ![E6 Failure Recovery](RESULT/figures/fig09_failure_recovery_rate.png) |

Additional figures in [`RESULT/figures/`](RESULT/figures/):
- `fig03_qce_and_composite.png` — QCE & composite multi-objective comparison
- `fig07_scalability_latency_throughput.png` — Latency & throughput vs agent count (E5)
- `fig08_communication_overhead_topology.png` — Messages vs topology (E5)
- `fig10_adversarial_robustness.png` — Attack success & detection rates (E7)
- `fig11_generalization_seen_vs_unseen.png` — Seen-ID vs Unseen-OOD generalization (E8)
- `fig12_statistical_effect_sizes.png` — Paired Cohen's *d* effect sizes vs `B8-Full-IRIS`

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/prem970/IRIS-orchestrator-.git
cd IRIS-orchestrator-
pip install -e ".[dev]"
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env with your provider settings (never commit .env!)
```

### 3. Run a single task via CLI

```bash
python -m iris.cli run "Explain how transformer attention works" --type research
```

### 4. Start the FastAPI backend

```bash
python -m iris.cli serve --port 8000
```

---

## Running Experiments

### Full 8-Experiment Publication Suite (E1–E8 + Figures + LaTeX + Report)

```bash
python -u iris/experiments/run_publication_suite.py
```

Outputs all CSVs, `latex_tables.tex`, `REPORT.md`, and 12 figures to `RESULT/`.

### Live LLM Provider Ablations

```bash
python -m iris.experiments.ablation_progressive --benchmark custom --n-tasks 20 --results-path ./RESULT/live
python -m iris.experiments.ablation_experience  --benchmark custom --n-tasks 20 --results-path ./RESULT/live
python -m iris.experiments.ablation_communication
python -m iris.experiments.ablation_stopping
python -m iris.experiments.ablation_resources
```

---

## Running Tests

```bash
# Run publication-upgrade tests (optimizer, retrieval, leakage, stats, QCE, benchmark splits)
pytest tests/test_publication_upgrades.py -v

# Run core unit tests
pytest tests/test_iris.py -k "not ExperienceStore" -v

# Run complete test suite (includes ChromaDB / SentenceTransformers integration)
pytest tests/ -v
```

---

## Supported Benchmarks & LLM Providers

| Benchmark | Category | Source |
| :--- | :--- | :--- |
| **Extended (120 tasks)** | Math, code, research, tool-use, multi-hop (`train`/`val`/`test`/`ood_test`) | Built-in ([`iris/benchmarks/extended.py`](iris/benchmarks/extended.py)) |
| **Custom (20 tasks)** | Synthetic multi-hop | Built-in ([`iris/benchmarks/custom.py`](iris/benchmarks/custom.py)) |
| **GSM8K** | Mathematical reasoning | `openai/gsm8k` |
| **HumanEval** | Python code generation | `openai/openai_humaneval` |
| **GAIA** | General tool-using agents | `gaia-benchmark/GAIA` |

| Provider | Notes |
| :--- | :--- |
| **Ollama** | Local / self-hosted primary provider |
| **OpenAI** | Optional (`OPENAI_API_KEY`) |
| **Anthropic** | Optional (`ANTHROPIC_API_KEY`) |
| **Google Gemini** | Optional (`GOOGLE_API_KEY`) |
| **NVIDIA NIM** | Optional (`NVIDIA_API_KEY`) |

---

## Project Structure

```text
IRIS/
├── iris/
│   ├── core/            # OrchestrationAction, TaskEncoder, MultiObjectiveScorer, NSGA-II Optimizer, IRISPolicy
│   ├── agents/          # BaseAgent, registry, selector, 6 role agents (planner/researcher/coder/verifier/summarizer/critic)
│   ├── topology/        # AgentGraph templates (chain, star, hierarchical, mesh)
│   ├── communication/   # Message model and topology-gated CommunicationController
│   ├── models/          # Ollama, OpenAI, Anthropic, Google, NVIDIA providers + ModelRouter
│   ├── memory/          # ExperienceStore, Outcome-Aware ExperienceRetriever, ReflectionEngine, OrchestrationTrace
│   ├── verification/    # VerificationEngine (3 strategies) + RecoveryOrchestrator
│   ├── stopping/        # Adaptive gain/cost StoppingController
│   ├── benchmarks/      # Extended 120-task simulator + GSM8K, HumanEval, GAIA, Custom
│   ├── evaluation/      # AggregateMetrics (QCE, Cost/Success) + statistical tests (Wilcoxon, t-test, Cohen's d, Holm)
│   ├── experiments/     # Progressive/component/memory/comm/stopping/resource ablations + E1-E8 publication suite
│   ├── api/             # FastAPI REST + WebSocket backend
│   ├── config/          # YAML defaults
│   ├── cli.py           # Typer CLI
│   └── orchestrator.py  # Main IRIS runtime with recovery loop and cost tracking
├── tests/               # Core and publication-upgrade pytest suites
├── RESULT/
│   ├── data/            # Raw CSVs for E1-E8 and statistical significance tables
│   ├── figures/         # 12 publication-ready 300-DPI PNG figures
│   ├── latex_tables.tex # LaTeX table ready for manuscript inclusion
│   └── REPORT.md        # Complete experimental results summary
├── .env.example         # Environment variable template (never commit .env)
├── pyproject.toml       # Package specification
└── README.md
```

---

## Reproducibility & Evaluation Protocol

- Fixed random seeds across benchmark generation (`seed=42`), memory seeding (`seed=100`), and multi-seed evaluation (`[11, 22, 33, 44, 55]`).
- Strict split separation (`train`, `val`, `test`, `ood_test`) prevents experience retrieval leakage.
- Every stored trace records `task_features_vector`, `split`, `retrieved_trace_ids`, `verification_passed`, `recovery_attempts`, `cost_usd`, and `decision_changed_by_memory` for full auditability.
- Exported LaTeX table: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex).

---

## Citation

```bibtex
@misc{iris2026,
  title  = {IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and
            Resource-Efficient Multi-Agent AI Systems},
  author = {IRIS Research Team},
  year   = {2026},
  url    = {https://github.com/prem970/IRIS-orchestrator-},
  note   = {Research Framework and Reproducible Evaluation Suite}
}
```
