# IRIS: Experience-Guided Multi-Objective Orchestration for Adaptive and Resource-Efficient Multi-Agent AI Systems

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-41%20passed-2EA44F)](#quick-start--reproduction)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Optimizer](https://img.shields.io/badge/Optimizer-Discrete%20NSGA--II-0B5FA5)](#mathematical-formulation)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#reproducibility--limitations)

**IRIS** is a research framework for **experience-guided, joint multi-objective orchestration** of adaptive multi-agent LLM systems. It optimizes agent composition, coordination topology, model allocation, communication control, tool access, resource budgeting, verification, and stopping as a unified discrete multi-objective problem calibrated by leakage-safe, outcome-aware experience memory.

> **What is simulated and what is real:** experiments **E1–E8, E10A, E11 (simulation rows) and E12** run on a hand-written deterministic simulator, not a language model. Only **E9** and **E15** use a real model.

## How a task runs now

1. One agent solves the task.
2. The answer is checked **without ground truth**: code against the examples in the task's docstring, math by a second independent attempt, other tasks by an LLM judge.
3. Only if the check fails does the team chosen by the optimizer run, in order (planner → solver → reviewers), each reading what the topology and communication policy allow.

Set `PolicyConfig(execution_mode="team")` to always run the full team. Code that a model writes is executed on your machine to test it; API keys are removed from that process, but it is not a sandbox.

```bash
# Matched live comparison: single agent, IRIS cascade, IRIS team, LangGraph
python -m iris.experiments.e15_live_comparison --n-gsm8k 100 --n-humaneval 164
```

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

All empirical cost, latency, and message observations are normalized using [`ObjectiveNormalizer`](iris/core/optimizer.py) **fitted strictly on `train` traces only**. Both **6D full-space HV** and **3D projected `[1-Q, C, L]` HV** are reported separately alongside **IGD against an independent union reference front**.

---

## Results

### Live model (E15): 100 GSM8K + 164 HumanEval, `qwen/qwen4-35b-a3b`

250 tasks completed by all six systems:

| System | Accuracy | Mean tokens per task |
| :--- | ---: | ---: |
| Single agent | 97.2% | 443 |
| **IRIS cascade** | 98.8% | 852 |
| IRIS team | 98.4% | 1,764 |
| LangGraph | 98.8% | 2,268 |
| AutoGen | 98.4% | 2,455 |
| CrewAI | 96.0% | 2,742 |

IRIS cascade used 62–69% fewer tokens than the three framework pipelines at similar accuracy. It did **not** significantly beat a single agent (p = 0.22) and used about 1.9 times its tokens. Full statistics and limits: [`RESULT/LIVE_RESULTS.md`](RESULT/LIVE_RESULTS.md).

### Simulator experiments (E1–E8, E11, E12)

These test the orchestration logic under assumed agent behaviour. They are not evidence of real model performance. Tables: [`RESULT/REPORT.md`](RESULT/REPORT.md), LaTeX: [`RESULT/latex_tables.tex`](RESULT/latex_tables.tex), figures: [`RESULT/figures/`](RESULT/figures/), raw data: [`RESULT/data/`](RESULT/data/).

---

## Quick Start & Reproduction

```bash
git clone https://github.com/prem970/IRIS-orchestrator-.git
cd IRIS-orchestrator-
pip install -e ".[dev]"
cp .env.example .env   # Fill in local keys; NEVER commit .env

# Run unit tests (log of the last run: RESULT/data/pytest_run_log.txt)
pytest tests

# Simulator experiments E1-E8, E11, E12 (regenerates RESULT/)
python -u iris/experiments/run_publication_suite.py

# Live 10-task check with known answers
python -u -m iris.experiments.e9_ground_truth_live --provider nvidia --out-dir ./RESULT/live_nvidia --n-tasks 10

# Live comparison (resumes from the saved rows)
python -u -m iris.experiments.e15_live_comparison --n-gsm8k 100 --n-humaneval 164
```

---

## Reproducibility & Limitations

- Experiment manifest: [`RESULT/data/experiment_manifest.json`](RESULT/data/experiment_manifest.json)
- Live results and their limits: [`RESULT/LIVE_RESULTS.md`](RESULT/LIVE_RESULTS.md)
- Before submission: use tasks hard enough that a single agent fails often, show that verification catches wrong answers, and repeat with more than one model and seed.
