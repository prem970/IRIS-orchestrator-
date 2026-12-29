# IRIS: Learning to Orchestrate Adaptive Multi-Agent Systems through Experience-Guided Multi-Objective Control

> **Research Framework** — Experience-Guided Multi-Objective Orchestration for Adaptive Multi-Agent Systems

IRIS investigates a unified closed-loop orchestration policy that jointly adapts **agent composition, coordination topology, communication, model/tool allocation, resource usage, verification, and stopping decisions** using task state and accumulated orchestration experience.

---

## Architecture

```
USER TASK
    │
    ▼
TASK STATE ENCODER          ← fast heuristic featurization
    │
    ▼
EXPERIENCE RETRIEVER        ← semantic similarity search (ChromaDB)
    │
    ▼
IRIS POLICY                 ← joint multi-objective orchestration decision
│   ├── Agent Composition (A)
│   ├── Topology (T)
│   ├── Model Allocation (M)
│   ├── Communication Policy (C)
│   ├── Tool Allocation (U)
│   ├── Resource Allocation (R)
│   ├── Verification Policy (V)
│   └── Stopping Policy (Z)
    │
    ▼
DYNAMIC AGENT TEAM          ← Planner, Researcher, Coder, Verifier, Summarizer, Critic
    │
    ▼
COMMUNICATION CONTROLLER    ← topology-gated, relevance-filtered messaging
    │
    ▼
TOOLS / MODELS / APIs       ← Ollama (local) + OpenAI / Anthropic / Google (cloud)
    │
    ▼
VERIFICATION ENGINE         ← self-consistency, cross-agent, LLM-judge
    │
    ▼
ORCHESTRATION REFLECTION    ← lesson extraction
    │
    ▼
EXPERIENCE MEMORY           ← stored for next task
```

---

## Quick Start

### 1. Install Python dependencies

```bash
pip install -e ".[dev]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — at minimum set OLLAMA_BASE_URL
```

### 3. Start Ollama (Local or Cloud)

#### Option A: Local Ollama
```bash
ollama serve
ollama pull llama3.1:8b       # default model
ollama pull llama3.2:3b       # fast model
ollama pull llama3.1:70b      # strong model (optional)
```

#### Option B: Ollama Cloud / Remote Host
Set your cloud URL and API key in `.env`:
```env
OLLAMA_BASE_URL=https://your-ollama-cloud-endpoint.com
OLLAMA_API_KEY=your_api_key_here
OLLAMA_DEFAULT_MODEL=llama3.1:8b
OLLAMA_FAST_MODEL=llama3.2:3b
OLLAMA_STRONG_MODEL=llama3.1:70b
```

### 4. Run a task via CLI

```bash
python -m iris.cli run "Explain how transformer attention works" --type research
```

### 5. Start the API server

```bash
python -m iris.cli serve
# OR
python -m iris.api.main
```

### 6. Start the dashboard

```bash
cd dashboard
npm install
npm run dev
# Open http://localhost:3000
```

---

## CLI Commands

```bash
# Run a single task
iris run "Write a Python quicksort" --type code --provider ollama

# Start API server
iris serve --port 8000

# Run ablation experiments
iris experiment progressive --benchmark custom --n-tasks 10
iris experiment component   --benchmark gsm8k  --n-tasks 20
iris experiment experience  --benchmark custom  --n-tasks 20
iris experiment communication
iris experiment stopping
iris experiment resources

# Inspect experience memory
iris memory stats
iris memory list
iris memory search --query "python code task"
```

---

## Ablation Study Design

### Progressive Ablation (B0 → B8)

| Variant | Dynamic Agents | Topology | Communication | Resource | Verification | Experience | Joint Policy |
|---------|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| B0 — Single LLM | — | — | — | — | — | — | — |
| B1 — Fixed MAS | ✓ | — | — | — | ✓ | — | — |
| B2 — Dynamic Team | ✓ | — | — | — | ✓ | — | — |
| B3 — Dynamic Topology | ✓ | ✓ | — | — | ✓ | — | — |
| B4 — Communication-Aware | ✓ | ✓ | ✓ | — | ✓ | — | — |
| B5 — Resource-Aware | ✓ | ✓ | ✓ | ✓ | ✓ | — | — |
| B6 — Verification-Aware | ✓ | ✓ | ✓ | ✓ | ✓ | — | ✓ |
| B7 — Experience-Aware | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| **B8 — Full IRIS** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** |

### Evaluation Metrics

| Metric | Symbol | Direction |
|--------|--------|-----------|
| Task Success | — | ↑ |
| Quality Score | — | ↑ |
| Total Tokens | — | ↓ |
| Cost (USD) | — | ↓ |
| Latency | — | ↓ |
| Messages | — | ↓ |
| Agents/Task | — | ↓ |
| Recovery Rate | — | ↑ |
| Composite Score | — | ↑ |

---

## Supported Benchmarks

| Benchmark | Type | Dataset |
|-----------|------|---------|
| GSM8K | Mathematical Reasoning | openai/gsm8k |
| HumanEval | Code Generation | openai/openai_humaneval |
| GAIA | General Agent Tasks | gaia-benchmark/GAIA |
| Custom | Synthetic Multi-hop | Built-in (20 tasks) |

---

## Supported LLM Providers

| Provider | Status | Notes |
|----------|--------|-------|
| **Ollama** | ✅ Primary | Local, no cost |
| OpenAI | ✅ Optional | Set `OPENAI_API_KEY` |
| Anthropic | ✅ Optional | Set `ANTHROPIC_API_KEY` |
| Google | ✅ Optional | Set `GOOGLE_API_KEY` |

---

## Project Structure

```
iris/
├── core/           # Policy, task encoder, objectives, orchestration types
├── agents/         # Agent registry, selector, 6 role agents
├── topology/       # Graph, topology templates and selector
├── communication/  # Message bus, communication controller
├── models/         # LLM providers (Ollama, OpenAI, Anthropic, Google) + router
├── memory/         # Experience store (ChromaDB), retriever, reflection engine
├── verification/   # Verification engine (3 strategies) + recovery
├── stopping/       # Adaptive stopping controller
├── benchmarks/     # GSM8K, HumanEval, GAIA, custom benchmarks
├── evaluation/     # Metrics aggregation + CSV/JSON reporting
├── experiments/    # 6 ablation experiment scripts
├── api/            # FastAPI REST + WebSocket backend
├── cli.py          # Typer CLI
└── orchestrator.py # Main IRIS runtime

dashboard/          # Next.js real-time visualization dashboard
├── src/app/        # 5 pages: live, task-runner, experiments, memory, results
├── src/components/ # Sidebar, TopologyGraph, MetricsPanel, EventLog
└── src/lib/        # API client, WebSocket hook

tests/              # pytest test suite
```

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --cov=iris --cov-report=html
```

---

## Research Citation

```bibtex
@misc{iris2026,
  title  = {IRIS: Learning to Orchestrate Adaptive Multi-Agent Systems
             through Experience-Guided Multi-Objective Control},
  year   = {2026},
  note   = {Research Framework}
}
```
