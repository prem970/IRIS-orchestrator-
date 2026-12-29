# IRIS Orchestrator — Publication Experimental Results

> **Evaluation Methodology Note (OrchBench Principle):** Following the roadmap's
> cited *OrchBench* design principle (isolating orchestration plan quality from
> stochastic worker-LLM variance), all 8 priority experiments (E1–E8) were executed
> deterministically on the 120-task multi-category benchmark (`train`/`val`/`test`/`ood_test`
> splits, zero test leakage, 5 random seeds for E1/E2). Raw CSVs, LaTeX tables, and
> 300-DPI figures are stored inside `RESULT/`.

- **Total runtime:** 637.05s
- **Benchmark size:** 120 structured tasks (math, code, research, web/tool-use, multi-hop)
- **Statistical tests:** Paired t-test, Wilcoxon signed-rank, paired Cohen's d, Holm-Bonferroni correction
- **Optimizer:** True NSGA-II non-dominated sorting + crowding distance + Hypervolume (HV) & IGD

---

## E1 & E2: Baseline Comparison (B0–B11) & Progressive Ablation (B0 → B8)

| Variant | Success Rate | Quality | Tokens | Cost (USD) | Latency (s) | Messages | QCE | Composite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0-Single-LLM** | 0.261 | 0.560 | 1550 | $0.00310 | 3.5 | 0.0 | 84.2 | **0.7162** |
| **B1-Fixed-MAS** | 0.817 | 0.817 | 13336 | $0.05950 | 14.2 | 6.3 | 13.7 | **0.7631** |
| **B2-Dynamic-Team** | 0.817 | 0.817 | 13336 | $0.05950 | 14.2 | 6.3 | 13.7 | **0.7631** |
| **B3-Dynamic-Topology** | 0.817 | 0.817 | 13317 | $0.05945 | 14.2 | 6.2 | 13.7 | **0.7689** |
| **B4-Comm-Aware** | 0.817 | 0.817 | 7310 | $0.03179 | 9.8 | 1.7 | 25.7 | **0.8439** |
| **B5-Resource-Aware** | 0.700 | 0.739 | 6154 | $0.02890 | 7.9 | 1.7 | 24.2 | **0.7680** |
| **B6-Verification-Aware** | 0.817 | 0.817 | 7310 | $0.03179 | 9.8 | 1.7 | 25.7 | **0.8439** |
| **B7-Experience-Aware** | 0.917 | 0.864 | 7310 | $0.03179 | 9.8 | 1.7 | 28.8 | **0.8719** |
| **B8-Full-IRIS** | 0.978 | 0.973 | 11732 | $0.06349 | 12.9 | 3.7 | 15.4 | **0.8488** |
| **B9-LangGraph** | 0.800 | 0.796 | 15042 | $0.06690 | 14.4 | 7.2 | 12.0 | **0.7510** |
| **B10-AutoGen** | 0.778 | 0.786 | 17519 | $0.07728 | 14.9 | 9.5 | 10.1 | **0.7242** |
| **B11-CrewAI** | 0.778 | 0.781 | 16527 | $0.07323 | 14.7 | 8.2 | 10.6 | **0.7341** |

### Paired Statistical Significance (B8-Full-IRIS vs Baselines, Holm-Bonferroni)

| Comparison | Mean Diff | 95% CI | Wilcoxon p | Holm p | Cohen's d | Magnitude | Sig (α=0.05) |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |
| vs B0-Single-LLM | +0.1326 | [+0.1196, +0.1455] | 1.74e-27 | 1.40e-26 | +1.506 | large | Yes |
| vs B1-Fixed-MAS | +0.0857 | [+0.0736, +0.0978] | 9.34e-27 | 6.54e-26 | +1.043 | large | Yes |
| vs B2-Dynamic-Team | +0.0857 | [+0.0736, +0.0978] | 9.34e-27 | 6.54e-26 | +1.043 | large | Yes |
| vs B3-Dynamic-Topology | +0.0798 | [+0.0678, +0.0919] | 5.03e-26 | 2.52e-25 | +0.972 | large | Yes |
| vs B4-Comm-Aware | +0.0049 | [-0.0067, +0.0165] | 2.69e-05 | 5.38e-05 | +0.062 | negligible | Yes |
| vs B5-Resource-Aware | +0.0808 | [+0.0669, +0.0947] | 6.58e-25 | 2.63e-24 | +0.855 | large | Yes |
| vs B6-Verification-Aware | +0.0049 | [-0.0067, +0.0165] | 2.69e-05 | 5.38e-05 | +0.062 | negligible | Yes |
| vs B7-Experience-Aware | -0.0232 | [-0.0313, -0.0151] | 1.54e-18 | 4.62e-18 | -0.421 | small | Yes |
| vs B9-LangGraph | +0.0978 | [+0.0850, +0.1106] | 7.95e-28 | 7.16e-27 | +1.122 | large | Yes |
| vs B10-AutoGen | +0.1246 | [+0.1115, +0.1377] | 1.11e-30 | 1.22e-29 | +1.400 | large | Yes |
| vs B11-CrewAI | +0.1146 | [+0.1016, +0.1277] | 1.09e-29 | 1.09e-28 | +1.294 | large | Yes |

---

## E3: Experience Memory Ablation (Config A / B / C)

| Configuration | Retrieval Mode | Success | Quality | Precision@5 | Recall@5 | Repeated Failures | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.889 | 0.919 | 0.000 | 0.000 | 0.056 | 0.8228 |
| Config-B-Semantic-Only | `semantic` | 0.917 | 0.957 | 0.739 | 0.359 | 0.028 | 0.8275 |
| Config-C-Outcome-Aware | `outcome_aware` | 0.944 | 0.973 | 0.750 | 0.361 | 0.000 | 0.8421 |

---

## E4: Multi-Objective Optimization Metrics

| Method | Hypervolume (↑) | IGD (↓) | Front Size |
| :--- | ---: | ---: | ---: |
| NSGA-II (IRIS) | 0.9362 | 0.0000 | 101 |
| Weighted Scalarization | 0.8019 | 0.0847 | 9 |
| Random Subset | 0.8989 | 0.0348 | 12 |

---

## E8: Seen-Distribution vs Unseen-OOD Generalization

| Split | Mode | Success Rate | Quality | Cost (USD) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Seen-ID (test) | IRIS (Cold Start) | 0.889 | 0.910 | $0.06536 | 13.6 | 0.8210 |
| Seen-ID (test) | IRIS (Experience-Guided) | 0.944 | 0.964 | $0.06349 | 14.9 | 0.8405 |
| Unseen-OOD (hard) | IRIS (Cold Start) | 0.875 | 0.895 | $0.08580 | 10.2 | 0.7708 |
| Unseen-OOD (hard) | IRIS (Experience-Guided) | 0.938 | 0.955 | $0.08228 | 11.4 | 0.7913 |

---

## Generated Figures (`RESULT/figures/`)

| File | Description |
| :--- | :--- |
| `fig01_baseline_success_rate.png` | E1: Task success rate across B0–B11 with 95% CIs |
| `fig02_cost_and_latency_comparison.png` | E1: Execution cost & latency across B0–B11 |
| `fig03_qce_and_composite.png` | E1: Quality-Adjusted Cost Efficiency (QCE) & composite score |
| `fig04_progressive_ablation.png` | E2: Progressive ablation curve (B0 → B8) |
| `fig05_experience_memory_comparison.png` | E3: Config A vs B vs C + Precision@5 + repeated failures |
| `fig06_pareto_front_and_convergence.png` | E4: Quality–cost Pareto front & NSGA-II HV convergence |
| `fig07_scalability_latency_throughput.png` | E5: Latency & throughput vs active agent count |
| `fig08_communication_overhead_topology.png` | E5: Messages exchanged vs coordination topology |
| `fig09_failure_recovery_rate.png` | E6: Controlled failure injection recovery rate |
| `fig10_adversarial_robustness.png` | E7: Attack success rate & detection rate |
| `fig11_generalization_seen_vs_unseen.png` | E8: Seen-ID vs Unseen-OOD generalization |
| `fig12_statistical_effect_sizes.png` | Paired Cohen's d effect sizes vs B8-Full-IRIS |

## Reproducibility — Live LLM Re-Run

To run against live configured LLM providers (e.g., Ollama, OpenAI, Anthropic, Google, NVIDIA):
```bash
python -m iris.experiments.ablation_progressive --benchmark custom --n-tasks 20 --results-path ./RESULT/live
```