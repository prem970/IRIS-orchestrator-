# IRIS — Simulator Experiment Report

**E1–E8 and E12 below come from a hand-written simulator, not from a language model.** Live model results are in `LIVE_RESULTS.md`.

- **Git Commit:** `4a6cdc4` | **Suite:** `v3_no_artificial_bonus`
- **Artificial Memory Bonus:** **`0.0`** (completely removed from E1, E2a, E2b, E3, E6, E8, E10A, E12)
- **Benchmark:** `iris_synthetic_v2` (`train=56, val=24, test=48, ood_test=32`, cross-split near-dups: `0`)

## E1 & E2a: Baselines (`N = 48` Independent Tasks, 5 Seeds, Zero Bonus)

| Variant | Type | Correctness | Quality | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0-Single-LLM** | `iris_sim` | 0.233 | 0.561 | $0.00287 | 3.5 | 81.4 | 0.7096 |
| **B1-Fixed-MAS** | `iris_sim` | 0.808 | 0.811 | $0.05241 | 13.9 | 15.4 | 0.7394 |
| **B2-Dynamic-Team** | `iris_sim` | 0.808 | 0.811 | $0.05241 | 13.9 | 15.4 | 0.7394 |
| **B3-Dynamic-Topology** | `iris_sim` | 0.808 | 0.811 | $0.05241 | 13.9 | 15.4 | 0.7449 |
| **B4-Comm-Aware** | `iris_sim` | 0.808 | 0.811 | $0.02933 | 9.7 | 27.6 | 0.8146 |
| **B5-Resource-Aware** | `iris_sim` | 0.692 | 0.742 | $0.02652 | 7.8 | 26.1 | 0.7681 |
| **B6-Verification-Aware** | `iris_sim` | 0.808 | 0.811 | $0.02933 | 9.7 | 27.6 | 0.8146 |
| **B7-Experience-Aware** | `iris_sim` | 0.808 | 0.811 | $0.02933 | 9.7 | 27.6 | 0.8146 |
| **B8-Full-IRIS** | `iris_sim` | 0.933 | 0.936 | $0.08473 | 13.5 | 11.0 | 0.7971 |

## E2b: Multi-Seed LOO Ablation (`Full IRIS − LOO`, 5 Seeds, `N = 48` Tasks)

| Variant | Correctness | Composite | Δ Comp (Full−LOO) | 95% Boot CI | Holm p | Cohen's d | Sig |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| Full-IRIS (ref) | 0.933 | 0.7971 | +0.0000 | [+0.000, +0.000] | 1.00e+00 | +0.000 | No |
| LOO: -Dynamic-Team | 0.975 | 0.8175 | -0.0203 | [-0.034, -0.007] | 1.81e-02 | -0.419 | Yes |
| LOO: -Dynamic-Topology | 0.938 | 0.8098 | -0.0127 | [-0.025, -0.002] | 4.14e-02 | -0.303 | Yes |
| LOO: -Comm-Control | 0.912 | 0.8002 | -0.0031 | [-0.014, +0.008] | 5.53e-01 | -0.079 | No |
| LOO: -Resource-Opt | 0.900 | 0.8252 | -0.0281 | [-0.039, -0.018] | 4.33e-05 | -0.758 | Yes |
| LOO: -Verification | 0.879 | 0.7395 | +0.0577 | [+0.046, +0.070] | 7.17e-11 | +1.292 | Yes |
| LOO: -Experience | 0.946 | 0.8225 | -0.0254 | [-0.035, -0.016] | 4.94e-05 | -0.766 | Yes |
| LOO: -Adaptive-Stop | 0.925 | 0.7322 | +0.0650 | [+0.050, +0.080] | 1.82e-07 | +1.263 | Yes |
| LOO: -MO-Optimizer | 0.808 | 0.8146 | -0.0175 | [-0.034, -0.001] | 4.14e-02 | -0.306 | Yes |

## E3: Experience Memory Study (Zero Artificial Bonus, 5 Seeds)

| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.946 | 0.926 | N/A | N/A | 0.046 | 0.000 | 0.8225 |
| Config-B-Semantic-Only | `semantic` | 0.892 | 0.905 | 0.3458 | 0.3839 | 0.087 | 0.875 | 0.7931 |
| Config-C-Outcome-Aware | `outcome_aware` | 0.933 | 0.936 | 0.5208 | 0.3482 | 0.046 | 0.729 | 0.7971 |

## E4: Distinct Equal-Budget Optimizers (8 Seeds, Independent Reference Front)

| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D | Front | Time (s) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| Discrete NSGA-II (IRIS) | 0.7470 ± 0.0450 | 0.6257 ± 0.0332 | 0.0518 | 40.8 | 0.111 |
| Multi-Weight Greedy Scalarization | 0.7158 ± 0.0440 | 0.6427 ± 0.0434 | 0.0441 | 36.9 | 0.248 |
| Independent Random Search | 0.7156 ± 0.0384 | 0.6159 ± 0.0338 | 0.0523 | 42.4 | 0.287 |

## E11: Verification Validity (Simulation vs Live Separated)

| Source | Variant / Model | Indep. Tasks | Execs | TP/FP/FN/TN | Precision | Recall | FAR | FRR | Agreement (95% CI) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `simulation` | B1-Fixed-MAS | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B2-Dynamic-Team | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B3-Dynamic-Topology | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B4-Comm-Aware | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B6-Verification-Aware | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B7-Experience-Aware | 48 | 240 | 164/7/30/39 | 0.959 | 0.845 | 0.1522 | 0.1546 | 0.846 [0.800, 0.887] |
| `simulation` | B8-Full-IRIS | 48 | 240 | 211/0/13/16 | 1.000 | 0.942 | 0.0 | 0.058 | 0.946 [0.921, 0.971] |
| `live_nvidia_oracle` | qwen/qwen4-35b-a3b | 10 | 10 | 10/0/0/0 | 1.000 | 1.000 | N/A | 0.0 | 1.000 [1.000, 1.000] |

## E12: Experience Transfer (Zero Artificial Bonus, Paired)

| Task Type | n | Improved | Unchanged | Negative Transfer | Mean Δ Quality | Mean Δ Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 19 | 2 | 15 | 2 | +0.0020 | +0.028737 |
| general | 10 | 5 | 2 | 3 | +0.0305 | +0.012174 |
| math | 22 | 7 | 6 | 9 | -0.0068 | +0.010408 |
| research | 14 | 5 | 9 | 0 | +0.0233 | -0.004979 |
| web | 15 | 6 | 4 | 5 | -0.0135 | -0.000900 |