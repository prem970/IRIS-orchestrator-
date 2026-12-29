# IRIS — Corrected Experimental Report (Suite v3: Zero Artificial Memory Bonuses)

- **Git Commit:** `12d6fc3` | **Suite:** `v3_no_artificial_bonus`
- **Artificial Memory Bonus:** **`0.0`** (completely removed from E1, E2a, E2b, E3, E6, E8, E10A, E12)
- **Benchmark:** `iris_synthetic_v2` (`train=56, val=24, test=48, ood_test=32`, cross-split near-dups: `0`)

## E1 & E2a: Baselines (`N = 48` Independent Tasks, 5 Seeds, Zero Bonus)

| Variant | Type | Correctness | Quality | Cost (Est. USD) | Latency (s) | QCE | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B0-Single-LLM** | `iris_sim` | 0.233 | 0.561 | $0.00287 | 3.5 | 81.4 | 0.7096 |
| **B1-Fixed-MAS** | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| **B2-Dynamic-Team** | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7150 |
| **B3-Dynamic-Topology** | `iris_sim` | 0.779 | 0.802 | $0.06426 | 15.4 | 12.1 | 0.7206 |
| **B4-Comm-Aware** | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| **B5-Resource-Aware** | `iris_sim` | 0.646 | 0.723 | $0.03179 | 8.6 | 20.3 | 0.7488 |
| **B6-Verification-Aware** | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| **B7-Experience-Aware** | `iris_sim` | 0.779 | 0.802 | $0.03504 | 10.8 | 22.2 | 0.7974 |
| **B8-Full-IRIS** | `iris_sim` | 0.921 | 0.912 | $0.08924 | 13.6 | 10.3 | 0.7849 |
| **B9-LangGraph-Sim** | `framework_inspired_sim` | 0.754 | 0.782 | $0.07228 | 15.6 | 10.4 | 0.6992 |
| **B10-AutoGen-Sim** | `framework_inspired_sim` | 0.733 | 0.772 | $0.08331 | 16.0 | 8.8 | 0.6715 |
| **B11-CrewAI-Sim** | `framework_inspired_sim` | 0.729 | 0.767 | $0.07907 | 15.8 | 9.2 | 0.6802 |

## E2b: Multi-Seed LOO Ablation (`Full IRIS − LOO`, 5 Seeds, `N = 48` Tasks)

| Variant | Correctness | Composite | Δ Comp (Full−LOO) | 95% Boot CI | Holm p | Cohen's d | Sig |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| Full-IRIS (ref) | 0.921 | 0.7849 | +0.0000 | [+0.000, +0.000] | 1.00e+00 | +0.000 | No |
| LOO: -Dynamic-Team | 0.946 | 0.8001 | -0.0152 | [-0.031, +0.001] | 2.44e-01 | -0.261 | No |
| LOO: -Dynamic-Topology | 0.900 | 0.7989 | -0.0140 | [-0.025, -0.003] | 2.31e-02 | -0.359 | Yes |
| LOO: -Comm-Control | 0.883 | 0.7904 | -0.0055 | [-0.017, +0.006] | 2.44e-01 | -0.137 | No |
| LOO: -Resource-Opt | 0.887 | 0.8079 | -0.0230 | [-0.034, -0.012] | 5.75e-04 | -0.600 | Yes |
| LOO: -Verification | 0.863 | 0.7325 | +0.0524 | [+0.040, +0.065] | 5.66e-10 | +1.182 | Yes |
| LOO: -Experience | 0.912 | 0.8093 | -0.0244 | [-0.033, -0.016] | 4.30e-05 | -0.817 | Yes |
| LOO: -Adaptive-Stop | 0.887 | 0.7239 | +0.0610 | [+0.045, +0.077] | 8.51e-07 | +1.103 | Yes |
| LOO: -MO-Optimizer | 0.779 | 0.7974 | -0.0125 | [-0.029, +0.005] | 2.44e-01 | -0.208 | No |

## E3: Experience Memory Study (Zero Artificial Bonus, 5 Seeds)

| Config | Mode | Correctness | Quality | P@5 | R@5 | Repeat Fail | Decisions Changed | Composite |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Config-A-No-Memory | `none` | 0.912 | 0.901 | N/A | N/A | 0.050 | 0.000 | 0.8093 |
| Config-B-Semantic-Only | `semantic` | 0.892 | 0.886 | 0.3208 | 0.2565 | 0.050 | 0.938 | 0.7894 |
| Config-C-Outcome-Aware | `outcome_aware` | 0.921 | 0.912 | 0.5208 | 0.4203 | 0.050 | 0.854 | 0.7849 |

## E4: Distinct Equal-Budget Optimizers (8 Seeds, Independent Reference Front)

| Method | HV-3D (mean ± std) | HV-6D (mean ± std) | IGD-3D | Front | Time (s) |
| :--- | :---: | :---: | ---: | ---: | ---: |
| Discrete NSGA-II (IRIS) | 0.7470 ± 0.0450 | 0.6257 ± 0.0332 | 0.0518 | 40.8 | 0.102 |
| Multi-Weight Greedy Scalarization | 0.7158 ± 0.0440 | 0.6427 ± 0.0434 | 0.0441 | 36.9 | 0.211 |
| Independent Random Search | 0.7156 ± 0.0384 | 0.6159 ± 0.0338 | 0.0523 | 42.4 | 0.253 |

## E11: Verification Validity (Simulation vs Live Separated)

| Source | Variant / Model | Indep. Tasks | Execs | TP/FP/FN/TN | Precision | Recall | FAR | FRR | Agreement (95% CI) |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `simulation` | B1-Fixed-MAS | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B2-Dynamic-Team | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B3-Dynamic-Topology | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B4-Comm-Aware | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B6-Verification-Aware | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B7-Experience-Aware | 48 | 240 | 161/7/26/46 | 0.958 | 0.861 | 0.1321 | 0.139 | 0.863 [0.825, 0.900] |
| `simulation` | B8-Full-IRIS | 48 | 240 | 208/0/13/19 | 1.000 | 0.941 | 0.0 | 0.0588 | 0.946 [0.921, 0.971] |
| `simulation` | B9-LangGraph-Sim | 48 | 240 | 157/9/24/50 | 0.946 | 0.867 | 0.1525 | 0.1326 | 0.863 [0.825, 0.900] |
| `simulation` | B10-AutoGen-Sim | 48 | 240 | 154/11/22/53 | 0.933 | 0.875 | 0.1719 | 0.125 | 0.863 [0.825, 0.900] |
| `simulation` | B11-CrewAI-Sim | 48 | 240 | 153/11/22/54 | 0.933 | 0.874 | 0.1692 | 0.1257 | 0.863 [0.825, 0.900] |
| `live_gemini_oracle` | gemini-3.5-flash-lite | 10 | 10 | 7/3/0/0 | 0.700 | 1.000 | 1.0 | 0.0 | 0.700 [0.400, 1.000] |
| `live_nvidia_oracle_v1` | nvidia/nemotron-3.5-super-vl-120b-a12b | 10 | 10 | 2/7/0/1 | 0.222 | 1.000 | 0.875 | 0.0 | 0.300 [0.000, 0.600] |
| `live_nvidia_oracle_v2` | nvidia/nemotron-3.5-super-vl-120b-a12b | 10 | 10 | 2/0/4/4 | 1.000 | 0.333 | 0.0 | 0.6667 | 0.600 [0.300, 0.900] |

## E12: Experience Transfer (Zero Artificial Bonus, Paired)

| Task Type | n | Improved | Unchanged | Negative Transfer | Mean Δ Quality | Mean Δ Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 19 | 2 | 15 | 2 | +0.0020 | +0.028737 |
| general | 10 | 5 | 2 | 3 | +0.0305 | +0.012174 |
| math | 22 | 7 | 6 | 9 | -0.0068 | +0.010408 |
| research | 14 | 4 | 10 | 0 | +0.0175 | -0.000871 |
| web | 15 | 6 | 4 | 5 | -0.0036 | +0.012080 |