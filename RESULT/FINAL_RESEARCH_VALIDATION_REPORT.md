# IRIS — Final Research Validation Report (Suite v3)

**Branch:** `fix/final-research-validation`  
**Base Commit:** `12d6fc33744587898b4503a0c452800b695a3e93`  
**Archives Preserved:** `RESULT/archive_v1/` (pre-audit) and `RESULT/archive_v2/` (pre-bonus-removal)  
**Test Execution:** `pytest tests/test_publication_upgrades.py tests/test_iris.py -k "not ExperienceStore" -v` → **`23 passed, 2 deselected in 5.14s`**  
**Suite Execution:** `python -u iris/experiments/run_publication_suite.py` → **Exit code `0` in `276.3s`**

---

## 1. Critical Issues Identified & Fixed in This Final Phase

| # | Issue | File(s) | Root Cause | Correction Implemented |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Artificial memory quality bonuses** | `iris/experiments/run_publication_suite.py` | Manual `memory_bonus` (`0.030`–`0.068`) injected into `OrchestrationSimulator.execute()` whenever traces were retrieved | **Removed completely (`0.0` everywhere)** across E1, E2a, E2b, E3, E6, E8, E10A, E12. Memory now acts solely via optimizer configuration selection. |
| 2 | **Single-seed E2b LOO ablation** | `iris/experiments/run_publication_suite.py` | E2b ran 1 simulator seed without paired CIs or p-values | Upgraded to **5 seeds × 48 independent tasks**, `Full IRIS − LOO`, cluster bootstrap 95% CIs, Wilcoxon, Holm-Bonferroni, and Cohen's *d*. |
| 3 | **Identical E4 baselines (WS = RS)** | `iris/core/optimizer.py` | `weighted_scalarization` and `random_search` shared the identical `else:` sampling loop and RNG seed | Implemented distinct **multi-weight greedy coordinate scalarization** vs **independent uniform random search** (offset RNG stream). Verified by `test_e4_distinct_optimizer_strategies`. |
| 4 | **E10 simulator/live conflation** | `iris/experiments/run_publication_suite.py` | E10 mixed simulator calibration wording with live optimizer validation | Split cleanly into **E10A** (`e10a_simulator_calibration.csv`) and **E10B** (`e10b_live_optimizer_validation.csv` from real E9 Gemini runs). |
| 5 | **Missing unified E9 CSV & E11 separation** | `iris/experiments/run_publication_suite.py` | Live results lived in 3 separate folders; E11 lacked task-clustered CIs | Consolidated real live executions into `e9_live_task_results.csv` and separated E11 into `simulation`, `live_gemini_oracle`, `live_nvidia_oracle_v1`, and `live_nvidia_oracle_v2` with bootstrap 95% CIs. |
| 6 | **Live run failures & fail-open verifier** | `iris/verification/engine.py`, `iris/core/policy.py` *(merged prior in `fa8cb8b`)* | Runaway 12-round cap triggered `429`/DNS drops; verifier returned `passed=True` on exception | Fail-closed verification (`passed=False` on exception/empty) and bounded `max_rounds=2..3`. Cut live tokens ~13× and eliminated false acceptances (`FAR: 0.875 → 0.000`). |

---

## 2. Old (`v2`, With Bonus) vs. Final (`v3`, Zero Artificial Bonus) Comparison

| Experiment / Metric | v2 (Artificial Bonus) | **v3 (Zero Artificial Bonus)** | Explanation |
| :--- | ---: | ---: | :--- |
| `B8-Full-IRIS` correctness (E1) | `0.963` | **`0.921`** | Honest removal of `+0.068` bonus; still beats `B1` (`0.779`) & `B9–B11-Sim` (`0.729–0.754`) by `+14–19` pts |
| `B7-Experience-Aware` correctness (E1) | `0.854` | **`0.779`** | Matches `B6` — proves v2 boost on `B7` came from artificial bonus |
| `E3 Config-A` (No Memory) correctness | `0.917` | **`0.912`** | 5-seed average |
| `E3 Config-B` (Semantic Only) correctness | `0.938` | **`0.892`** | Semantic-only retrieval *hurt* correctness vs no memory (`-2.0` pts) |
| `E3 Config-C` (Outcome-Aware) correctness | `0.979` | **`0.921`** | Modest genuine gain over `Config-A` (`+0.9` pts) and clear win over `Config-B` (`+2.9` pts) |
| `E3` `Precision@5` / `Recall@5` (`Config-A`) | `N/A` / `N/A` | **`N/A` / `N/A`** | Correct (retrieval disabled) |
| `E4` NSGA-II `HV-3D` / `HV-6D` | `0.7579` / `0.6272` | **`0.7470` / `0.6257`** | Fastest (`0.102s`); leads **HV-3D** |
| `E4` Multi-Weight Greedy `HV-6D` / `IGD-3D` | *(identical to RS)* | **`0.6427` / `0.0441`** | Distinct algorithm; leads **HV-6D** & **IGD-3D** |
| `E4` Random Search `HV-3D` / `HV-6D` | *(identical to WS)* | **`0.7156` / `0.6159`** | Distinct independent RNG stream |
| `E12` `math` mean quality Δ (negative transfer) | *(inflated by bonus)* | **`-0.0068`** (`9/22` neg.) | Honest zero-bonus negative transfer revealed |

---

## 3. Honest Scientific Interpretation

- **What is genuinely demonstrated:**
  1. **Verification & Adaptive Stopping** deliver large, statistically significant composite gains (`+0.0524` `p=5.66e-10`, `+0.0610` `p=8.51e-07`, Cohen's *d* > `1.1`).
  2. **Outcome-aware retrieval** (`Config-C`) beats **semantic-only retrieval** (`Config-B`) in correctness (`0.921` vs `0.892`), `P@5` (`0.5208` vs `0.3208`), and `R@5` (`0.4203` vs `0.2565`) **with zero artificial bonus**.
  3. **Fail-closed verification** + **bounded `max_rounds`** produced a **10/10** completed live NVIDIA Nemotron run with **`FAR = 0.000`** (`precision = 1.000`) and **`~10×` lower cost**.
- **What is an honest trade-off (do NOT hide):**
  - `B8-Full-IRIS` trades higher cost (`$0.089` vs `$0.035`) for much higher raw correctness (`0.921` vs `0.779`).
  - **Multi-Weight Greedy Scalarization** beat **NSGA-II** on `HV-6D` (`0.6427` vs `0.6257`) and `IGD-3D` (`0.0441` vs `0.0518`), while **NSGA-II** won **`HV-3D`** (`0.7470`) and was **`>2×` faster** (`0.102s` vs `0.211s`).
  - On zero-bonus `E12`, `math` (`-0.0068`) and `web` (`-0.0036`) show mild negative transfer — confirming outcome-aware memory needs task-family gating / uncertainty thresholding before claiming universal transfer.

---

## 4. Security Remediation Status

- `.env.example` contains placeholders only; `git grep` scan on current tracked files finds **zero API keys**.
- **Action Required by Repository Owner:** Rotate any previously exposed `NVIDIA_API_KEY` (from historical commit `5662ef9` and chat) and `GOOGLE_API_KEY` (pasted in chat) in provider dashboards.
