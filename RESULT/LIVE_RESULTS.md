# IRIS: Live Model Results

- **Model:** `qwen/qwen4-35b-a3b` on the NVIDIA NIM free tier, for every system
- **Run date:** 2027-01-02
- **Code:** branch `fix/runtime-validity` (uncommitted changes on top of `4a6cdc4`)
- **Tasks:** 100 GSM8K and 164 HumanEval, sampled with `seed = 42`
- **Data:** [`live_e15/e15_rows.csv`](live_e15/e15_rows.csv), [`live_e15/e15_summary.json`](live_e15/e15_summary.json)

## Comparison on tasks that all six systems completed (250 of 264)

| System | Accuracy | Mean tokens | vs single: only this right / only single right | McNemar p |
| :--- | ---: | ---: | :---: | ---: |
| Single agent | 97.2% | 443 | n/a | n/a |
| **IRIS cascade** | 98.8% | 852 | 5 / 1 | 0.22 |
| IRIS team | 98.4% | 1,764 | 4 / 1 | 0.38 |
| LangGraph | 98.8% | 2,268 | 5 / 1 | 0.22 |
| AutoGen | 98.4% | 2,455 | 4 / 1 | 0.38 |
| CrewAI | 96.0% | 2,742 | 5 / 8 | 0.58 |

| Benchmark | Paired tasks | Single | IRIS cascade | IRIS team | LangGraph | AutoGen | CrewAI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K accuracy | 99 | 98.0% | 99.0% | 98.0% | 98.0% | 98.0% | 96.0% |
| GSM8K tokens | | 312 | 706 | 1,183 | 1,653 | 1,949 | 1,940 |
| HumanEval accuracy | 151 | 96.7% | 98.7% | 98.7% | 99.3% | 98.7% | 96.0% |
| HumanEval tokens | | 528 | 948 | 2,144 | 2,672 | 2,787 | 3,268 |

## What the data supports

1. **IRIS cascade used fewer tokens than the three framework pipelines** at similar accuracy: 62% fewer than LangGraph, 65% fewer than AutoGen, 69% fewer than CrewAI.
2. **IRIS cascade used about half the tokens of the always-on IRIS team** (852 vs 1,764).

## What the data does not support

1. **IRIS is not shown to be more accurate than a single agent.** The 1.6 point difference is not significant (p = 0.22).
2. **IRIS does not save tokens against a single agent.** It uses about 1.9 times as many (95% CI of the extra tokens: 313 to 531 per task).
3. **The accuracy difference cannot be credited to orchestration.** The cascade escalated on 3 of 250 tasks. Of the 5 tasks it solved and the single agent missed, only 1 had escalated. The other 4 are differences between two first attempts (different prompts, sampling at temperature 0.2).
4. **The verification step is not shown to work.** Its final verdict passed all 250 answers, including the 3 wrong ones (false accept rate 1.0 on 3 cases).
5. The framework comparison reflects the three-agent pipelines written for this study, not the best each framework can do.

## Limits

- **Near ceiling.** The single agent already scores 97%, so these benchmarks cannot separate the systems. Harder tasks are needed.
- **14 HumanEval tasks are excluded** because at least one system hit the rate limit or got an empty reply. This may not be random. Accuracy on all completed runs: single 96.5% (259), IRIS cascade 98.8% (253), IRIS team 98.4% (252), LangGraph 97.7% (258), AutoGen 97.3% (258), CrewAI 94.6% (257).
- **Latency is not comparable.** It includes rate-limit waits on a shared free tier, and the run was interrupted and resumed.
- **Cost is an estimate** from a price table, not a bill.
- **One model, one seed.**
- **Interrupted run.** The launching shell was stopped for low memory. HumanEval runs scored after that point were wrong (the code checker inherited a dead input handle). All rows for HumanEval task 126 onwards were discarded and rerun after the fix. Model answers are not stored, so rows cannot be rescored offline.

## 10-task check with known answers (E9)

10 of 10 correct ([`live_nvidia/`](live_nvidia/)). With no wrong answers, it says nothing about whether verification can catch errors.

## Not regenerated

- **Gemini runs:** no Google key available.
- **Simulator-vs-live comparison (E10B):** it used the verifier's confidence as "quality", which does not measure quality.
- **Old E13 and E14 runs:** replaced by the comparison above.
