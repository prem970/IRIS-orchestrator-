"""
IRIS — Statistical Validation Module (Corrected for Pseudoreplication)

Fixes applied:
  - Task-level aggregation prevents treating (task × seed) replicates as independent units
  - Cluster bootstrap 95% confidence intervals resampling independent tasks
  - McNemar's test for paired binary correctness comparisons
  - Paired t-test (parametric) & Wilcoxon signed-rank test (non-parametric)
  - Paired Cohen's d with practical-significance annotation
  - Monotonic Holm-Bonferroni correction within documented comparison families
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats


@dataclass
class SummaryStats:
    n: int
    mean: float
    std: float
    median: float
    iqr: float
    ci95_low: float
    ci95_high: float

    def to_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "median": round(self.median, 4),
            "iqr": round(self.iqr, 4),
            "ci95_low": round(self.ci95_low, 4),
            "ci95_high": round(self.ci95_high, 4),
        }


def compute_summary(values: list[float] | np.ndarray) -> SummaryStats:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return SummaryStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    median = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr = float(q75 - q25)
    if n > 1 and std > 0:
        se = std / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low, ci_high = mean - t_crit * se, mean + t_crit * se
    else:
        ci_low, ci_high = mean, mean
    return SummaryStats(n, mean, std, median, iqr, ci_low, ci_high)


def aggregate_by_task(
    task_seed_values: dict[str, list[float]],
    task_order: list[str] | None = None,
) -> np.ndarray:
    """
    Collapse repeated seeds WITHIN each independent task to prevent pseudoreplication.
    Returns one mean observation per task in deterministic order.
    """
    keys = task_order if task_order is not None else sorted(task_seed_values.keys())
    return np.array([float(np.mean(task_seed_values[k])) for k in keys if k in task_seed_values], dtype=np.float64)


def cluster_bootstrap_ci(
    diff: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric percentile bootstrap 95% CI over independent task-level differences."""
    arr = np.asarray(diff, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    return lo, hi


def paired_cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def mcnemar_test(correct_a: list[int] | np.ndarray, correct_b: list[int] | np.ndarray) -> dict[str, Any]:
    """
    Exact McNemar's test (binomial on discordant pairs) for paired binary correctness.
    """
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n_a_only": 0, "n_b_only": 0, "n_discordant": 0, "p_value": 1.0}
    res = stats.binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided")
    return {
        "n_a_only": n10,
        "n_b_only": n01,
        "n_discordant": n_disc,
        "p_value": float(f"{res.pvalue:.3e}"),
    }


def compare_paired(
    system_a: list[float] | np.ndarray,
    system_b: list[float] | np.ndarray,
    name_a: str = "B8-Full-IRIS",
    name_b: str = "Baseline",
    metric: str = "composite_score",
    n_seeds: int = 1,
    family: str = "primary_vs_b8",
    seed: int = 42,
) -> dict[str, Any]:
    """
    Paired comparison on independent task-level units (after aggregating seeds per task).
    Includes paired t-test, Wilcoxon signed-rank, bootstrap 95% CI, and paired Cohen's d.
    """
    a = np.asarray(system_a, dtype=np.float64)
    b = np.asarray(system_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    sum_diff = compute_summary(diff)
    boot_lo, boot_hi = cluster_bootstrap_ci(diff, n_boot=2000, seed=seed)

    if len(diff) > 1 and np.std(diff, ddof=1) > 1e-12:
        t_stat, t_pval = stats.ttest_rel(a, b)
        t_stat, t_pval = float(t_stat), float(t_pval)
    else:
        t_stat, t_pval = 0.0, 1.0

    if np.any(np.abs(diff) > 1e-12):
        try:
            w_stat, w_pval = stats.wilcoxon(a, b, zero_method="wilcox")
            w_stat, w_pval = float(w_stat), float(w_pval)
        except ValueError:
            w_stat, w_pval = 0.0, 1.0
    else:
        w_stat, w_pval = 0.0, 1.0

    d = paired_cohens_d(a, b)
    abs_d = abs(d)
    if abs_d >= 0.8:
        magnitude = "large"
    elif abs_d >= 0.5:
        magnitude = "medium"
    elif abs_d >= 0.2:
        magnitude = "small"
    else:
        magnitude = "negligible"

    return {
        "family": family,
        "system_a": name_a,
        "system_b": name_b,
        "metric": metric,
        "n_independent_tasks": len(a),
        "n_seeds_aggregated": n_seeds,
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "median_diff": round(float(np.median(diff)), 4),
        "iqr_diff": round(sum_diff.iqr, 4),
        "mean_diff": round(mean_diff, 4),
        "diff_ci95_low": round(sum_diff.ci95_low, 4),
        "diff_ci95_high": round(sum_diff.ci95_high, 4),
        "boot_ci95_low": round(boot_lo, 4),
        "boot_ci95_high": round(boot_hi, 4),
        "t_stat": round(t_stat, 4),
        "t_pval": float(f"{t_pval:.3e}"),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_pval": float(f"{w_pval:.3e}"),
        "cohens_d": round(d, 4),
        "effect_magnitude": magnitude,
    }


def holm_bonferroni_correct(
    comparisons: list[dict[str, Any]],
    p_key: str = "wilcoxon_pval",
) -> list[dict[str, Any]]:
    """
    Strictly monotonic Holm-Bonferroni step-down correction within one comparison family.
    Adds `p_holm`, `significant_005`, and `practical_sig`.
    """
    m = len(comparisons)
    if m == 0:
        return comparisons
    indexed = sorted(enumerate(comparisons), key=lambda x: x[1][p_key])
    max_adj = 0.0
    results = [dict(c) for c in comparisons]
    for rank, (orig_idx, comp) in enumerate(indexed):
        adj = min(1.0, comp[p_key] * (m - rank))
        max_adj = max(max_adj, adj)
        sig = bool(max_adj < 0.05)
        results[orig_idx]["p_holm"] = float(f"{max_adj:.3e}")
        results[orig_idx]["significant_005"] = sig
        results[orig_idx]["practical_sig"] = bool(sig and abs(comp.get("cohens_d", 0.0)) >= 0.2)
    return results
