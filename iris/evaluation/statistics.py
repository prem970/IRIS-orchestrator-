"""
IRIS — Statistical Validation Module
Implements publication-grade statistical tests recommended in the roadmap:
  - Descriptive stats: mean, std, median, IQR, 95% confidence interval (t-dist)
  - Paired t-test (parametric)
  - Wilcoxon signed-rank test (non-parametric)
  - Effect sizes: paired Cohen's d
  - Holm-Bonferroni multiple-comparison correction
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
    """Compute descriptive statistics including 95% confidence interval."""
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


def paired_cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d = mean(a - b) / std(a - b, ddof=1)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(diff) / sd)


def compare_paired(
    system_a: list[float] | np.ndarray,
    system_b: list[float] | np.ndarray,
    name_a: str = "B8-Full-IRIS",
    name_b: str = "Baseline",
    metric: str = "composite_score",
) -> dict[str, Any]:
    """Run paired t-test, Wilcoxon signed-rank, and Cohen's d between two systems."""
    a = np.asarray(system_a, dtype=np.float64)
    b = np.asarray(system_b, dtype=np.float64)
    diff = a - b
    mean_diff = float(np.mean(diff))
    sum_diff = compute_summary(diff)

    # Paired t-test
    if len(diff) > 1 and np.std(diff, ddof=1) > 1e-12:
        t_stat, t_pval = stats.ttest_rel(a, b)
        t_stat, t_pval = float(t_stat), float(t_pval)
    else:
        t_stat, t_pval = 0.0, 1.0

    # Wilcoxon signed-rank (handle all-zero diffs safely)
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
        "system_a": name_a,
        "system_b": name_b,
        "metric": metric,
        "n": len(a),
        "mean_a": round(float(np.mean(a)), 4),
        "mean_b": round(float(np.mean(b)), 4),
        "mean_diff": round(mean_diff, 4),
        "diff_ci95_low": round(sum_diff.ci95_low, 4),
        "diff_ci95_high": round(sum_diff.ci95_high, 4),
        "t_stat": round(t_stat, 4),
        "t_pval": float(f"{t_pval:.3e}"),
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_pval": float(f"{w_pval:.3e}"),
        "cohens_d": round(d, 4),
        "effect_magnitude": magnitude,
    }


def holm_bonferroni_correct(comparisons: list[dict[str, Any]], p_key: str = "wilcoxon_pval") -> list[dict[str, Any]]:
    """
    Apply Holm-Bonferroni step-down correction for multiple comparisons.
    Adds `p_holm` and `significant_005` to each comparison dictionary.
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
        results[orig_idx]["p_holm"] = float(f"{max_adj:.3e}")
        results[orig_idx]["significant_005"] = bool(max_adj < 0.05)
    return results
