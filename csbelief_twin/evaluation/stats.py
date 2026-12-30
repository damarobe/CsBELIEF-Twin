"""Statistical hypothesis testing and effect-size estimation (Section VII).

Implements:
- Two-sided Wilcoxon signed-rank tests on per-site errors (Wilcoxon 1945)
- Holm-Bonferroni family-wise error rate correction across metrics (Holm 1979)
- Paired median relative improvement
- Bootstrap 95% confidence intervals (10,000 resamples by site)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon


def paired_median_relative_improvement(
    baseline_errors: np.ndarray,
    proposed_errors: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Paired median relative error reduction: median((err_base - err_prop) / (|err_base| + eps))."""
    b = np.asarray(baseline_errors, dtype=np.float64)
    p = np.asarray(proposed_errors, dtype=np.float64)
    valid = np.isfinite(b) & np.isfinite(p)
    if not np.any(valid):
        return float("nan")
    rel = (b[valid] - p[valid]) / (np.abs(b[valid]) + eps)
    return float(np.median(rel))


def bootstrap_ci_by_site(
    baseline_errors: np.ndarray,
    proposed_errors: np.ndarray,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 11,
) -> Tuple[float, float, float]:
    """Bootstrap 95% CI (default 10,000 resamples by site) for paired median relative improvement."""
    b = np.asarray(baseline_errors, dtype=np.float64)
    p = np.asarray(proposed_errors, dtype=np.float64)
    valid = np.isfinite(b) & np.isfinite(p)
    b, p = b[valid], p[valid]
    n = len(b)
    if n == 0:
        return float("nan"), float("nan"), float("nan")

    rel = (b - p) / (np.abs(b) + 1e-12)
    point = float(np.median(rel))
    if n == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_medians = np.median(rel[idx], axis=1)
    lo = float(np.quantile(boot_medians, alpha / 2.0))
    hi = float(np.quantile(boot_medians, 1.0 - alpha / 2.0))
    return point, lo, hi


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down sequentially rejective FWER adjustment across a family of tests."""
    items = sorted(p_values.items(), key=lambda kv: kv[1] if np.isfinite(kv[1]) else 1.0)
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, pval) in enumerate(items):
        if not np.isfinite(pval):
            adjusted[name] = float("nan")
            continue
        adj = min(1.0, (m - rank) * float(pval))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def wilcoxon_holm_comparison(
    baseline_per_site_by_metric: Dict[str, Dict[int, float]],
    proposed_per_site_by_metric: Dict[str, Dict[int, float]],
    n_bootstrap: int = 10000,
    seed: int = 11,
) -> Dict[str, Dict[str, float]]:
    """Run two-sided Wilcoxon signed-rank tests + Holm correction + 10k-resample site bootstrap CI."""
    raw_p: Dict[str, float] = {}
    stats_out: Dict[str, Dict[str, float]] = {}

    for metric, base_map in baseline_per_site_by_metric.items():
        prop_map = proposed_per_site_by_metric.get(metric, {})
        common_sites = sorted(set(base_map.keys()) & set(prop_map.keys()))
        if len(common_sites) < 2:
            raw_p[metric] = float("nan")
            stats_out[metric] = {
                "n_sites": float(len(common_sites)),
                "wilcoxon_stat": float("nan"),
                "p_raw": float("nan"),
                "p_holm": float("nan"),
                "median_rel_improvement": float("nan"),
                "ci95_lo": float("nan"),
                "ci95_hi": float("nan"),
            }
            continue

        b_arr = np.array([base_map[s] for s in common_sites], dtype=np.float64)
        p_arr = np.array([prop_map[s] for s in common_sites], dtype=np.float64)
        diff = b_arr - p_arr

        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            res = wilcoxon(b_arr, p_arr, alternative="two-sided", zero_method="wilcox")
            stat, pval = float(res.statistic), float(res.pvalue)

        med, lo, hi = bootstrap_ci_by_site(b_arr, p_arr, n_resamples=n_bootstrap, seed=seed)
        raw_p[metric] = pval
        stats_out[metric] = {
            "n_sites": float(len(common_sites)),
            "wilcoxon_stat": stat,
            "p_raw": pval,
            "p_holm": float("nan"),
            "median_rel_improvement": med,
            "ci95_lo": lo,
            "ci95_hi": hi,
        }

    adj = holm_bonferroni(raw_p)
    for metric, p_adj in adj.items():
        stats_out[metric]["p_holm"] = p_adj

    return stats_out
