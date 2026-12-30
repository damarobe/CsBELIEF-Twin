"""Evaluation metrics, statistical tests, diagnostics, and counterfactuals."""

from .metrics import (
    compute_point_metrics,
    compute_probabilistic_metrics,
    compute_process_metrics,
    compute_tag_error,
    compute_stratified_calibration,
    evaluate_predictions,
)
from .stats import (
    wilcoxon_holm_comparison,
    paired_median_relative_improvement,
    bootstrap_ci_by_site,
)

__all__ = [
    "compute_point_metrics",
    "compute_probabilistic_metrics",
    "compute_process_metrics",
    "compute_tag_error",
    "compute_stratified_calibration",
    "evaluate_predictions",
    "wilcoxon_holm_comparison",
    "paired_median_relative_improvement",
    "bootstrap_ci_by_site",
]
