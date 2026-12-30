"""Comprehensive point, probabilistic, process, and calibration metrics (Section VII).

Implements:
- Point: MAE, NRMSE, R^2 (on log activity for concentrations; linear scale for closure)
- Probabilistic: CRPS (Gaussian & empirical sample-based), NLL, PICP_90, PICP_95, MPIW, Interval Score
- Process: exchangeable-fraction MAE, FES-bound-fraction MAE, O-layer fraction MAE,
  migration-center MAE, relaxation-depth MAE, canopy-flux RE, litterfall-flux RE, T_ag error, E_bal
- Stratified calibration: by forest type, activity decile, and time-since-deposition.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from ..encoder import MEASUREMENT_TYPE_TO_IDX
from ..physics import COMPARTMENT_TO_IDX


def compute_point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, NRMSE (normalized by std/IQR fallback), and R^2."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(y_t) & np.isfinite(y_p)
    y_t, y_p = y_t[valid], y_p[valid]
    if len(y_t) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "nrmse": float("nan"), "r2": float("nan")}

    err = y_p - y_t
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    std = float(np.std(y_t))
    nrmse = float(rmse / max(std, 1e-6))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12)) if ss_tot > 1e-12 else 0.0
    return {"mae": mae, "rmse": rmse, "nrmse": nrmse, "r2": r2}


def crps_gaussian_np(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form strictly proper CRPS for Gaussian predictive distributions."""
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-6)
    z = (np.asarray(y_true, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sig
    return sig * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))


def crps_samples_np(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Strictly proper empirical sample CRPS: E|X - y| - 0.5 * E|X - X'| (Gneiting & Raftery 2007).

    Args:
        y_true: shape (N,)
        samples: shape (N, S)
    """
    y = np.asarray(y_true, dtype=np.float64)[:, None]
    s = np.sort(np.asarray(samples, dtype=np.float64), axis=1)
    S = s.shape[1]
    term1 = np.mean(np.abs(s - y), axis=1)
    # Exact O(S log S) formula for 0.5 * E|X - X'| using sorted samples
    idx = np.arange(S, dtype=np.float64)
    weights = (2.0 * idx - S + 1.0) / (S * S)
    term2 = np.sum(s * weights[None, :], axis=1)
    return term1 - term2


def interval_score_np(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """Strictly proper Winkler Interval Score at nominal coverage (1 - alpha)."""
    width = upper - lower
    below = np.maximum(lower - y_true, 0.0)
    above = np.maximum(y_true - upper, 0.0)
    return width + (2.0 / alpha) * (below + above)


def compute_probabilistic_metrics(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    is_censored: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute CRPS, NLL, PICP_90, PICP_95, MPIW_95, and Interval Score (95%)."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    s = np.asarray(sigma, dtype=np.float64).ravel()
    cens = (
        np.asarray(is_censored, dtype=np.float64).ravel()
        if is_censored is not None
        else np.zeros_like(y_t)
    )

    valid = np.isfinite(y_t) & np.isfinite(m) & np.isfinite(s) & (s > 0)
    if not np.any(valid):
        return {
            "crps": float("nan"),
            "nll": float("nan"),
            "picp_90": float("nan"),
            "picp_95": float("nan"),
            "mpiw_95": float("nan"),
            "interval_score_95": float("nan"),
        }

    y_v, m_v, s_v, c_v = y_t[valid], m[valid], np.maximum(s[valid], 1e-6), cens[valid]
    unc = c_v < 0.5

    # NLL includes Tobit censored likelihood for <LOD observations
    nll_arr = np.empty_like(y_v)
    if np.any(unc):
        nll_arr[unc] = 0.5 * math.log(2.0 * math.pi) + np.log(s_v[unc]) + 0.5 * ((y_v[unc] - m_v[unc]) / s_v[unc]) ** 2
    if np.any(~unc):
        z_lod = (y_v[~unc] - m_v[~unc]) / s_v[~unc]
        nll_arr[~unc] = -np.maximum(norm.logcdf(z_lod), -50.0)
    nll = float(np.mean(nll_arr))

    if not np.any(unc):
        return {
            "crps": float("nan"),
            "nll": nll,
            "picp_90": float("nan"),
            "picp_95": float("nan"),
            "mpiw_95": float("nan"),
            "interval_score_95": float("nan"),
        }

    yu, mu_u, su = y_v[unc], m_v[unc], s_v[unc]
    crps = float(np.mean(crps_gaussian_np(yu, mu_u, su)))

    z90 = 1.6448536269514722
    z95 = 1.959963984540054
    lo90, hi90 = mu_u - z90 * su, mu_u + z90 * su
    lo95, hi95 = mu_u - z95 * su, mu_u + z95 * su

    picp_90 = float(np.mean((yu >= lo90) & (yu <= hi90)))
    picp_95 = float(np.mean((yu >= lo95) & (yu <= hi95)))
    mpiw_95 = float(np.mean(hi95 - lo95))
    iscore_95 = float(np.mean(interval_score_np(yu, lo95, hi95, alpha=0.05)))

    return {
        "crps": crps,
        "nll": nll,
        "picp_90": picp_90,
        "picp_95": picp_95,
        "mpiw_95": mpiw_95,
        "interval_score_95": iscore_95,
    }


def compute_tag_error(
    tree_conc_true_log: np.ndarray,
    tree_conc_pred_log: np.ndarray,
    soil_inv_bq_m2: np.ndarray,
) -> float:
    """Compute MAE on log aggregated transfer factor T_ag = C_tree (Bq/kg) / I_soil (Bq/m^2)."""
    valid = np.isfinite(tree_conc_true_log) & np.isfinite(tree_conc_pred_log) & (soil_inv_bq_m2 > 0)
    if not np.any(valid):
        return float("nan")
    log_soil = np.log(soil_inv_bq_m2[valid])
    tag_true = tree_conc_true_log[valid] - log_soil
    tag_pred = tree_conc_pred_log[valid] - log_soil
    return float(np.mean(np.abs(tag_pred - tag_true)))


def compute_process_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meas_types: np.ndarray,
    compartments: np.ndarray,
) -> Dict[str, float]:
    """Compute independent process-factor reconstruction metrics (Table V / tab:process).

    - Exchangeable frac. MAE
    - O-layer frac. MAE
    - Migration-center MAE (linear cm)
    - Relaxation-depth MAE (linear cm)
    - Canopy-flux RE (relative error on linear flux)
    - Litterfall-flux RE (relative error on linear flux)
    """
    mt = np.asarray(meas_types)
    cp = np.asarray(compartments)
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    def _mae(mask: np.ndarray, exp_scale: bool = False) -> float:
        m = mask & np.isfinite(yt) & np.isfinite(yp)
        if not np.any(m):
            return float("nan")
        if exp_scale:
            return float(np.mean(np.abs(np.exp(yp[m]) - np.exp(yt[m]))))
        return float(np.mean(np.abs(yp[m] - yt[m])))

    def _rel_err(mask: np.ndarray) -> float:
        m = mask & np.isfinite(yt) & np.isfinite(yp)
        if not np.any(m):
            return float("nan")
        t_lin = np.exp(yt[m])
        p_lin = np.exp(yp[m])
        return float(np.mean(np.abs(p_lin - t_lin) / np.maximum(np.abs(t_lin), 1e-9)))

    is_flux = mt == MEASUREMENT_TYPE_TO_IDX["flux"]
    is_canopy_flux = is_flux & (cp == COMPARTMENT_TO_IDX["canopy"])
    is_litter_flux = is_flux & (
        (cp == COMPARTMENT_TO_IDX["litter"]) | (cp == COMPARTMENT_TO_IDX["foliage"])
    )

    return {
        "exchangeable_frac_mae": _mae(mt == MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"], exp_scale=False),
        "o_layer_frac_mae": _mae(mt == MEASUREMENT_TYPE_TO_IDX["o_layer_frac"], exp_scale=False),
        "migration_center_mae": _mae(mt == MEASUREMENT_TYPE_TO_IDX["migration_center"], exp_scale=True),
        "relaxation_depth_mae": _mae(mt == MEASUREMENT_TYPE_TO_IDX["relaxation_depth"], exp_scale=True),
        "canopy_flux_re": _rel_err(is_canopy_flux),
        "litterfall_flux_re": _rel_err(is_litter_flux),
    }


def compute_stratified_calibration(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    forest_types: np.ndarray,
    times_yr: np.ndarray,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Assess calibration globally and within forest-type, activity-decile, and time strata (Sec. VII)."""
    valid = np.isfinite(y_true) & np.isfinite(mu) & np.isfinite(sigma) & (sigma > 0)
    y_v, m_v, s_v = y_true[valid], mu[valid], sigma[valid]
    ft_v, t_v = forest_types[valid], times_yr[valid]

    out: Dict[str, Dict[str, Dict[str, float]]] = {
        "by_forest_type": {},
        "by_activity_decile": {},
        "by_time_stratum": {},
    }
    if len(y_v) == 0:
        return out

    # By forest type
    for ft in np.unique(ft_v):
        idx = ft_v == ft
        out["by_forest_type"][str(int(ft))] = compute_probabilistic_metrics(y_v[idx], m_v[idx], s_v[idx])

    # By activity decile
    edges = np.quantile(y_v, np.linspace(0.0, 1.0, 11))
    for d in range(10):
        lo, hi = edges[d], edges[d + 1]
        idx = (y_v >= lo) & (y_v <= hi if d == 9 else y_v < hi)
        if np.any(idx):
            out["by_activity_decile"][f"decile_{d + 1}"] = compute_probabilistic_metrics(
                y_v[idx], m_v[idx], s_v[idx]
            )

    # By time-since-deposition regime: early (<=3 yr), transition (3-6 yr), quasi-equilibrium (>6 yr)
    regimes = [("early_0_3yr", t_v <= 3.0), ("mid_3_6yr", (t_v > 3.0) & (t_v <= 6.0)), ("late_gt6yr", t_v > 6.0)]
    for name, idx in regimes:
        if np.any(idx):
            out["by_time_stratum"][name] = compute_probabilistic_metrics(y_v[idx], m_v[idx], s_v[idx])

    return out


def evaluate_predictions(
    y_true: np.ndarray,
    mu_pred: np.ndarray,
    sigma_pred: Optional[np.ndarray],
    is_censored: np.ndarray,
    site_ids: np.ndarray,
    meas_types: np.ndarray,
    compartments: np.ndarray,
    soil_dep_bq_m2: np.ndarray,
    e_bal_values: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Aggregate all Table IV metrics by held-out site as specified in Section VIII."""
    unc = is_censored < 0.5
    unique_sites = np.unique(site_ids)

    per_site_mae: Dict[int, float] = {}
    per_site_crps: Dict[int, float] = {}
    per_site_nll: Dict[int, float] = {}

    for sid in unique_sites:
        sm = (site_ids == sid) & unc
        if np.any(sm):
            per_site_mae[int(sid)] = compute_point_metrics(y_true[sm], mu_pred[sm])["mae"]
        if sigma_pred is not None and np.any(site_ids == sid):
            pm = compute_probabilistic_metrics(
                y_true[site_ids == sid],
                mu_pred[site_ids == sid],
                sigma_pred[site_ids == sid],
                is_censored[site_ids == sid],
            )
            if np.isfinite(pm["crps"]):
                per_site_crps[int(sid)] = pm["crps"]
            if np.isfinite(pm["nll"]):
                per_site_nll[int(sid)] = pm["nll"]

    point = compute_point_metrics(y_true[unc], mu_pred[unc])
    prob = (
        compute_probabilistic_metrics(y_true, mu_pred, sigma_pred, is_censored)
        if sigma_pred is not None
        else {
            "crps": float("nan"),
            "nll": float("nan"),
            "picp_90": float("nan"),
            "picp_95": float("nan"),
            "mpiw_95": float("nan"),
            "interval_score_95": float("nan"),
        }
    )
    proc = compute_process_metrics(y_true[unc], mu_pred[unc], meas_types[unc], compartments[unc])

    # T_ag error on tree tissue concentration records
    tree_comps = {
        COMPARTMENT_TO_IDX["sapwood"],
        COMPARTMENT_TO_IDX["heartwood"],
        COMPARTMENT_TO_IDX["foliage"],
        COMPARTMENT_TO_IDX["root"],
    }
    is_tree_conc = (
        unc
        & (meas_types == MEASUREMENT_TYPE_TO_IDX["tissue_concentration"])
        & np.isin(compartments, list(tree_comps))
    )
    tag_err = (
        compute_tag_error(y_true[is_tree_conc], mu_pred[is_tree_conc], soil_dep_bq_m2[is_tree_conc])
        if np.any(is_tree_conc)
        else float("nan")
    )

    e_bal_mean = float(np.nanmean(e_bal_values)) if e_bal_values is not None and len(e_bal_values) > 0 else float("nan")

    return {
        **point,
        **prob,
        **proc,
        "tag_err": tag_err,
        "e_bal": e_bal_mean,
        "per_site_mae": per_site_mae,
        "per_site_crps": per_site_crps,
        "per_site_nll": per_site_nll,
    }
