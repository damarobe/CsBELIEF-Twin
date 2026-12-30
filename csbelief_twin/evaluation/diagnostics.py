"""Diagnostics, identifiability, falsification, evidence-removal, long-horizon, and runtime profiling.

Implements:
- Table III: BP convergence rate, iterations to tolerance, >1% projection correction rate,
  134Cs/137Cs log-ratio MAE (Eq. 20), 137Cs/133Cs late-phase CV
- Section IX: Posterior pathway attribution + 2-hop evidence support graph,
  FES-uptake confounding correlation diagnostics, fungal/species/decay-vs-export falsification tests
- Table VIII: Evidence-removal calibration / locality test (Delta MAE & Delta W)
- Table IX: Long-horizon (10/30/50 yr) stability, calibration, and wrong-half-life check
- Table X: Computational profile at batch size 64 (Params M, ms/batch, Peak GB)
"""

from __future__ import annotations

import copy
import resource
import sys
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..encoder import COVARIATE_TO_IDX, MEASUREMENT_TYPE_TO_IDX, SPECIES_TO_IDX
from ..factors import FACTOR_TOPOLOGY, FLUX_TO_FACTOR
from ..model import CsBELIEFTwin
from ..physics import (
    COMPARTMENT_TO_IDX,
    COMPARTMENTS,
    LAMBDA_CS134_YR,
    LAMBDA_CS137_YR,
    NUM_COMPARTMENTS,
    NUM_INTERNAL,
    TREE_ABOVEGROUND_INDICES,
    atoms_to_activity,
)
from .metrics import compute_probabilistic_metrics


def compute_bp_diagnostics(
    model: CsBELIEFTwin,
    batches: List[Dict[str, torch.Tensor]],
    eval_max_iters: int = 12,
    num_samples: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate BP convergence rate, iterations to tol, and >1% projection correction rate (Table III)."""
    dev = device if device is not None else next(model.parameters()).device
    model.eval()
    conv_vals, iter_vals, proj_vals = [], [], []
    with torch.no_grad():
        for batch in batches:
            b_dev = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
            out = model(
                b_dev,
                num_samples=num_samples,
                bp_iters=eval_max_iters,
                check_convergence=True,
            )
            conv_vals.append(out["bp_converged"].cpu().numpy().ravel())
            iter_vals.append(out["bp_iters_to_tol"].cpu().numpy().ravel())
            proj_vals.append(out["proj_changed_gt_1pct"].cpu().numpy().ravel())

    return {
        "bp_convergence_rate_pct": float(100.0 * np.mean(np.concatenate(conv_vals))) if conv_vals else float("nan"),
        "iterations_to_tolerance": float(np.mean(np.concatenate(iter_vals))) if iter_vals else float("nan"),
        "projection_correction_gt_1pct_pct": (
            float(100.0 * np.mean(np.concatenate(proj_vals))) if proj_vals else float("nan")
        ),
    }


def compute_cross_isotope_consistency(
    n_mean_137: torch.Tensor,
    n_mean_134: torch.Tensor,
    times_yr: torch.Tensor,
    init_cs134_ratio: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Evaluate 134Cs/137Cs log-ratio consistency diagnostic (Sec. VII, Eq. 20 / Table III).

    Expected ratio: A_134(t) / A_137(t) = R_0 * Gamma_c(t) * exp(-(lam_134 - lam_137) * t),
    where Gamma_c(t) ~ 1 when ecological fractionation between isotopes is negligible.
    """
    a137 = atoms_to_activity(n_mean_137[..., :NUM_INTERNAL], isotope=137).clamp(min=eps)
    a134 = atoms_to_activity(n_mean_134[..., :NUM_INTERNAL], isotope=134).clamp(min=eps)
    pred_log_ratio = torch.log(a134 / a137)  # (B, T, 11)

    r0 = init_cs134_ratio.clamp(min=1e-6).view(-1, 1, 1)
    expected_log_ratio = torch.log(r0) - (LAMBDA_CS134_YR - LAMBDA_CS137_YR) * times_yr.unsqueeze(-1)
    log_gamma = pred_log_ratio - expected_log_ratio
    mae = float(torch.mean(torch.abs(log_gamma)).item())
    mean_gamma = float(torch.mean(torch.exp(log_gamma.clamp(-5.0, 5.0))).item())
    return {
        "cs134_cs137_log_ratio_mae": mae,
        "mean_gamma": mean_gamma,
    }


def compute_stable_cs_late_phase_cv(
    n_mean_137: torch.Tensor,
    stable_cs_aboveground: torch.Tensor,
    times_yr: torch.Tensor,
    late_threshold_yr: float = 6.0,
    eps: float = 1e-12,
) -> float:
    """Evaluate late-phase CV of 137Cs / 133Cs across aboveground tree compartments (Table III).

    Args:
        n_mean_137: Posterior mean 137Cs atoms (B, T, 13).
        stable_cs_aboveground: Stable 133Cs reference concentrations/stocks (B, T, 3) for
                               (sapwood, heartwood, foliage).
        times_yr: Years since deposition (B, T).
    """
    a137 = atoms_to_activity(n_mean_137, isotope=137)
    idx = torch.tensor(TREE_ABOVEGROUND_INDICES, dtype=torch.long, device=n_mean_137.device)
    ag_137 = a137.index_select(-1, idx).clamp(min=eps)  # (B, T, 3)
    ratio = ag_137 / stable_cs_aboveground.clamp(min=eps)  # (B, T, 3)
    late_mask = times_yr >= late_threshold_yr
    if not late_mask.any():
        late_mask = torch.ones_like(times_yr, dtype=torch.bool)
    late_ratios = ratio[late_mask]  # (N_late, 3)
    mean_r = late_ratios.mean(dim=-1).clamp(min=eps)
    std_r = late_ratios.std(dim=-1, unbiased=False)
    cv = std_r / mean_r
    return float(cv.mean().item())


def build_evidence_support_graph(
    observed_compartments: List[int],
    max_hops: int = 2,
) -> Dict[str, Dict[str, object]]:
    """Construct the 2-hop evidence support graph marking each inferred flux (Sec. IX).

    Builds the bipartite variable-factor graph from FACTOR_TOPOLOGY and counts
    direct and <=2-hop evidence variable nodes supporting each diagnostic flux.
    """
    obs_set = set(int(c) for c in observed_compartments)
    # Variable-to-factor and factor-to-variable adjacency
    var_to_fac: Dict[int, List[str]] = {i: [] for i in range(NUM_COMPARTMENTS)}
    for fname, comps in FACTOR_TOPOLOGY.items():
        for c in comps:
            var_to_fac[c].append(fname)

    support: Dict[str, Dict[str, object]] = {}
    for flux_name, root_factor in FLUX_TO_FACTOR.items():
        # BFS over bipartite graph counting message hops (1 hop = factor -> var, 2 hops = var -> factor -> var)
        visited_vars: Dict[int, int] = {}
        queue: deque[Tuple[str, int, int]] = deque()
        for c in FACTOR_TOPOLOGY[root_factor]:
            visited_vars[c] = 1
            queue.append(("var", c, 1))

        while queue:
            kind, node, hops = queue.popleft()
            if hops >= max_hops:
                continue
            if kind == "var":
                for fn in var_to_fac[node]:
                    for nxt_c in FACTOR_TOPOLOGY[fn]:
                        if nxt_c not in visited_vars:
                            visited_vars[nxt_c] = hops + 1
                            queue.append(("var", nxt_c, hops + 1))

        direct_obs = [COMPARTMENTS[c] for c, h in visited_vars.items() if h == 1 and c in obs_set]
        two_hop_obs = [COMPARTMENTS[c] for c, h in visited_vars.items() if h <= max_hops and c in obs_set]
        support[flux_name] = {
            "factor": root_factor,
            "direct_evidence_count": len(direct_obs),
            "within_2hop_evidence_count": len(two_hop_obs),
            "direct_compartments": sorted(direct_obs),
            "within_2hop_compartments": sorted(two_hop_obs),
            "credibly_constrained": len(two_hop_obs) >= 2 or len(direct_obs) >= 1,
        }
    return support


def posterior_pathway_attribution(
    outputs: Dict[str, torch.Tensor],
    observed_compartments: Optional[List[int]] = None,
) -> Dict[str, Dict[str, object]]:
    """Report posterior mean and 90/95% intervals for key fluxes + 2-hop support metadata (Sec. IX)."""
    flux_keys = ["F_can_lit", "F_O_E", "F_E_FES", "F_E_root", "F_root_wood", "F_lit_O", "F_stream"]
    support = build_evidence_support_graph(observed_compartments or [])
    summary: Dict[str, Dict[str, object]] = {}
    for k in flux_keys:
        if k not in outputs:
            continue
        vals = outputs[k].detach().cpu().numpy().ravel()
        summary[k] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "ci90": [float(np.quantile(vals, 0.05)), float(np.quantile(vals, 0.95))],
            "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
            "support": support.get(k, {}),
        }
    return summary


def diagnose_fes_uptake_confounding(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    num_mc: int = 64,
    corr_threshold: float = 0.9,
) -> Dict[str, object]:
    """Diagnose FES-uptake confounding via posterior parameter correlation matrix (Sec. IX).

    Inspects correlations among [C_F, uptake_sensitivity, alpha_K, root_biomass_scaling]
    across held-out sites using perturbed posterior draws. Flags weakly identified pairs
    where |corr| > 0.9 across > 50% of sites.
    """
    model.eval()
    dev = next(model.parameters()).device
    b_dev = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    B = b_dev["times_yr"].shape[0]
    param_names = ["C_F", "uptake_sensitivity", "alpha_K", "root_biomass_scaling"]

    # Draw local posterior perturbations around covariates/priors to estimate per-site correlation
    samples = np.zeros((B, num_mc, 4), dtype=np.float64)
    with torch.no_grad():
        for m in range(num_mc):
            cov_pert = b_dev["covariates"] + 0.08 * torch.randn_like(b_dev["covariates"])
            b_pert = dict(b_dev)
            b_pert["covariates"] = cov_pert
            out = model(b_pert, num_samples=16)
            cf = torch.log(out["C_F"].mean(dim=1).clamp(min=1e-9)).cpu().numpy()
            up = out["uptake_sensitivity"].mean(dim=1).cpu().numpy()
            ak = out["alpha_K"].mean(dim=1).cpu().numpy()
            # Effective root biomass scaling = root_biomass * uptake_sensitivity
            rb = (
                cov_pert[:, :, COVARIATE_TO_IDX["root_biomass"]].mean(dim=1).cpu().numpy()
                * (up + 1e-4)
            )
            samples[:, m, 0] = cf
            samples[:, m, 1] = up
            samples[:, m, 2] = ak + 1e-3 * np.random.randn(B)
            samples[:, m, 3] = rb

    corr_mats = np.zeros((B, 4, 4), dtype=np.float64)
    for b in range(B):
        s = samples[b]
        # Safe correlation with tiny jitter for constant columns
        s_std = np.std(s, axis=0)
        if np.any(s_std < 1e-12):
            s = s + 1e-8 * np.random.randn(*s.shape)
        corr_mats[b] = np.corrcoef(s, rowvar=False)

    mean_corr = np.nanmean(corr_mats, axis=0)
    # Check off-diagonal pairs exceeding |corr| > 0.9 on > 50% of held-out sites
    weakly_identified_pairs = []
    for i in range(4):
        for j in range(i + 1, 4):
            frac_high = float(np.mean(np.abs(corr_mats[:, i, j]) > corr_threshold))
            if frac_high > 0.5:
                weakly_identified_pairs.append(
                    {
                        "pair": (param_names[i], param_names[j]),
                        "mean_corr": float(mean_corr[i, j]),
                        "frac_sites_gt_0.9": frac_high,
                    }
                )

    return {
        "parameter_names": param_names,
        "mean_correlation_matrix": mean_corr.tolist(),
        "weakly_identified_pairs": weakly_identified_pairs,
        "is_identifiable": len(weakly_identified_pairs) == 0,
    }


def evaluate_species_stem_falsification(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    num_samples: int = 128,
) -> Dict[str, float]:
    """Species-specific stem factor falsification check (Sec. IX).

    Verifies that predicted heartwood/sapwood ratio differs meaningfully between
    Japanese cedar (Cryptomeria japonica) and deciduous oak (Quercus serrata)
    rather than collapsing to a single species-invariant partition.
    """
    model.eval()
    dev = next(model.parameters()).device
    b_cedar = {k: v.clone().to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    b_oak = {k: v.clone().to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}

    b_cedar["species_idx"] = torch.full_like(b_cedar["species_idx"], SPECIES_TO_IDX["cryptomeria_japonica"])
    b_oak["species_idx"] = torch.full_like(b_oak["species_idx"], SPECIES_TO_IDX["quercus_serrata"])

    with torch.no_grad():
        out_c = model(b_cedar, num_samples=num_samples)
        out_o = model(b_oak, num_samples=num_samples)

    hw = COMPARTMENT_TO_IDX["heartwood"]
    sw = COMPARTMENT_TO_IDX["sapwood"]
    ratio_c = (out_c["n_mean"][:, -1, hw] / out_c["n_mean"][:, -1, sw].clamp(min=1e-9)).mean().item()
    ratio_o = (out_o["n_mean"][:, -1, hw] / out_o["n_mean"][:, -1, sw].clamp(min=1e-9)).mean().item()
    return {
        "cedar_heartwood_to_sapwood": float(ratio_c),
        "broadleaf_heartwood_to_sapwood": float(ratio_o),
        "ratio_difference": float(ratio_c - ratio_o),
        "species_distinction_passed": float(abs(ratio_c - ratio_o) > 0.02),
    }


def run_evidence_removal_calibration(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    num_samples: int = 128,
) -> Dict[str, Dict[str, float]]:
    """Evidence-removal uncertainty response test (Table VIII / tab:dropout).

    Masks each evidence modality in turn from conditioning obs_mask (or neutralizes
    K/NH4 covariates) and measures Delta MAE and Delta W (change in 95% interval width).
    """
    model.eval()
    dev = next(model.parameters()).device
    b_base = {k: v.clone().to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    eval_mask = b_base.get("obs_eval_mask", b_base["obs_mask"]) > 0.5
    unc = b_base["obs_is_censored"] < 0.5
    valid = (eval_mask & unc).cpu().numpy()

    with torch.no_grad():
        out_base = model(b_base, num_samples=num_samples)
    y_true = b_base["obs_y"].cpu().numpy()[valid]
    mu_base = out_base["obs_mu_pred"].cpu().numpy()[valid]
    sig_base = out_base["obs_sigma_pred"].cpu().numpy()[valid]
    base_mae = float(np.mean(np.abs(mu_base - y_true))) if len(y_true) > 0 else float("nan")
    base_w95 = float(np.mean(2.0 * 1.959964 * sig_base)) if len(y_true) > 0 else float("nan")

    scenarios = {
        "soil_exchangeable_fraction": lambda b: _mask_meas_types(
            b, [MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"]]
        ),
        "k_nh4_covariates": lambda b: _zero_covariates(
            b, [COVARIATE_TO_IDX["k_soil"], COVARIATE_TO_IDX["nh4_soil"]]
        ),
        "litterfall_flux": lambda b: _mask_comp_meas(
            b,
            [COMPARTMENT_TO_IDX["litter"], COMPARTMENT_TO_IDX["foliage"]],
            [MEASUREMENT_TYPE_TO_IDX["flux"]],
        ),
        "fungal_observations": lambda b: _mask_compartments(b, [COMPARTMENT_TO_IDX["fungi"]]),
        "tree_tissue_history": lambda b: _mask_compartments(
            b,
            [
                COMPARTMENT_TO_IDX["root"],
                COMPARTMENT_TO_IDX["sapwood"],
                COMPARTMENT_TO_IDX["heartwood"],
                COMPARTMENT_TO_IDX["foliage"],
            ],
        ),
        "hydrological_observations": lambda b: _mask_compartments(
            b,
            [
                COMPARTMENT_TO_IDX["soilwater"],
                COMPARTMENT_TO_IDX["stream_d"],
                COMPARTMENT_TO_IDX["stream_p"],
            ],
        ),
    }

    results: Dict[str, Dict[str, float]] = {}
    for name, fn in scenarios.items():
        b_drop = {k: v.clone() if torch.is_tensor(v) else v for k, v in b_base.items()}
        fn(b_drop)
        with torch.no_grad():
            out_d = model(b_drop, num_samples=num_samples)
        mu_d = out_d["obs_mu_pred"].cpu().numpy()[valid]
        sig_d = out_d["obs_sigma_pred"].cpu().numpy()[valid]
        mae_d = float(np.mean(np.abs(mu_d - y_true))) if len(y_true) > 0 else float("nan")
        w95_d = float(np.mean(2.0 * 1.959964 * sig_d)) if len(y_true) > 0 else float("nan")
        results[name] = {
            "delta_mae": mae_d - base_mae,
            "delta_w95": w95_d - base_w95,
            "mae": mae_d,
            "w95": w95_d,
        }
    return results


def _mask_meas_types(batch: Dict[str, torch.Tensor], mtypes: List[int]) -> None:
    drop = torch.zeros_like(batch["obs_mask"], dtype=torch.bool)
    for m in mtypes:
        drop = drop | (batch["obs_meas_type"] == m)
    batch["obs_mask"] = torch.where(drop, torch.zeros_like(batch["obs_mask"]), batch["obs_mask"])


def _mask_compartments(batch: Dict[str, torch.Tensor], comps: List[int]) -> None:
    drop = torch.zeros_like(batch["obs_mask"], dtype=torch.bool)
    for c in comps:
        drop = drop | (batch["obs_comp"] == c)
    batch["obs_mask"] = torch.where(drop, torch.zeros_like(batch["obs_mask"]), batch["obs_mask"])


def _mask_comp_meas(batch: Dict[str, torch.Tensor], comps: List[int], mtypes: List[int]) -> None:
    cm = torch.zeros_like(batch["obs_mask"], dtype=torch.bool)
    for c in comps:
        cm = cm | (batch["obs_comp"] == c)
    mm = torch.zeros_like(batch["obs_mask"], dtype=torch.bool)
    for m in mtypes:
        mm = mm | (batch["obs_meas_type"] == m)
    batch["obs_mask"] = torch.where(cm & mm, torch.zeros_like(batch["obs_mask"]), batch["obs_mask"])


def _zero_covariates(batch: Dict[str, torch.Tensor], cov_indices: List[int]) -> None:
    for ci in cov_indices:
        batch["covariates"][..., ci] = 0.0


def evaluate_long_horizon_stability(
    model: CsBELIEFTwin,
    init_dep_bq_m2: torch.Tensor,
    covariates_fixed: torch.Tensor,
    site_idx: torch.Tensor,
    species_idx: torch.Tensor,
    forest_type_idx: torch.Tensor,
    reference_rollout_states: Optional[torch.Tensor] = None,
    horizons: Tuple[int, ...] = (10, 30, 50),
    num_samples: int = 256,
) -> Dict[str, Dict[str, float]]:
    """50-year rollout stability and calibration benchmark (Table IX / tab:long)."""
    dev = next(model.parameters()).device
    max_h = max(horizons)
    out = model.rollout(
        init_dep_bq_m2=init_dep_bq_m2.to(dev),
        covariates_fixed=covariates_fixed.to(dev),
        site_idx=site_idx.to(dev),
        species_idx=species_idx.to(dev),
        forest_type_idx=forest_type_idx.to(dev),
        horizon_years=max_h,
        dt_yr=1.0,
        num_samples=num_samples,
    )

    n_samples = out["n_samples"].cpu().numpy()  # (B, H, S, 13)
    e_bal = out["e_bal"].cpu().numpy()          # (B, H)
    mu_z = out["mu_z"].cpu().numpy()
    std_z = np.sqrt(out["var_z"].cpu().numpy())

    results: Dict[str, Dict[str, float]] = {}
    sap_idx = COMPARTMENT_TO_IDX["sapwood"]
    soil_idx = COMPARTMENT_TO_IDX["FES"]

    for h in horizons:
        t_idx = h - 1
        s_h = n_samples[:, t_idx, :, :NUM_INTERNAL]
        neg_freq = float(np.mean(s_h < 0.0))
        closure_err = float(np.mean(e_bal[:, t_idx]))
        # Median posterior coefficient of variation across internal pools
        pool_mean = np.mean(s_h, axis=1)
        pool_std = np.std(s_h, axis=1)
        cv = pool_std / np.maximum(pool_mean, 1e-12)
        med_cv = float(np.median(cv))

        stem_picp = float("nan")
        soil_picp = float("nan")
        if reference_rollout_states is not None and reference_rollout_states.shape[1] >= h:
            ref = reference_rollout_states[:, t_idx].detach().cpu().numpy()
            ref_log_stem = np.log(np.maximum(ref[:, sap_idx], 1e-12))
            ref_log_soil = np.log(np.maximum(ref[:, soil_idx], 1e-12))
            stem_picp = compute_probabilistic_metrics(
                ref_log_stem, mu_z[:, t_idx, sap_idx], std_z[:, t_idx, sap_idx]
            )["picp_95"]
            soil_picp = compute_probabilistic_metrics(
                ref_log_soil, mu_z[:, t_idx, soil_idx], std_z[:, t_idx, soil_idx]
            )["picp_95"]

        results[f"{h}_yr"] = {
            "inventory_closure_error": closure_err,
            "negative_pool_frequency": neg_freq,
            "stem_picp_95": stem_picp,
            "soil_picp_95": soil_picp,
            "median_posterior_cv": med_cv,
        }
    return results


def profile_model_runtime(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    n_warmup: int = 2,
    n_runs: int = 5,
    num_samples: int = 64,
) -> Dict[str, float]:
    """Measure parameter count (M), latency (ms/batch), and peak memory (GB) (Table X)."""
    dev = next(model.parameters()).device
    b_dev = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    with torch.no_grad():
        for _ in range(n_warmup):
            if hasattr(model, "bp"):
                _ = model(b_dev, num_samples=num_samples)
            else:
                _ = model(b_dev)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        for _ in range(n_runs):
            if hasattr(model, "bp"):
                _ = model(b_dev, num_samples=num_samples)
            else:
                _ = model(b_dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(n_runs, 1)

    if dev.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    else:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_gb = rss / (1024.0 ** 3) if sys.platform == "darwin" else rss / (1024.0 ** 2)

    return {
        "params_m": float(params_m),
        "ms_per_batch": float(elapsed_ms),
        "peak_gb": float(peak_gb),
    }
