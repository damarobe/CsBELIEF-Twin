"""Counterfactual Digital-Twin Experiments (Section X).

Implements all 5 model-conditioned counterfactual interventions:
1. Potassium enrichment: K' = K + Delta_K holding total 137Cs constant
2. Reduced FES capacity: C_F' = 0.5 * C_F tracking redistribution among N_E, N_F, dissolved export
3. Forest-type substitution: swapping species/forest-type contexts (cedar <-> broadleaf)
4. Extreme rainfall and erosion: perturbing hydrological forcings (P, Q, erosion)
5. Surface-organic-layer removal: removing a fraction of litter/O-horizon inventory and re-running inference
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ..encoder import COVARIATE_TO_IDX, FOREST_TYPE_TO_IDX, SPECIES_TO_IDX
from ..model import CsBELIEFTwin
from ..physics import COMPARTMENT_TO_IDX, NUM_INTERNAL


def _summarize_pools(n_samples: torch.Tensor) -> Dict[str, Dict[str, float]]:
    """Compute posterior mean and 90/95% credible intervals at final time step for key compartments."""
    # n_samples: (B, T, S, 13) -> final time step (B, S, 13) -> flatten B*S
    final_s = n_samples[:, -1].detach().cpu().numpy()
    flat = final_s.reshape(-1, final_s.shape[-1])
    out: Dict[str, Dict[str, float]] = {}
    for name in ("organic", "exch", "FES", "soilwater", "root", "sapwood", "heartwood", "foliage", "stream_d", "stream_p"):
        v = flat[:, COMPARTMENT_TO_IDX[name]]
        out[name] = {
            "mean": float(np.mean(v)),
            "ci90": [float(np.quantile(v, 0.05)), float(np.quantile(v, 0.95))],
            "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))],
        }
    wood = flat[:, COMPARTMENT_TO_IDX["sapwood"]] + flat[:, COMPARTMENT_TO_IDX["heartwood"]]
    out["wood_total"] = {
        "mean": float(np.mean(wood)),
        "ci90": [float(np.quantile(wood, 0.05)), float(np.quantile(wood, 0.95))],
        "ci95": [float(np.quantile(wood, 0.025)), float(np.quantile(wood, 0.975))],
    }
    return out


def _clone_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.clone().to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def run_potassium_enrichment(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    delta_k: float = 2.0,
    num_samples: int = 256,
) -> Dict[str, object]:
    """Counterfactual 1: K' = K + delta_k holding total 137Cs inventory constant (Sec. X-A)."""
    model.eval()
    dev = next(model.parameters()).device
    b_ctrl = _clone_batch(batch, dev)
    b_cf = _clone_batch(batch, dev)
    b_cf["covariates"][..., COVARIATE_TO_IDX["k_soil"]] = (
        b_cf["covariates"][..., COVARIATE_TO_IDX["k_soil"]] + delta_k
    )

    with torch.no_grad():
        out_ctrl = model(b_ctrl, num_samples=num_samples)
        out_cf = model(b_cf, num_samples=num_samples)

    ctrl_sum = _summarize_pools(out_ctrl["n_samples"])
    cf_sum = _summarize_pools(out_cf["n_samples"])
    rel_wood = (cf_sum["wood_total"]["mean"] - ctrl_sum["wood_total"]["mean"]) / max(
        ctrl_sum["wood_total"]["mean"], 1e-12
    )
    rel_root = (cf_sum["root"]["mean"] - ctrl_sum["root"]["mean"]) / max(ctrl_sum["root"]["mean"], 1e-12)
    return {
        "scenario": "potassium_enrichment",
        "delta_k": delta_k,
        "control": ctrl_sum,
        "counterfactual": cf_sum,
        "relative_change_root": float(rel_root),
        "relative_change_wood": float(rel_wood),
    }


def run_reduced_fes_capacity(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    capacity_scale: float = 0.5,
    num_samples: int = 256,
) -> Dict[str, object]:
    """Counterfactual 2: C_F' = 0.5 * C_F tracking redistribution among N_E, N_F, dissolved export (Sec. X-B)."""
    model.eval()
    dev = next(model.parameters()).device
    b_ctrl = _clone_batch(batch, dev)

    with torch.no_grad():
        out_ctrl = model(b_ctrl, num_samples=num_samples)
        cf_base = out_ctrl["C_F"][:, 0]
        out_cf = model(b_ctrl, num_samples=num_samples, fes_capacity_override=cf_base * capacity_scale)

    ctrl_sum = _summarize_pools(out_ctrl["n_samples"])
    cf_sum = _summarize_pools(out_cf["n_samples"])
    return {
        "scenario": "reduced_fes_capacity",
        "capacity_scale": capacity_scale,
        "control": ctrl_sum,
        "counterfactual": cf_sum,
        "delta_exch_mean": cf_sum["exch"]["mean"] - ctrl_sum["exch"]["mean"],
        "delta_fes_mean": cf_sum["FES"]["mean"] - ctrl_sum["FES"]["mean"],
        "delta_stream_d_mean": cf_sum["stream_d"]["mean"] - ctrl_sum["stream_d"]["mean"],
    }


def run_forest_type_substitution(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    num_samples: int = 256,
) -> Dict[str, object]:
    """Counterfactual 3: Contrast Japanese cedar vs deciduous broadleaf holding deposition & soil fixed (Sec. X-C)."""
    model.eval()
    dev = next(model.parameters()).device
    b_cedar = _clone_batch(batch, dev)
    b_broad = _clone_batch(batch, dev)

    b_cedar["species_idx"] = torch.full_like(b_cedar["species_idx"], SPECIES_TO_IDX["cryptomeria_japonica"])
    b_cedar["forest_type_idx"] = torch.full_like(b_cedar["forest_type_idx"], FOREST_TYPE_TO_IDX["evergreen_conifer"])
    b_broad["species_idx"] = torch.full_like(b_broad["species_idx"], SPECIES_TO_IDX["quercus_serrata"])
    b_broad["forest_type_idx"] = torch.full_like(b_broad["forest_type_idx"], FOREST_TYPE_TO_IDX["deciduous_broadleaf"])

    with torch.no_grad():
        out_c = model(b_cedar, num_samples=num_samples)
        out_b = model(b_broad, num_samples=num_samples)

    c_sum = _summarize_pools(out_c["n_samples"])
    b_sum = _summarize_pools(out_b["n_samples"])
    return {
        "scenario": "forest_type_substitution",
        "cedar": c_sum,
        "broadleaf": b_sum,
        "cedar_litterfall_mean": float(out_c["F_lit_O"].mean().item()),
        "broadleaf_litterfall_mean": float(out_b["F_lit_O"].mean().item()),
        "cedar_hw_sw_ratio": c_sum["heartwood"]["mean"] / max(c_sum["sapwood"]["mean"], 1e-12),
        "broadleaf_hw_sw_ratio": b_sum["heartwood"]["mean"] / max(b_sum["sapwood"]["mean"], 1e-12),
    }


def run_extreme_rainfall_erosion(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    precip_shift: float = 2.0,
    runoff_shift: float = 2.5,
    erosion_shift: float = 3.0,
    num_samples: int = 256,
) -> Dict[str, object]:
    """Counterfactual 4: Perturb hydrological forcings and report dissolved vs particulate stream export (Sec. X-D)."""
    model.eval()
    dev = next(model.parameters()).device
    b_ctrl = _clone_batch(batch, dev)
    b_ext = _clone_batch(batch, dev)
    b_ext["covariates"][..., COVARIATE_TO_IDX["precip"]] += precip_shift
    b_ext["covariates"][..., COVARIATE_TO_IDX["runoff"]] += runoff_shift
    b_ext["covariates"][..., COVARIATE_TO_IDX["erosion"]] += erosion_shift

    with torch.no_grad():
        out_ctrl = model(b_ctrl, num_samples=num_samples)
        out_ext = model(b_ext, num_samples=num_samples)

    return {
        "scenario": "extreme_rainfall_erosion",
        "control_dissolved_flux": float(out_ctrl["F_stream_d"].mean().item()),
        "extreme_dissolved_flux": float(out_ext["F_stream_d"].mean().item()),
        "control_particulate_flux": float(out_ctrl["F_stream_p"].mean().item()),
        "extreme_particulate_flux": float(out_ext["F_stream_p"].mean().item()),
        "closure_error_extreme": float(out_ext["e_bal"].mean().item()),
    }


def run_surface_organic_removal(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    removal_fraction: float = 0.5,
    intervention_step: int = 1,
    num_samples: int = 256,
) -> Dict[str, object]:
    """Counterfactual 5: Subtract a fraction of litter/O-horizon inventory and re-run inference (Sec. X-E)."""
    model.eval()
    dev = next(model.parameters()).device
    b_ctrl = _clone_batch(batch, dev)
    B, T = b_ctrl["times_yr"].shape
    step = min(max(intervention_step, 0), T - 1)

    with torch.no_grad():
        out_ctrl = model(b_ctrl, num_samples=num_samples)
        # Compute removed atom inventory from litter + organic horizon at intervention step
        lit_org = (
            out_ctrl["n_mean"][:, step, COMPARTMENT_TO_IDX["litter"]]
            + out_ctrl["n_mean"][:, step, COMPARTMENT_TO_IDX["organic"]]
        )
        mgmt_rm = torch.zeros(B, T, dtype=lit_org.dtype, device=dev)
        mgmt_rm[:, step] = removal_fraction * lit_org
        out_cf = model(b_ctrl, num_samples=num_samples, management_removal_override=mgmt_rm)

    ctrl_sum = _summarize_pools(out_ctrl["n_samples"])
    cf_sum = _summarize_pools(out_cf["n_samples"])
    return {
        "scenario": "surface_organic_removal",
        "removal_fraction": removal_fraction,
        "intervention_step": step,
        "removed_atoms_mean": float(mgmt_rm[:, step].mean().item()),
        "control": ctrl_sum,
        "counterfactual": cf_sum,
        "relative_change_wood": (cf_sum["wood_total"]["mean"] - ctrl_sum["wood_total"]["mean"])
        / max(ctrl_sum["wood_total"]["mean"], 1e-12),
    }


def run_all_counterfactuals(
    model: CsBELIEFTwin,
    batch: Dict[str, torch.Tensor],
    num_samples: int = 256,
) -> Dict[str, Dict[str, object]]:
    """Run all five counterfactual scenarios from Section X."""
    return {
        "potassium_enrichment": run_potassium_enrichment(model, batch, num_samples=num_samples),
        "reduced_fes_capacity": run_reduced_fes_capacity(model, batch, num_samples=num_samples),
        "forest_type_substitution": run_forest_type_substitution(model, batch, num_samples=num_samples),
        "extreme_rainfall_erosion": run_extreme_rainfall_erosion(model, batch, num_samples=num_samples),
        "surface_organic_removal": run_surface_organic_removal(model, batch, num_samples=num_samples),
    }
