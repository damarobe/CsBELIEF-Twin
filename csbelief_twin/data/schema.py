"""Harmonized site-window data structures, collation, and leak-free RobustScaler (Sec. VI & VII)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..encoder import COVARIATE_NAMES


@dataclass
class ObservationRecord:
    """Single heterogeneous field/process measurement preserving exact support and metadata."""

    t_yr: float                      # Years since March 11, 2011 (exact sampling date)
    compartment_idx: int             # Index into COMPARTMENTS (0..12)
    meas_type_idx: int               # Index into MEASUREMENT_TYPES
    unit_idx: int                    # Index into UNIT_TYPES
    y_val: float                     # Log-activity/flux/depth (or linear fraction in [0,1])
    isotope_idx: int = 0             # 0: 137Cs, 1: 134Cs
    sigma_val: float = 0.0           # Reported uncertainty (log-scale or linear fraction)
    has_sigma: float = 0.0           # 1.0 if reported uncertainty is available
    is_censored: float = 0.0         # 1.0 if left-censored (< LOD), y_val holds log(LOD)
    biomass_log: float = 0.0         # log(M_dry) in kg/m^2 when available
    has_biomass: float = 0.0         # 1.0 if dry biomass is available for concentration->inventory link
    is_conditioning: float = 1.0     # 1.0 if assimilated into BP; 0.0 if held-out masked target
    is_eval_target: float = 1.0      # 1.0 if scored during loss/evaluation


@dataclass
class SiteWindow:
    """A longitudinal monitoring window for one forest stand/site."""

    site_group_id: str               # Leak-free coordinate/source site identifier
    site_idx: int                    # Integer index for site embedding
    species_idx: int                 # Dominant species index
    forest_type_idx: int             # Forest type index (conifer / broadleaf / mixed)
    init_dep_bq_m2: float            # Initial 137Cs deposition (Bq/m^2, decay-corrected to 2011-03-11)
    times_yr: np.ndarray             # Shape (T,) strictly increasing years since fallout
    covariates: np.ndarray           # Shape (T, D_u) continuous covariates matching COVARIATE_NAMES
    observations_by_step: List[List[ObservationRecord]]  # Length T list of sparse observation lists
    external_input: Optional[np.ndarray] = None          # Shape (T,) optional external atom inputs
    management_removal: Optional[np.ndarray] = None      # Shape (T,) optional management removals
    init_cs134_ratio: float = 1.0                        # Initial 134Cs/137Cs activity ratio R_0
    true_states: Optional[np.ndarray] = None             # Optional (T, 13) latent ground-truth atoms (sim)
    stable_cs_aboveground: Optional[np.ndarray] = None   # Optional (T, 3) stable 133Cs for late-phase CV


class CovariateRobustScaler:
    """Training-fold-only RobustScaler (median / IQR) for continuous covariates (Sec. VII)."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.median_: Optional[np.ndarray] = None
        self.iqr_: Optional[np.ndarray] = None

    def fit(self, windows: Sequence[SiteWindow]) -> "CovariateRobustScaler":
        all_covs = np.concatenate([w.covariates for w in windows if len(w.covariates) > 0], axis=0)
        D = all_covs.shape[1]
        med = np.zeros(D, dtype=np.float64)
        scale = np.ones(D, dtype=np.float64)
        for j in range(D):
            col = all_covs[:, j]
            finite = col[np.isfinite(col)]
            if len(finite) == 0:
                med[j] = 0.0
                scale[j] = 1.0
            else:
                med[j] = float(np.median(finite))
                iqr = float(np.percentile(finite, 75) - np.percentile(finite, 25))
                std = float(np.std(finite))
                scale[j] = iqr if iqr > self.eps else (std if std > self.eps else 1.0)
        self.median_ = med
        self.iqr_ = scale
        return self

    def transform_windows(self, windows: Sequence[SiteWindow]) -> List[SiteWindow]:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("CovariateRobustScaler must be fitted on training fold before transform.")
        out: List[SiteWindow] = []
        for w in windows:
            cov = np.where(np.isfinite(w.covariates), w.covariates, self.median_[None, :])
            scaled = np.clip((cov - self.median_[None, :]) / self.iqr_[None, :], -8.0, 8.0)
            scaled = np.where(np.isfinite(scaled), scaled, 0.0).astype(np.float32)
            out.append(
                SiteWindow(
                    site_group_id=w.site_group_id,
                    site_idx=w.site_idx,
                    species_idx=w.species_idx,
                    forest_type_idx=w.forest_type_idx,
                    init_dep_bq_m2=w.init_dep_bq_m2,
                    times_yr=w.times_yr.copy(),
                    covariates=scaled,
                    observations_by_step=[list(step) for step in w.observations_by_step],
                    external_input=w.external_input.copy() if w.external_input is not None else None,
                    management_removal=w.management_removal.copy() if w.management_removal is not None else None,
                    init_cs134_ratio=w.init_cs134_ratio,
                    true_states=w.true_states.copy() if w.true_states is not None else None,
                    stable_cs_aboveground=(
                        w.stable_cs_aboveground.copy() if w.stable_cs_aboveground is not None else None
                    ),
                )
            )
        return out


class ForestSiteDataset(Dataset):
    """PyTorch Dataset of harmonized SiteWindow objects."""

    def __init__(self, windows: Sequence[SiteWindow]) -> None:
        self.windows = list(windows)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> SiteWindow:
        return self.windows[idx]


class LengthGroupedBatchSampler:
    """Batch sampler grouping site windows of similar temporal length T to eliminate padding waste.

    Preserves exact minibatch stochasticity by shuffling within length strata and shuffling batch order.
    """

    def __init__(self, windows: Sequence[SiteWindow], batch_size: int = 64, shuffle: bool = True, seed: int = 11) -> None:
        self.lengths = [len(w.times_yr) for w in windows]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        # Sort by temporal length with tiny random tie-breaking jitter when shuffling
        if self.shuffle:
            order = sorted(range(len(self.lengths)), key=lambda i: (self.lengths[i], float(rng.random())))
        else:
            order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i])
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        if self.shuffle:
            rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def collate_site_windows(windows: Sequence[SiteWindow]) -> Dict[str, torch.Tensor]:
    """Collate variable-length asynchronous site windows into padded batch tensors without imputation."""
    B = len(windows)
    max_T = max(len(w.times_yr) for w in windows)
    max_M = max(
        (len(step_obs) for w in windows for step_obs in w.observations_by_step),
        default=0,
    )
    D_u = windows[0].covariates.shape[-1] if B > 0 else len(COVARIATE_NAMES)

    init_dep = torch.zeros(B, dtype=torch.float32)
    site_idx = torch.zeros(B, dtype=torch.long)
    species_idx = torch.zeros(B, dtype=torch.long)
    forest_type_idx = torch.zeros(B, dtype=torch.long)
    init_cs134_ratio = torch.ones(B, dtype=torch.float32)

    times_yr = torch.zeros(B, max_T, dtype=torch.float32)
    covariates = torch.zeros(B, max_T, D_u, dtype=torch.float32)
    ext_input = torch.zeros(B, max_T, dtype=torch.float32)
    mgmt_rm = torch.zeros(B, max_T, dtype=torch.float32)

    obs_y = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_comp = torch.zeros(B, max_T, max_M, dtype=torch.long)
    obs_meas_type = torch.zeros(B, max_T, max_M, dtype=torch.long)
    obs_unit = torch.zeros(B, max_T, max_M, dtype=torch.long)
    obs_isotope = torch.zeros(B, max_T, max_M, dtype=torch.long)
    obs_sigma = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_has_sigma = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_is_censored = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_biomass_log = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_has_biomass = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_mask = torch.zeros(B, max_T, max_M, dtype=torch.float32)
    obs_eval_mask = torch.zeros(B, max_T, max_M, dtype=torch.float32)

    has_true_states = all(w.true_states is not None for w in windows)
    true_states = torch.zeros(B, max_T, 13, dtype=torch.float32) if has_true_states else None
    has_stable = all(w.stable_cs_aboveground is not None for w in windows)
    stable_cs = torch.zeros(B, max_T, 3, dtype=torch.float32) if has_stable else None

    for b, w in enumerate(windows):
        T_w = len(w.times_yr)
        init_dep[b] = float(w.init_dep_bq_m2)
        site_idx[b] = int(w.site_idx)
        species_idx[b] = int(w.species_idx)
        forest_type_idx[b] = int(w.forest_type_idx)
        init_cs134_ratio[b] = float(w.init_cs134_ratio)

        times_yr[b, :T_w] = torch.as_tensor(w.times_yr, dtype=torch.float32)
        if T_w < max_T:
            # Pad trailing times monotonically so dt remains positive and masked
            last_t = float(w.times_yr[-1])
            for tp in range(T_w, max_T):
                times_yr[b, tp] = last_t + float(tp - T_w + 1) * 0.5
        covariates[b, :T_w] = torch.as_tensor(w.covariates, dtype=torch.float32)
        if T_w < max_T:
            covariates[b, T_w:] = covariates[b, T_w - 1 : T_w]

        if w.external_input is not None:
            ext_input[b, :T_w] = torch.as_tensor(w.external_input, dtype=torch.float32)
        if w.management_removal is not None:
            mgmt_rm[b, :T_w] = torch.as_tensor(w.management_removal, dtype=torch.float32)
        if true_states is not None and w.true_states is not None:
            true_states[b, :T_w] = torch.as_tensor(w.true_states, dtype=torch.float32)
        if stable_cs is not None and w.stable_cs_aboveground is not None:
            stable_cs[b, :T_w] = torch.as_tensor(w.stable_cs_aboveground, dtype=torch.float32)

        for t in range(T_w):
            for m, rec in enumerate(w.observations_by_step[t]):
                obs_y[b, t, m] = float(rec.y_val)
                obs_comp[b, t, m] = int(rec.compartment_idx)
                obs_meas_type[b, t, m] = int(rec.meas_type_idx)
                obs_unit[b, t, m] = int(rec.unit_idx)
                obs_isotope[b, t, m] = int(rec.isotope_idx)
                obs_sigma[b, t, m] = float(rec.sigma_val)
                obs_has_sigma[b, t, m] = float(rec.has_sigma)
                obs_is_censored[b, t, m] = float(rec.is_censored)
                obs_biomass_log[b, t, m] = float(rec.biomass_log)
                obs_has_biomass[b, t, m] = float(rec.has_biomass)
                obs_mask[b, t, m] = float(rec.is_conditioning)
                obs_eval_mask[b, t, m] = float(rec.is_eval_target)

    batch: Dict[str, torch.Tensor] = {
        "init_dep_bq_m2": init_dep,
        "site_idx": site_idx,
        "species_idx": species_idx,
        "forest_type_idx": forest_type_idx,
        "init_cs134_ratio": init_cs134_ratio,
        "times_yr": times_yr,
        "covariates": covariates,
        "external_input": ext_input,
        "management_removal": mgmt_rm,
        "obs_y": obs_y,
        "obs_comp": obs_comp,
        "obs_meas_type": obs_meas_type,
        "obs_unit": obs_unit,
        "obs_isotope": obs_isotope,
        "obs_sigma": obs_sigma,
        "obs_has_sigma": obs_has_sigma,
        "obs_is_censored": obs_is_censored,
        "obs_biomass_log": obs_biomass_log,
        "obs_has_biomass": obs_has_biomass,
        "obs_mask": obs_mask,
        "obs_eval_mask": obs_eval_mask,
    }
    if true_states is not None:
        batch["true_states"] = true_states
    if stable_cs is not None:
        batch["stable_cs_aboveground"] = stable_cs
    return batch
