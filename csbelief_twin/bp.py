"""Neural Gaussian Belief Propagation (BP) Engine (Section IV, Eq. 16-21 & Algorithm 1).

Implements:
- Natural parameter representation (eta, Lambda) in log-inventory space z_i = log(N_i + eps).
- Analytic messages for hard/linear factors (exact decay, prior, direct inventory observation).
- Sigma-point (Unscented) moment propagation for nonlinear semi-mechanistic ecological factors,
  producing physics-derived natural parameters (eta_hat^phys, Lambda_hat^phys).
- Two-layer 128-128 MLP neural residual potentials R_{f,theta}(mu_{N(f)}, sigma_{N(f)}, e_f, u_t)
  predicting (Delta_eta, Delta_l) with Lambda_hat = Lambda_hat^phys + softplus(Delta_l).
- Damped loopy BP updates (Eq. 19) with rho = 0.35.
- Posterior sampling & covariance-weighted conservation projection Pi_cons after every BP sweep.
- Belief-convergence diagnostic D^(k) (Eq. 21) and >1% projection correction tracking.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CsBELIEFConfig
from .factors import (
    FACTOR_TOPOLOGY,
    ObservationFactorModel,
    SemiMechanisticEcologicalModel,
)
from .physics import (
    NUM_COMPARTMENTS,
    NUM_INTERNAL,
    apply_exact_decay_log_beliefs,
    project_conservation_manifold,
)


def moments_to_natural(
    mu: torch.Tensor,
    var: torch.Tensor,
    min_prec: float = 1e-4,
    max_prec: float = 1e4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert Gaussian moments (mu, var) to natural parameters (eta, Lambda)."""
    lam = (1.0 / var.clamp(min=1.0 / max_prec)).clamp(min=min_prec, max=max_prec)
    eta = lam * mu
    return eta, lam


def natural_to_moments(
    eta: torch.Tensor,
    lam: torch.Tensor,
    min_prec: float = 1e-4,
    max_prec: float = 1e4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert natural parameters (eta, Lambda) to Gaussian moments (mu, var)."""
    lam_c = lam.clamp(min=min_prec, max=max_prec)
    var = 1.0 / lam_c
    mu = eta * var
    return mu, var


class NeuralFactorResidual(nn.Module):
    """Two-layer 128-128 MLP residual potential R_{f,theta} for a typed factor (Eq. 17-18).

    Input: [mu_{N(f)}, sigma_{N(f)}, e_f, u_t]
    Output: (Delta_eta, Delta_l) for each variable in N(f).
    Zero-initialized output head ensures poorly observed sites fall back to pure physics.
    """

    def __init__(self, num_vars: int, config: CsBELIEFConfig) -> None:
        super().__init__()
        self.num_vars = num_vars
        in_dim = 2 * num_vars + config.embedding_dim + config.num_covariates
        hid = config.residual_hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hid, 2 * num_vars),
        )
        # Centered at zero so residual defaults to 0 before data adaptation (Sec. IV)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Precision residual bias offset so initial softplus(Delta_l) is tiny (~0.01)
        self.prec_offset = -4.5

    def forward(
        self,
        mu_vars: torch.Tensor,
        sigma_vars: torch.Tensor,
        e_f: torch.Tensor,
        u_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (delta_eta, delta_prec) each of shape (B, num_vars)."""
        x = torch.cat([mu_vars, sigma_vars, e_f, u_t], dim=-1)
        out = self.net(x)
        delta_eta, delta_l = torch.chunk(out, 2, dim=-1)
        delta_prec = F.softplus(delta_l + self.prec_offset)
        return delta_eta, delta_prec


class NeuralGaussianBP(nn.Module):
    """Damped Neural Gaussian Belief Propagation over the typed forest radiocesium factor graph."""

    def __init__(
        self,
        config: CsBELIEFConfig,
        eco_model: SemiMechanisticEcologicalModel,
        obs_model: ObservationFactorModel,
    ) -> None:
        super().__init__()
        self.config = config
        self.eco_model = eco_model
        self.obs_model = obs_model
        self.factor_names: Tuple[str, ...] = tuple(FACTOR_TOPOLOGY.keys())

        # Per-factor residual networks R_{f,theta} (Eq. 17)
        self.residuals = nn.ModuleDict(
            {
                name: NeuralFactorResidual(len(var_indices), config)
                for name, var_indices in FACTOR_TOPOLOGY.items()
            }
        )

        # Observation-to-variable message adapter (for indirect/nonlinear measurements like
        # tissue concentration without biomass, exchangeable fraction, fluxes, soil profiles)
        self.obs_msg_net = nn.Sequential(
            nn.Linear(config.embedding_dim + 2, config.residual_hidden_dim),
            nn.GELU(),
            nn.Linear(config.residual_hidden_dim, 2),
        )
        # Pre-register topology degree and per-factor index buffers
        var_deg = torch.zeros(NUM_COMPARTMENTS, dtype=torch.float32)
        for fname, idxs in FACTOR_TOPOLOGY.items():
            self.register_buffer(f"_idx_{fname}", torch.tensor(idxs, dtype=torch.long), persistent=False)
            for idx in idxs:
                var_deg[idx] += 1.0
        self.register_buffer("_var_degree", var_deg.clamp(min=1.0), persistent=False)
        nn.init.zeros_(self.obs_msg_net[-1].weight)
        with torch.no_grad():
            self.obs_msg_net[-1].bias.copy_(torch.tensor([0.0, -2.5]))

        # Learned process noise scale per compartment in log-inventory space
        self.process_log_sigma = nn.Parameter(torch.full((NUM_COMPARTMENTS,), -1.2))

    def residual_l2_penalty(self) -> torch.Tensor:
        """Compute sum_f ||R_{f,theta}||_2^2 for the regularization term in Eq. (20)."""
        total = torch.tensor(0.0, device=self.process_log_sigma.device)
        for mod in self.residuals.values():
            for p in mod.parameters():
                total = total + torch.sum(p * p)
        return total

    def _sigma_point_transition(
        self,
        mu_z: torch.Tensor,
        var_z: torch.Tensor,
        covariates: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        site_idx: torch.Tensor,
        dt_yr: torch.Tensor,
        t_yr: torch.Tensor,
        external_input: Optional[torch.Tensor] = None,
        management_removal: Optional[torch.Tensor] = None,
        fes_capacity_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Unscented / sigma-point moment propagation through the nonlinear ecological model.

        Generates 2*C + 1 deterministic sigma points around (mu_z, diag(var_z)),
        propagates them through the semi-mechanistic ecological transfer equations,
        and recovers physics-derived next-step log-inventory moments (mu_phys, var_phys).
        """
        B, C = mu_z.shape
        eps = self.config.log_eps
        alpha = self.config.sigma_point_alpha
        kappa = self.config.sigma_point_kappa
        beta = self.config.sigma_point_beta

        lam_ut = alpha * alpha * (C + kappa) - C
        gamma = math.sqrt(max(C + lam_ut, 1e-3))

        std_z = torch.sqrt(var_z.clamp(min=1e-6, max=25.0))  # (B, C)

        # Build (B, 2C+1, C) sigma points
        eye = torch.eye(C, dtype=mu_z.dtype, device=mu_z.device).unsqueeze(0)  # (1, C, C)
        offsets = gamma * std_z.unsqueeze(1) * eye  # (B, C, C)
        sp_pos = mu_z.unsqueeze(1) + offsets
        sp_neg = mu_z.unsqueeze(1) - offsets
        sigma_pts_z = torch.cat([mu_z.unsqueeze(1), sp_pos, sp_neg], dim=1)  # (B, 2C+1, C)

        # Convert sigma points from log-inventory space to atom space
        sigma_pts_n = torch.clamp(torch.exp(sigma_pts_z.clamp(-28.0, 24.0)) - eps, min=0.0)

        num_sp = 2 * C + 1
        cov_exp = covariates.unsqueeze(1).expand(B, num_sp, -1)
        sp_exp = species_idx.unsqueeze(1).expand(B, num_sp)
        ft_exp = forest_type_idx.unsqueeze(1).expand(B, num_sp)
        site_exp = site_idx.unsqueeze(1).expand(B, num_sp)
        dt_exp = dt_yr.unsqueeze(1).expand(B, num_sp)
        t_exp = t_yr.unsqueeze(1).expand(B, num_sp)
        in_exp = external_input.unsqueeze(1).expand(B, num_sp) if external_input is not None else None
        rm_exp = management_removal.unsqueeze(1).expand(B, num_sp) if management_removal is not None else None
        cf_exp = (
            fes_capacity_override.unsqueeze(1).expand(B, num_sp)
            if fes_capacity_override is not None
            else None
        )

        n_next_sp, aux_sp = self.eco_model(
            sigma_pts_n,
            cov_exp,
            sp_exp,
            ft_exp,
            site_exp,
            dt_exp,
            t_exp,
            external_input=in_exp,
            management_removal=rm_exp,
            fes_capacity_override=cf_exp,
        )
        z_next_sp = torch.log(n_next_sp.clamp(min=0.0) + eps)  # (B, 2C+1, C)

        # Unscented weights
        w_m0 = lam_ut / (C + lam_ut)
        w_c0 = w_m0 + (1.0 - alpha * alpha + beta)
        w_i = 0.5 / (C + lam_ut)

        w_m = torch.full((num_sp,), w_i, dtype=mu_z.dtype, device=mu_z.device)
        w_m[0] = w_m0
        w_c = torch.full((num_sp,), w_i, dtype=mu_z.dtype, device=mu_z.device)
        w_c[0] = w_c0

        mu_next = torch.einsum("s,bsc->bc", w_m, z_next_sp)
        diff = z_next_sp - mu_next.unsqueeze(1)
        # Ensure positive variance even if w_c0 < 0 by adding learned process noise floor
        var_ut = torch.einsum("s,bsc->bc", w_c, diff * diff)
        proc_var = (F.softplus(self.process_log_sigma) + 0.05) ** 2
        var_next = var_ut.clamp(min=1e-4) + proc_var.unsqueeze(0)

        # Extract center sigma-point auxiliary diagnostics (index 0)
        aux_center = {k: v[:, 0] for k, v in aux_sp.items()}
        return mu_next, var_next, aux_center

    def _compute_observation_messages(
        self,
        mu_z: torch.Tensor,
        var_z: torch.Tensor,
        obs_batch: Optional[Dict[str, torch.Tensor]],
        obs_embeddings: Optional[torch.Tensor],
        dt_yr: torch.Tensor,
        t_yr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute local observation-to-variable Gaussian messages (eta_obs, lam_obs) of shape (B, C).

        Missing observations simply contribute (0, 0) messages (no global imputation).
        For direct areal inventory observations, uses exact analytic log-space Gaussian precision.
        For indirect / nonlinear observations (e.g. concentration, exchangeable fraction, flux,
        soil profiles), combines evidence embedding with local belief discrepancy to emit a
        calibrated natural-parameter message on the directly linked compartment(s).
        """
        B, C = mu_z.shape
        eta_obs = torch.zeros_like(mu_z)
        lam_obs = torch.zeros_like(mu_z)

        if obs_batch is None or obs_embeddings is None or obs_batch["mask"].shape[1] == 0:
            return eta_obs, lam_obs

        # obs_batch tensors have shape (B, M) where M is max observations at this time step
        mask = obs_batch["mask"].to(mu_z.dtype)  # (B, M)
        if mask.sum() == 0:
            return eta_obs, lam_obs

        y_obs = obs_batch["y_val"]                    # (B, M)
        comp_idx = obs_batch["compartment_idx"]       # (B, M)
        meas_idx = obs_batch["meas_type_idx"]         # (B, M)
        iso_idx = obs_batch["isotope_idx"]            # (B, M)
        rep_sigma = obs_batch["sigma_val"]            # (B, M)
        has_sigma = obs_batch["has_sigma"]            # (B, M)
        is_censored = obs_batch["is_censored"]        # (B, M)
        bio_log = obs_batch["biomass_log"]            # (B, M)
        has_bio = obs_batch["has_biomass"]            # (B, M)

        M = y_obs.shape[1]
        sigma_y = self.obs_model.get_observation_sigma(meas_idx, rep_sigma, has_sigma)  # (B, M)

        # Analytic log-inventory target for direct areal inventory or biomass-supported concentration
        from .encoder import MEASUREMENT_TYPE_TO_IDX
        from .physics import ATOM_SCALE, decay_constant_sec

        lam_137 = decay_constant_sec(137) * ATOM_SCALE
        lam_134 = decay_constant_sec(134) * ATOM_SCALE
        lam_eff = torch.where(iso_idx == 1, torch.full_like(y_obs, lam_134), torch.full_like(y_obs, lam_137))

        is_inv = meas_idx == MEASUREMENT_TYPE_TO_IDX["areal_inventory"]
        is_conc_any = (meas_idx == MEASUREMENT_TYPE_TO_IDX["tissue_concentration"]) | (
            meas_idx == MEASUREMENT_TYPE_TO_IDX["fungal_conc"]
        )
        is_conc_bio = is_conc_any & (has_bio > 0.5)
        is_conc_nobio = is_conc_any & (has_bio <= 0.5)
        is_direct = (is_inv | is_conc_bio | is_conc_nobio) & (is_censored < 0.5)

        c_clamped = comp_idx.clamp(0, C - 1)
        # z_target = log(N) = log(A) - log(lam_eff) (+ log(M_dry) or inverted learned support factor)
        log_lam = torch.log(torch.clamp(lam_eff, min=1e-30))
        z_target_inv = y_obs - log_lam
        z_target_conc_bio = z_target_inv + bio_log
        comp_bias = self.obs_model.conc_scale_per_comp[c_clamped]
        comp_slope = self.obs_model.conc_slope_per_comp[c_clamped].clamp(min=0.35)
        z_target_conc_nobio = (y_obs - comp_bias) / comp_slope - log_lam

        z_target_direct = torch.where(
            is_conc_bio,
            z_target_conc_bio,
            torch.where(is_conc_nobio, z_target_conc_nobio, z_target_inv),
        ).clamp(-26.0, 24.0)
        # Standalone concentration without biomass carries higher uncertainty than direct inventory
        eff_sig = torch.where(is_conc_nobio, torch.sqrt(sigma_y * sigma_y + 0.5), sigma_y)
        prec_direct = (1.0 / (eff_sig * eff_sig)).clamp(min=0.05, max=20.0)
        eta_direct = prec_direct * z_target_direct

        # Indirect / censored observations (exchangeable_frac, o_layer_frac, migration_center, fluxes, <LOD)
        mu_c = torch.gather(mu_z, dim=1, index=c_clamped)
        std_c = torch.sqrt(torch.gather(var_z, dim=1, index=c_clamped).clamp(min=1e-6))
        obs_msg_in = torch.cat([obs_embeddings, mu_c.unsqueeze(-1), std_c.unsqueeze(-1)], dim=-1)
        msg_raw = self.obs_msg_net(obs_msg_in)  # (B, M, 2)
        prec_indirect = F.softplus(msg_raw[..., 1]).clamp(max=8.0)
        eta_indirect = prec_indirect * (mu_c + torch.tanh(msg_raw[..., 0]) * 2.0)

        msg_eta = torch.where(is_direct, eta_direct, eta_indirect) * mask
        msg_lam = torch.where(is_direct, prec_direct, prec_indirect) * mask

        # Scatter-add messages into target variable nodes
        eta_obs.scatter_add_(dim=1, index=c_clamped, src=msg_eta)
        lam_obs.scatter_add_(dim=1, index=c_clamped, src=msg_lam)
        return eta_obs, lam_obs

    def forward_step(
        self,
        mu_prev_z: torch.Tensor,
        var_prev_z: torch.Tensor,
        covariates: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        site_idx: torch.Tensor,
        dt_yr: torch.Tensor,
        t_yr: torch.Tensor,
        obs_batch: Optional[Dict[str, torch.Tensor]] = None,
        obs_embeddings: Optional[torch.Tensor] = None,
        external_input: Optional[torch.Tensor] = None,
        management_removal: Optional[torch.Tensor] = None,
        fes_capacity_override: Optional[torch.Tensor] = None,
        isotope: int = 137,
        num_samples: int = 64,
        bp_iters: Optional[int] = None,
        check_convergence: bool = False,
        prev_total_internal: Optional[torch.Tensor] = None,
        is_initial_step: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run one dynamic interval t -> t+1 of Algorithm 1.

        1. Apply exact radioactive decay (Eq. 4/6) unless ablated.
        2. Run K_BP damped neural Gaussian BP sweeps with sigma-point propagation,
           neural residual potentials, and conservation projection Pi_cons.
        3. Return posterior moments, projected posterior samples, fluxes, and BP diagnostics.
        """
        B, C = mu_prev_z.shape
        eps = self.config.log_eps
        rho = self.config.bp_damping
        k_max = bp_iters if bp_iters is not None else self.config.bp_iterations

        # ---- Step 1: Hard radioactive decay (Eq. 4 / Eq. 6) ----
        _, prec_prev_z = moments_to_natural(
            mu_prev_z, var_prev_z, self.config.min_precision, self.config.max_precision
        )
        if self.config.ablation.use_exact_decay:
            mu_dec_z, prec_dec_z = apply_exact_decay_log_beliefs(
                mu_prev_z, prec_prev_z, dt_yr, isotope=isotope, eps=eps
            )
        else:
            # Ablation: learned temporal attenuation rate instead of exact nuclear constant
            lam_learned = F.softplus(self.eco_model.learned_decay_rate_raw)
            mu_dec_z = mu_prev_z - lam_learned * dt_yr.unsqueeze(-1)
            prec_dec_z = prec_prev_z

        var_dec_z = 1.0 / prec_dec_z.clamp(min=self.config.min_precision)

        # Exact post-decay internal ecosystem atom inventory target (Eq. 4 & Eq. 7)
        if prev_total_internal is not None:
            if self.config.ablation.use_exact_decay:
                from .physics import apply_exact_decay as _apply_exact_decay
                total_decayed_internal = _apply_exact_decay(prev_total_internal, dt_yr, isotope=isotope)
            else:
                lam_learned = F.softplus(self.eco_model.learned_decay_rate_raw)
                total_decayed_internal = prev_total_internal * torch.exp(-lam_learned * dt_yr)
        else:
            n_dec_mean = torch.clamp(torch.exp(mu_dec_z.clamp(-28.0, 24.0)) - eps, min=0.0)
            total_decayed_internal = n_dec_mean[..., :NUM_INTERNAL].sum(dim=-1)  # (B,)
        i_t = external_input if external_input is not None else torch.zeros_like(total_decayed_internal)
        o_mgmt = management_removal if management_removal is not None else torch.zeros_like(total_decayed_internal)

        # Aggregate site-level evidence context embedding e_f for this interval (mean over present obs)
        if obs_embeddings is not None and obs_batch is not None and obs_batch["mask"].shape[1] > 0:
            m = obs_batch["mask"].to(mu_prev_z.dtype).unsqueeze(-1)  # (B, M, 1)
            e_site = (obs_embeddings * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # (B, E)
        else:
            e_site = torch.zeros(B, self.config.embedding_dim, dtype=mu_prev_z.dtype, device=mu_prev_z.device)

        # ---- Step 2: Physics-derived sigma-point prediction (base mechanistic message) ----
        mu_phys_z, var_phys_z, aux_phys = self._sigma_point_transition(
            mu_dec_z,
            var_dec_z,
            covariates,
            species_idx,
            forest_type_idx,
            site_idx,
            dt_yr,
            t_yr,
            external_input=external_input,
            management_removal=management_removal,
            fes_capacity_override=fes_capacity_override,
        )
        eta_phys, lam_phys = moments_to_natural(
            mu_phys_z, var_phys_z, self.config.min_precision, self.config.max_precision
        )

        # Initialize factor-to-variable messages (distributed equally across incident factors per variable)
        var_degree = self._var_degree.to(dtype=mu_prev_z.dtype)
        eta_phys_div = eta_phys / var_degree.unsqueeze(0)
        lam_phys_div = lam_phys / var_degree.unsqueeze(0)

        msg_eta: Dict[str, torch.Tensor] = {}
        msg_lam: Dict[str, torch.Tensor] = {}
        for fname in self.factor_names:
            idx_t = getattr(self, f"_idx_{fname}")
            msg_eta[fname] = eta_phys_div[:, idx_t]
            msg_lam[fname] = lam_phys_div[:, idx_t]

        # Current variable beliefs initialized to physics prediction
        mu_curr = mu_phys_z
        var_curr = var_phys_z

        # Track convergence diagnostics (Eq. 21)
        converged = torch.zeros(B, dtype=torch.bool, device=mu_prev_z.device)
        iters_to_tol = torch.full((B,), float(k_max), dtype=mu_prev_z.dtype, device=mu_prev_z.device)
        proj_changed_gt_1pct = torch.zeros(B, dtype=mu_prev_z.dtype, device=mu_prev_z.device)
        last_d_k = torch.zeros(B, dtype=mu_prev_z.dtype, device=mu_prev_z.device)

        # Factor consistency loss accumulator (L_fac in Eq. 20)
        fac_consistency_loss = torch.tensor(0.0, dtype=mu_prev_z.dtype, device=mu_prev_z.device)
        total_edges = sum(len(v) for v in FACTOR_TOPOLOGY.values())

        # ---- Step 3: K_BP sweeps of damped neural Gaussian belief propagation ----
        for k in range(k_max):
            # Observation messages conditioned on current beliefs
            eta_obs, lam_obs = self._compute_observation_messages(
                mu_curr, var_curr, obs_batch, obs_embeddings, dt_yr, t_yr
            )

            # Accumulate updated messages per factor using non-inplace index_add
            total_eta = eta_obs
            total_lam = lam_obs
            d_k_num = torch.zeros(B, dtype=mu_prev_z.dtype, device=mu_prev_z.device)

            for fname in self.factor_names:
                idx_t = getattr(self, f"_idx_{fname}")
                old_eta = msg_eta[fname]
                old_lam = msg_lam[fname]
                old_mu, old_var = natural_to_moments(
                    old_eta, old_lam, self.config.min_precision, self.config.max_precision
                )

                # Physics base message share for this factor
                phys_eta_f = eta_phys_div[:, idx_t]
                phys_lam_f = lam_phys_div[:, idx_t]

                # Cavity belief moments for neural residual input
                var_belief_mu = mu_curr[:, idx_t]
                var_belief_std = torch.sqrt(var_curr[:, idx_t].clamp(min=1e-6))

                if self.config.ablation.use_neural_residuals:
                    d_eta, d_prec = self.residuals[fname](var_belief_mu, var_belief_std, e_site, covariates)
                    hat_eta = phys_eta_f + d_eta
                    hat_lam = (phys_lam_f + d_prec).clamp(
                        min=self.config.min_precision, max=self.config.max_precision
                    )
                else:
                    hat_eta = phys_eta_f
                    hat_lam = phys_lam_f

                # Damped update (Eq. 19)
                new_eta = (1.0 - rho) * old_eta + rho * hat_eta
                new_lam = ((1.0 - rho) * old_lam + rho * hat_lam).clamp(
                    min=self.config.min_precision, max=self.config.max_precision
                )

                # Normalized message change D^(k) (Eq. 21)
                new_mu, _ = natural_to_moments(
                    new_eta, new_lam, self.config.min_precision, self.config.max_precision
                )
                old_std = torch.sqrt(old_var.clamp(min=1e-6))
                d_k_num = d_k_num + (torch.abs(new_mu - old_mu) / (old_std + 1e-6)).sum(dim=-1)

                msg_eta[fname] = new_eta
                msg_lam[fname] = new_lam

                total_eta = total_eta.index_add(1, idx_t, new_eta)
                total_lam = total_lam.index_add(1, idx_t, new_lam)

            num_edges = total_edges
            # Update variable beliefs from sum of incoming natural parameters
            mu_unproj, var_unproj = natural_to_moments(
                total_eta, total_lam, self.config.min_precision, self.config.max_precision
            )

            # Factor consistency residual: discrepancy between physics-derived message and updated belief
            if k == k_max - 1:
                fac_consistency_loss = torch.mean(
                    ((mu_unproj - mu_phys_z) ** 2) / (var_phys_z.detach() + 0.1)
                )

            # Posterior sample projection onto exact conservation manifold (Eq. 7 & 8)
            if self.config.ablation.use_conservation_projection:
                # Recompute expected export O_t from updated stream pools
                n_stream_d = torch.clamp(
                    torch.exp(mu_unproj[:, NUM_INTERNAL].clamp(-28.0, 24.0)) - eps, min=0.0
                )
                n_stream_p = torch.clamp(
                    torch.exp(mu_unproj[:, NUM_INTERNAL + 1].clamp(-28.0, 24.0)) - eps, min=0.0
                )
                # At t=0 (initial state assimilation), infer the site's posterior total inventory
                # by combining the deposition prior with conditioning site observations;
                # for all subsequent transitions t>=1, lock strictly to exact decayed previous inventory.
                if is_initial_step and (lam_obs.sum(dim=-1) > 0).any():
                    n_unproj_tot = torch.clamp(
                        torch.exp(mu_unproj[:, :NUM_INTERNAL].clamp(-28.0, 24.0)) - eps, min=0.0
                    ).sum(dim=-1)
                    has_ev = (lam_obs.sum(dim=-1) > 0).to(mu_unproj.dtype)
                    # Log-space posterior blend between MEXT prior total and observation-updated total
                    log_prior_tot = torch.log(total_decayed_internal.clamp(min=eps))
                    log_obs_tot = torch.log(n_unproj_tot.clamp(min=eps))
                    eff_decayed_total = torch.exp(
                        (1.0 - 0.8 * has_ev) * log_prior_tot + (0.8 * has_ev) * log_obs_tot
                    )
                else:
                    eff_decayed_total = total_decayed_internal

                o_total = (n_stream_d + n_stream_p + o_mgmt).clamp(max=0.95 * (eff_decayed_total + i_t))
                b_target = torch.clamp(eff_decayed_total + i_t - o_total, min=eps)

                # Draw posterior samples for internal pools and project
                n_sweep_samples = min(num_samples, 16) if k < k_max - 1 else min(num_samples, 64)
                z_eps = torch.randn(
                    B, n_sweep_samples, NUM_INTERNAL, dtype=mu_unproj.dtype, device=mu_unproj.device
                )
                z_int_samples = (
                    mu_unproj[:, :NUM_INTERNAL].unsqueeze(1)
                    + torch.sqrt(var_unproj[:, :NUM_INTERNAL].clamp(min=1e-6)).unsqueeze(1) * z_eps
                )
                n_int_samples = torch.clamp(torch.exp(z_int_samples.clamp(-28.0, 24.0)) - eps, min=0.0)
                n_int_unproj_mean = n_int_samples.mean(dim=1)

                cov_sweep = (n_int_samples * n_int_samples) * var_unproj[:, :NUM_INTERNAL].unsqueeze(1).clamp(min=1e-4)
                n_int_proj = project_conservation_manifold(
                    n_int_samples,
                    b_target.unsqueeze(1).expand(B, n_sweep_samples),
                    covariance=cov_sweep,
                    eps=eps,
                )
                n_int_proj_mean = n_int_proj.mean(dim=1)

                # Track whether conservation projection altered any posterior mean by > 1%
                rel_shift = torch.abs(n_int_proj_mean - n_int_unproj_mean) / (n_int_unproj_mean + 1e-6)
                if k == k_max - 1:
                    proj_changed_gt_1pct = (rel_shift.max(dim=-1).values > 0.01).to(mu_prev_z.dtype)

                # Refit log-space moments from projected samples (guard tiny numerical floor for log-refit)
                log_floor = (b_target.unsqueeze(1).unsqueeze(-1) * 1e-7).clamp(min=eps)
                z_int_proj = torch.log(torch.maximum(n_int_proj, log_floor))
                mu_int_proj = z_int_proj.mean(dim=1)
                var_int_proj = z_int_proj.var(dim=1, unbiased=False).clamp(min=1e-4, max=9.0)

                mu_curr = torch.cat([mu_int_proj, mu_unproj[:, NUM_INTERNAL:]], dim=-1)
                var_curr = torch.cat([var_int_proj, var_unproj[:, NUM_INTERNAL:]], dim=-1)
                final_decayed_anchor = eff_decayed_total
            else:
                mu_curr = mu_unproj
                var_curr = var_unproj
                n_int_proj = None
                final_decayed_anchor = total_decayed_internal
                o_total = aux_phys["F_stream"] + o_mgmt
                b_target = torch.clamp(total_decayed_internal + i_t - o_total, min=eps)

            # Convergence check (Eq. 21)
            d_k = d_k_num / max(num_edges, 1)
            last_d_k = d_k
            newly_conv = (~converged) & (d_k < self.config.bp_convergence_tol)
            iters_to_tol = torch.where(newly_conv, torch.full_like(iters_to_tol, float(k + 1)), iters_to_tol)
            converged = converged | newly_conv
            if check_convergence and converged.all():
                break

        # ---- Step 4: Final posterior sample decoding (512 val / 2048 test) ----
        z_eps_final = torch.randn(B, num_samples, C, dtype=mu_curr.dtype, device=mu_curr.device)
        z_samples = mu_curr.unsqueeze(1) + torch.sqrt(var_curr.clamp(min=1e-6)).unsqueeze(1) * z_eps_final
        n_samples = torch.clamp(torch.exp(z_samples.clamp(-28.0, 24.0)) - eps, min=0.0)

        if self.config.ablation.use_conservation_projection:
            # Project final decoded samples onto exact Eq. (7) conservation manifold
            stream_export_samples = n_samples[:, :, NUM_INTERNAL] + n_samples[:, :, NUM_INTERNAL + 1]
            # Per-sample export bounded so target inventory remains non-negative
            max_exp = 0.95 * (final_decayed_anchor + i_t).unsqueeze(1)
            eff_export = (stream_export_samples + o_mgmt.unsqueeze(1)).clamp(max=max_exp)
            target_b_samples = torch.clamp((final_decayed_anchor + i_t).unsqueeze(1) - eff_export, min=eps)

            n_int_raw = n_samples[:, :, :NUM_INTERNAL]
            cov_final = (n_int_raw * n_int_raw) * var_curr[:, :NUM_INTERNAL].unsqueeze(1).clamp(min=1e-4)
            n_int_final = project_conservation_manifold(
                n_int_raw,
                target_b_samples,
                covariance=cov_final,
                eps=eps,
            )
            n_samples = torch.cat([n_int_final, n_samples[:, :, NUM_INTERNAL:]], dim=-1)
            o_export_used = eff_export.mean(dim=1)
        else:
            o_export_used = (
                n_samples[:, :, NUM_INTERNAL] + n_samples[:, :, NUM_INTERNAL + 1]
            ).mean(dim=1) + o_mgmt

        # Final posterior moments from decoded samples
        log_floor_f = (final_decayed_anchor.unsqueeze(1).unsqueeze(-1) * 1e-7).clamp(min=eps)
        z_final = torch.log(torch.maximum(n_samples, log_floor_f))
        mu_post_z = z_final.mean(dim=1)
        var_post_z = z_final.var(dim=1, unbiased=False).clamp(min=1e-4, max=9.0)

        return {
            "mu_z": mu_post_z,
            "var_z": var_post_z,
            "n_samples": n_samples,          # (B, S, 13)
            "n_mean": n_samples.mean(dim=1), # (B, 13)
            "n_decayed_total": final_decayed_anchor,
            "inputs_used": i_t,
            "exports_used": o_export_used,
            "aux": aux_phys,
            "fac_consistency_loss": fac_consistency_loss,
            "bp_converged": converged.to(mu_prev_z.dtype),
            "bp_iters_to_tol": iters_to_tol,
            "bp_final_delta": last_d_k,
            "proj_changed_gt_1pct": proj_changed_gt_1pct,
        }
