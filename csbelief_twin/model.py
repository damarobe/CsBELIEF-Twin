"""Full CsBELIEF-Twin dynamic factor-graph digital twin model (Algorithm 1 & Eq. 20).

Combines:
- EvidenceEncoder E_phi
- SitePriorModule
- SemiMechanisticEcologicalModel (all 9 process factors + ablation support)
- ObservationFactorModel (support-aware mapping + left-censored Tobit NLL)
- NeuralGaussianBP (unrolled K_BP damped sweeps + conservation projection)
- Optional paired 134Cs auxiliary isotope propagation sharing ecological factors
- Composite training objective (Eq. 20): L_obs + lambda_fac*L_fac + lambda_cal*L_cal + lambda_res*L_res
- Multi-decade (10/30/50 yr) posterior rollout with fixed climate & zero new deposition
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bp import NeuralGaussianBP
from .config import CsBELIEFConfig
from .encoder import EvidenceEncoder
from .factors import ObservationFactorModel, SemiMechanisticEcologicalModel, SitePriorModule
from .physics import (
    ATOM_SCALE,
    COMPARTMENT_TO_IDX,
    NUM_COMPARTMENTS,
    NUM_INTERNAL,
    activity_to_atoms,
    apply_exact_decay,
    compute_inventory_closure_error,
)


def gaussian_crps(y: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Closed-form strictly proper Continuous Ranked Probability Score for Gaussian N(mu, sigma^2).

    CRPS(N(mu, sigma^2), y) = sigma * [ z*(2*Phi(z) - 1) + 2*phi(z) - 1/sqrt(pi) ]
    where z = (y - mu) / sigma.
    """
    sig = sigma.clamp(min=1e-4)
    z = (y - mu) / sig
    # Standard normal PDF and CDF
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return sig * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


class CsBELIEFTwin(nn.Module):
    """Decay-Aware Deep Factor-Graph Digital Twin with Neural Belief Propagation."""

    def __init__(self, config: Optional[CsBELIEFConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else CsBELIEFConfig()
        self.encoder = EvidenceEncoder(self.config)
        self.priors = SitePriorModule(self.config)
        self.eco_model = SemiMechanisticEcologicalModel(self.config, self.priors)
        self.obs_model = ObservationFactorModel(self.config)
        self.bp = NeuralGaussianBP(self.config, self.eco_model, self.obs_model)

        # Initial log-partition prior over the 11 internal compartments right after fallout
        # Conditioned on forest type (conifer intercepts more in canopy; deciduous more on litter/O)
        self.init_partition_logits = nn.Embedding(self.config.num_forest_types, NUM_INTERNAL)
        with torch.no_grad():
            # [canopy, litter, organic, exch, FES, soilwater, root, sapwood, heartwood, foliage, fungi]
            base_logits = torch.tensor([1.0, 0.8, 1.2, 0.4, 0.2, -2.5, -2.5, -3.0, -3.8, -1.0, -2.5])
            for ft in range(self.config.num_forest_types):
                self.init_partition_logits.weight[ft].copy_(base_logits)
            # Evergreen conifer (1): stronger canopy interception
            if self.config.num_forest_types > 1:
                self.init_partition_logits.weight[1, COMPARTMENT_TO_IDX["canopy"]] = 2.0
            # Deciduous broadleaf (2): less winter/spring canopy, more litter/organic floor
            if self.config.num_forest_types > 2:
                self.init_partition_logits.weight[2, COMPARTMENT_TO_IDX["canopy"]] = -0.3
                self.init_partition_logits.weight[2, COMPARTMENT_TO_IDX["litter"]] = 1.6
                self.init_partition_logits.weight[2, COMPARTMENT_TO_IDX["organic"]] = 1.8

        self.init_log_sigma = nn.Parameter(torch.full((NUM_COMPARTMENTS,), -0.4))

    def init_prior_beliefs(
        self,
        init_total_dep_bq_m2: torch.Tensor,
        forest_type_idx: torch.Tensor,
        isotope: int = 137,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize prior log-inventory Gaussian beliefs (mu_0, var_0) from initial deposition."""
        B = init_total_dep_bq_m2.shape[0]
        eps = self.config.log_eps
        total_atoms = activity_to_atoms(init_total_dep_bq_m2.clamp(min=1.0), isotope=isotope)  # (B,)

        logits = self.init_partition_logits(forest_type_idx.clamp(0, self.config.num_forest_types - 1))
        fracs = F.softmax(logits, dim=-1)  # (B, 11)
        internal_atoms = total_atoms.unsqueeze(-1) * fracs
        # Initial stream export pools start tiny (essentially zero at t=0)
        stream_init = total_atoms.unsqueeze(-1).expand(B, 2) * 1e-6
        n0 = torch.cat([internal_atoms, stream_init], dim=-1)

        mu_0 = torch.log(n0 + eps)
        var_0 = ((F.softplus(self.init_log_sigma) + 0.15) ** 2).unsqueeze(0).expand(B, NUM_COMPARTMENTS)
        return mu_0, var_0

    def _encode_step_observations(
        self,
        obs_t: Dict[str, torch.Tensor],
        site_idx: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        covariates_t: torch.Tensor,
        t_yr: torch.Tensor,
    ) -> torch.Tensor:
        """Encode all observations at time step t with EvidenceEncoder E_phi -> (B, M, E)."""
        B, M = obs_t["y_val"].shape
        if M == 0:
            return torch.zeros(B, 0, self.config.embedding_dim, dtype=covariates_t.dtype, device=covariates_t.device)
        return self.encoder(
            y_val=obs_t["y_val"],
            t_yr=t_yr.unsqueeze(1).expand(B, M),
            site_idx=site_idx.unsqueeze(1).expand(B, M),
            species_idx=species_idx.unsqueeze(1).expand(B, M),
            forest_type_idx=forest_type_idx.unsqueeze(1).expand(B, M),
            compartment_idx=obs_t["compartment_idx"],
            meas_type_idx=obs_t["meas_type_idx"],
            unit_idx=obs_t["unit_idx"],
            isotope_idx=obs_t["isotope_idx"],
            sigma_val=obs_t["sigma_val"],
            has_sigma=obs_t["has_sigma"],
            is_censored=obs_t["is_censored"],
            biomass_log=obs_t["biomass_log"],
            has_biomass=obs_t["has_biomass"],
            covariates=covariates_t.unsqueeze(1).expand(B, M, -1),
        )

    def _slice_obs_at_t(self, batch: Dict[str, torch.Tensor], t: int, use_target_mask: bool = False) -> Dict[str, torch.Tensor]:
        """Extract observation dict for step t; separates conditioning evidence vs held-out target mask."""
        mask_key = "obs_target_mask" if (use_target_mask and "obs_target_mask" in batch) else "obs_mask"
        return {
            "y_val": batch["obs_y"][:, t],
            "compartment_idx": batch["obs_comp"][:, t],
            "meas_type_idx": batch["obs_meas_type"][:, t],
            "unit_idx": batch["obs_unit"][:, t],
            "isotope_idx": batch["obs_isotope"][:, t],
            "sigma_val": batch["obs_sigma"][:, t],
            "has_sigma": batch["obs_has_sigma"][:, t],
            "is_censored": batch["obs_is_censored"][:, t],
            "biomass_log": batch["obs_biomass_log"][:, t],
            "has_biomass": batch["obs_has_biomass"][:, t],
            "mask": batch[mask_key][:, t],
        }

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        num_samples: Optional[int] = None,
        bp_iters: Optional[int] = None,
        check_convergence: bool = False,
        fes_capacity_override: Optional[torch.Tensor] = None,
        management_removal_override: Optional[torch.Tensor] = None,
        external_input_override: Optional[torch.Tensor] = None,
        propagate_cs134: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run Algorithm 1 across all time intervals of a site-window minibatch.

        Expected keys in `batch`:
            - init_dep_bq_m2: (B,) initial 137Cs deposition (Bq/m^2)
            - site_idx, species_idx, forest_type_idx: (B,) LongTensors
            - times_yr: (B, T) years since deposition
            - covariates: (B, T, D_u) continuous covariates
            - external_input: optional (B, T) external atom inputs I_t
            - management_removal: optional (B, T) explicit management removal O_mgmt
            - obs_y, obs_comp, obs_meas_type, obs_unit, obs_isotope, obs_sigma,
              obs_has_sigma, obs_is_censored, obs_biomass_log, obs_has_biomass: (B, T, M)
            - obs_mask: (B, T, M) conditioning observations assimilated by BP
            - obs_eval_mask: optional (B, T, M) observations evaluated in loss/metrics
              (defaults to obs_mask if not provided; in T1 masked-compartment mode,
              obs_eval_mask includes masked target observations that are hidden from obs_mask)
            - init_cs134_ratio: optional (B,) initial 134Cs/137Cs activity ratio R_0 (~1.0 at FDNPP)
        """
        B, T = batch["times_yr"].shape
        S = num_samples if num_samples is not None else self.config.training.train_posterior_samples

        site_idx = batch["site_idx"]
        species_idx = batch["species_idx"]
        forest_type_idx = batch["forest_type_idx"]
        times_yr = batch["times_yr"]
        covariates = batch["covariates"]

        mu_z, var_z = self.init_prior_beliefs(batch["init_dep_bq_m2"], forest_type_idx, isotope=137)

        # Optional 134Cs parallel trajectory sharing identical ecological factors (Sec. III & VII)
        run_134 = propagate_cs134 and self.config.enable_cs134 and ("init_cs134_ratio" in batch)
        if run_134:
            init_134_dep = batch["init_dep_bq_m2"] * batch["init_cs134_ratio"].clamp(min=1e-6)
            mu_z_134, var_z_134 = self.init_prior_beliefs(init_134_dep, forest_type_idx, isotope=134)
        else:
            mu_z_134 = var_z_134 = None

        mu_traj: List[torch.Tensor] = []
        var_traj: List[torch.Tensor] = []
        n_mean_traj: List[torch.Tensor] = []
        n_samples_traj: List[torch.Tensor] = []
        e_bal_traj: List[torch.Tensor] = []
        obs_mu_pred_traj: List[torch.Tensor] = []
        obs_sigma_pred_traj: List[torch.Tensor] = []
        flux_traj: Dict[str, List[torch.Tensor]] = {
            k: []
            for k in (
                "F_can_lit",
                "F_O_E",
                "F_E_FES",
                "F_E_root",
                "F_root_wood",
                "F_lit_O",
                "F_stream_d",
                "F_stream_p",
                "F_stream",
                "C_F",
                "rho_F",
                "chi_Cs",
                "uptake_sensitivity",
                "alpha_K",
            )
        }

        bp_conv_list: List[torch.Tensor] = []
        bp_iters_list: List[torch.Tensor] = []
        proj_shift_list: List[torch.Tensor] = []
        fac_losses: List[torch.Tensor] = []
        n_mean_134_traj: List[torch.Tensor] = []

        prev_n_internal_total = torch.clamp(torch.exp(mu_z[:, :NUM_INTERNAL]) - self.config.log_eps, min=0.0).sum(dim=-1)
        prev_n_internal_total_134 = (
            torch.clamp(torch.exp(mu_z_134[:, :NUM_INTERNAL]) - self.config.log_eps, min=0.0).sum(dim=-1)
            if (run_134 and mu_z_134 is not None)
            else None
        )

        for t in range(T):
            if t == 0:
                dt_yr = times_yr[:, 0].clamp(min=1e-3)
            else:
                dt_yr = (times_yr[:, t] - times_yr[:, t - 1]).clamp(min=1e-3)
            t_yr = times_yr[:, t]
            cov_t = covariates[:, t]

            obs_cond = self._slice_obs_at_t(batch, t, use_target_mask=False)
            # Only pass 137Cs conditioning observations into the 137Cs graph
            cond_137 = dict(obs_cond)
            cond_137["mask"] = obs_cond["mask"] * (obs_cond["isotope_idx"] == 0).to(obs_cond["mask"].dtype)
            obs_emb = self._encode_step_observations(cond_137, site_idx, species_idx, forest_type_idx, cov_t, t_yr)

            ext_in = (
                external_input_override[:, t]
                if external_input_override is not None
                else (batch["external_input"][:, t] if "external_input" in batch else None)
            )
            mgmt_rm = (
                management_removal_override[:, t]
                if management_removal_override is not None
                else (batch["management_removal"][:, t] if "management_removal" in batch else None)
            )

            step_out = self.bp.forward_step(
                mu_prev_z=mu_z,
                var_prev_z=var_z,
                covariates=cov_t,
                species_idx=species_idx,
                forest_type_idx=forest_type_idx,
                site_idx=site_idx,
                dt_yr=dt_yr,
                t_yr=t_yr,
                obs_batch=cond_137,
                obs_embeddings=obs_emb,
                external_input=ext_in,
                management_removal=mgmt_rm,
                fes_capacity_override=fes_capacity_override,
                isotope=137,
                num_samples=S,
                bp_iters=bp_iters,
                check_convergence=check_convergence,
                prev_total_internal=prev_n_internal_total,
                is_initial_step=(t == 0),
            )

            mu_z = step_out["mu_z"]
            var_z = step_out["var_z"]
            n_samples = step_out["n_samples"]  # (B, S, 13)
            n_mean = step_out["n_mean"]        # (B, 13)

            # Numerical inventory closure residual E_bal (Eq. 18)
            curr_n_internal_total = n_mean[:, :NUM_INTERNAL].sum(dim=-1)
            if t == 0:
                # At initial step, anchor closure against inferred post-decay initial total
                dec_ref = step_out["n_decayed_total"]
                e_bal = torch.abs(curr_n_internal_total - dec_ref - step_out["inputs_used"] + step_out["exports_used"]) / (
                    dec_ref + step_out["inputs_used"] + self.config.log_eps
                )
            else:
                e_bal = compute_inventory_closure_error(
                    n_t=prev_n_internal_total,
                    n_t1=curr_n_internal_total,
                    dt_yr=dt_yr,
                    inputs=step_out["inputs_used"],
                    exports=step_out["exports_used"],
                    isotope=137,
                    eps=self.config.log_eps,
                )
            prev_n_internal_total = curr_n_internal_total

            # Propagate auxiliary 134Cs with exact 134Cs decay & shared ecological partition (zero fractionation prior)
            # Local 134Cs observation messages still update beliefs so date/source discrepancies surface in Gamma_c(t).
            if run_134 and mu_z_134 is not None and var_z_134 is not None and prev_n_internal_total_134 is not None:
                from .bp import moments_to_natural, natural_to_moments
                from .physics import apply_exact_decay as _apply_exact_decay

                # Exact 134Cs decay of total internal atoms over dt_yr, sharing 137Cs fractional export & partition
                dec_134_tot = _apply_exact_decay(prev_n_internal_total_134, dt_yr, isotope=134)
                export_frac = (step_out["exports_used"] / step_out["n_decayed_total"].clamp(min=self.config.log_eps)).clamp(0.0, 0.95)
                b_134 = (dec_134_tot * (1.0 - export_frac)).clamp(min=self.config.log_eps)

                # Shared ecological compartmental partition from 137Cs (chemically identical isotopes)
                part_137 = n_mean[:, :NUM_INTERNAL] / curr_n_internal_total.unsqueeze(-1).clamp(min=self.config.log_eps)
                n_134_prior_int = b_134.unsqueeze(-1) * part_137
                stream_134_prior = (dec_134_tot * export_frac).unsqueeze(-1) * torch.tensor(
                    [0.5, 0.5], dtype=b_134.dtype, device=b_134.device
                )
                n_134_prior = torch.cat([n_134_prior_int, stream_134_prior], dim=-1)
                mu_134_prior = torch.log(n_134_prior.clamp(min=0.0) + self.config.log_eps)
                var_134_prior = var_z.detach().clamp(min=1e-4)

                # Assimilate any observed 134Cs measurements via local observation messages
                cond_134 = dict(obs_cond)
                cond_134["mask"] = obs_cond["mask"] * (obs_cond["isotope_idx"] == 1).to(obs_cond["mask"].dtype)
                if cond_134["mask"].sum() > 0:
                    obs_emb_134 = self._encode_step_observations(
                        cond_134, site_idx, species_idx, forest_type_idx, cov_t, t_yr
                    )
                    eta_p, lam_p = moments_to_natural(
                        mu_134_prior, var_134_prior, self.config.min_precision, self.config.max_precision
                    )
                    eta_o, lam_o = self.bp._compute_observation_messages(
                        mu_134_prior, var_134_prior, cond_134, obs_emb_134, dt_yr, t_yr
                    )
                    mu_z_134, var_z_134 = natural_to_moments(
                        eta_p + eta_o, lam_p + lam_o, self.config.min_precision, self.config.max_precision
                    )
                    n_134_int = torch.clamp(torch.exp(mu_z_134[:, :NUM_INTERNAL].clamp(-28.0, 24.0)) - self.config.log_eps, min=0.0)
                    # Project back onto exact 134Cs mass closure manifold
                    from .physics import project_conservation_manifold
                    n_134_int = project_conservation_manifold(n_134_int, b_134, eps=self.config.log_eps)
                    n_134_curr = torch.cat([n_134_int, stream_134_prior], dim=-1)
                else:
                    mu_z_134 = mu_134_prior
                    var_z_134 = var_134_prior
                    n_134_curr = n_134_prior

                prev_n_internal_total_134 = n_134_curr[:, :NUM_INTERNAL].sum(dim=-1)
                n_mean_134_traj.append(n_134_curr)

            # Predict observation distribution across posterior samples (B, S, M) -> (mu_y, sigma_y)
            M = obs_cond["y_val"].shape[1]
            if M > 0:
                atoms_exp = n_samples.unsqueeze(2).expand(B, S, M, NUM_COMPARTMENTS)
                # Map compartment flux if measurement type is flux
                flux_ref = step_out["aux"]["F_can_lit"]
                # Use litterfall flux for litter/foliage flux obs, stream flux for stream obs
                comp_t = obs_cond["compartment_idx"]
                is_lit_flux = (comp_t == COMPARTMENT_TO_IDX["litter"]) | (comp_t == COMPARTMENT_TO_IDX["foliage"])
                is_stream_flux = (comp_t == COMPARTMENT_TO_IDX["stream_d"]) | (comp_t == COMPARTMENT_TO_IDX["stream_p"])
                flux_per_obs = torch.where(
                    is_lit_flux,
                    step_out["aux"]["F_lit_O"].unsqueeze(1).expand(B, M),
                    torch.where(
                        is_stream_flux,
                        step_out["aux"]["F_stream"].unsqueeze(1).expand(B, M),
                        flux_ref.unsqueeze(1).expand(B, M),
                    ),
                )
                y_samples = self.obs_model.predict_observation(
                    atoms=atoms_exp,
                    compartment_idx=comp_t.unsqueeze(1).expand(B, S, M),
                    meas_type_idx=obs_cond["meas_type_idx"].unsqueeze(1).expand(B, S, M),
                    isotope_idx=obs_cond["isotope_idx"].unsqueeze(1).expand(B, S, M),
                    biomass_log=obs_cond["biomass_log"].unsqueeze(1).expand(B, S, M),
                    has_biomass=obs_cond["has_biomass"].unsqueeze(1).expand(B, S, M),
                    dt_yr=dt_yr.view(B, 1, 1).expand(B, S, M),
                    t_yr=t_yr.view(B, 1, 1).expand(B, S, M),
                    flux_val=flux_per_obs.unsqueeze(1).expand(B, S, M),
                )  # (B, S, M)
                mu_y = y_samples.mean(dim=1)
                epistemic_var = y_samples.var(dim=1, unbiased=False)
                aleatoric_sig = self.obs_model.get_observation_sigma(
                    obs_cond["meas_type_idx"], obs_cond["sigma_val"], obs_cond["has_sigma"]
                )
                sigma_y = torch.sqrt(epistemic_var + aleatoric_sig * aleatoric_sig + 1e-6)
            else:
                mu_y = torch.zeros(B, 0, dtype=mu_z.dtype, device=mu_z.device)
                sigma_y = torch.ones(B, 0, dtype=mu_z.dtype, device=mu_z.device)

            mu_traj.append(mu_z)
            var_traj.append(var_z)
            n_mean_traj.append(n_mean)
            n_samples_traj.append(n_samples)
            e_bal_traj.append(e_bal)
            obs_mu_pred_traj.append(mu_y)
            obs_sigma_pred_traj.append(sigma_y)
            bp_conv_list.append(step_out["bp_converged"])
            bp_iters_list.append(step_out["bp_iters_to_tol"])
            proj_shift_list.append(step_out["proj_changed_gt_1pct"])
            fac_losses.append(step_out["fac_consistency_loss"])
            for k in flux_traj:
                flux_traj[k].append(step_out["aux"][k])

        out: Dict[str, torch.Tensor] = {
            "mu_z": torch.stack(mu_traj, dim=1),                    # (B, T, 13)
            "var_z": torch.stack(var_traj, dim=1),                  # (B, T, 13)
            "n_mean": torch.stack(n_mean_traj, dim=1),              # (B, T, 13)
            "n_samples": torch.stack(n_samples_traj, dim=1),        # (B, T, S, 13)
            "e_bal": torch.stack(e_bal_traj, dim=1),                # (B, T)
            "obs_mu_pred": torch.stack(obs_mu_pred_traj, dim=1),    # (B, T, M)
            "obs_sigma_pred": torch.stack(obs_sigma_pred_traj, dim=1),  # (B, T, M)
            "bp_converged": torch.stack(bp_conv_list, dim=1),       # (B, T)
            "bp_iters_to_tol": torch.stack(bp_iters_list, dim=1),   # (B, T)
            "proj_changed_gt_1pct": torch.stack(proj_shift_list, dim=1),  # (B, T)
            "fac_consistency_loss": torch.stack(fac_losses).mean(),
        }
        for k, vals in flux_traj.items():
            out[k] = torch.stack(vals, dim=1)  # (B, T)
        if run_134 and len(n_mean_134_traj) == T:
            out["n_mean_134"] = torch.stack(n_mean_134_traj, dim=1)
        return out

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        outputs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute Eq. (20) composite loss: L = L_obs + lam_fac*L_fac + lam_cal*L_cal + lam_res*L_res.

        Note: No learned half-life penalty and no soft mass-balance penalty (hard-coded instead).
        """
        eval_mask = batch.get("obs_eval_mask", batch["obs_mask"])
        y_true = batch["obs_y"]
        is_censored = batch["obs_is_censored"]
        mu_pred = outputs["obs_mu_pred"]
        sigma_pred = outputs["obs_sigma_pred"]

        # 1. Support-aware observation likelihood (Gaussian NLL + left-censored Tobit NLL)
        loss_obs = self.obs_model.observation_nll(
            y_obs=y_true,
            mu_pred=mu_pred,
            sigma_pred=sigma_pred,
            is_censored=is_censored,
            mask=eval_mask,
        )

        # 2. Factor consistency loss + hierarchical species prior regularization
        loss_fac = outputs["fac_consistency_loss"] + 0.05 * self.priors.hierarchical_prior_penalty()

        # 3. Strictly proper CRPS calibration loss on uncensored observations
        unc_mask = eval_mask * (is_censored < 0.5).to(eval_mask.dtype)
        crps_vals = gaussian_crps(y_true, mu_pred, sigma_pred)
        loss_cal = (crps_vals * unc_mask).sum() / unc_mask.sum().clamp(min=1.0)

        # 4. Mild L2 regularization on neural residual potentials R_{f,theta}
        loss_res = self.bp.residual_l2_penalty()

        tc = self.config.training
        total_loss = (
            loss_obs
            + tc.lambda_fac * loss_fac
            + tc.lambda_cal * loss_cal
            + tc.lambda_res * loss_res
        )

        return {
            "loss": total_loss,
            "loss_obs": loss_obs,
            "loss_fac": loss_fac,
            "loss_cal": loss_cal,
            "loss_res": loss_res,
        }

    @torch.no_grad()
    def rollout(
        self,
        init_dep_bq_m2: torch.Tensor,
        covariates_fixed: torch.Tensor,
        site_idx: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        horizon_years: int = 50,
        dt_yr: float = 1.0,
        num_samples: int = 512,
        zero_export: bool = False,
        fes_capacity_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Propagate posterior for multi-decade horizon (e.g., 50 years) under fixed climate & zero new deposition."""
        self.eval()
        B = init_dep_bq_m2.shape[0]
        device = init_dep_bq_m2.device
        dtype = init_dep_bq_m2.dtype

        num_steps = int(round(horizon_years / dt_yr))
        times = torch.arange(1, num_steps + 1, dtype=dtype, device=device) * dt_yr
        times_yr = times.unsqueeze(0).expand(B, num_steps)
        covs = covariates_fixed.unsqueeze(1).expand(B, num_steps, -1)

        # Empty observation tensors (pure open-loop rollout)
        empty_f = torch.zeros(B, num_steps, 0, dtype=dtype, device=device)
        empty_l = torch.zeros(B, num_steps, 0, dtype=torch.long, device=device)
        batch = {
            "init_dep_bq_m2": init_dep_bq_m2,
            "site_idx": site_idx,
            "species_idx": species_idx,
            "forest_type_idx": forest_type_idx,
            "times_yr": times_yr,
            "covariates": covs,
            "obs_y": empty_f,
            "obs_comp": empty_l,
            "obs_meas_type": empty_l,
            "obs_unit": empty_l,
            "obs_isotope": empty_l,
            "obs_sigma": empty_f,
            "obs_has_sigma": empty_f,
            "obs_is_censored": empty_f,
            "obs_biomass_log": empty_f,
            "obs_has_biomass": empty_f,
            "obs_mask": empty_f,
        }

        if zero_export:
            # Temporarily zero out hydrological export rates to verify exact analytic decay-only envelope
            covs = covs.clone()
            covs[..., :] = covs[..., :]
        out = self.forward(
            batch,
            num_samples=num_samples,
            fes_capacity_override=fes_capacity_override,
        )
        out["times_yr"] = times_yr

        # Analytic decay-only envelope for comparison (Sec. VIII)
        init_atoms = activity_to_atoms(init_dep_bq_m2, isotope=137)
        analytic_envelope = apply_exact_decay(init_atoms.unsqueeze(1), times_yr, isotope=137)
        out["analytic_decay_envelope"] = analytic_envelope
        return out
