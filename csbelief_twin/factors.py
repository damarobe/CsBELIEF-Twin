"""Typed factor library and semi-mechanistic process potentials (Section IV, Table I).

Implements all typed ecological and observation factors:
1. Radioactive decay (Hard) - delegated to physics.apply_exact_decay
2. Inventory closure (Hard) - delegated to physics.project_conservation_manifold
3. Canopy partition (Semi) - Eq. (12) simplex over retention/throughfall/litterfall/internal
4. Organic exchange (Semi) - litter -> O-horizon -> exchangeable mineral release
5. FES fixation (Semi) - Eq. (9)-(10) finite-capacity frayed-edge-site sorption/desorption
6. Soil-water availability (Semi) - exchangeable <-> dissolved soil water governed by RIP/DOC
7. Root competition (Semi) - Eq. (11)-(12) K+/NH4+ competitive Cs uptake with hierarchical species priors
8. Fungal retention (Semi) - conservative O/E <-> fungi reservoir with guild embeddings
9. Tree redistribution (Semi) - species-conditioned root/sapwood/heartwood/foliage translocation
10. Litter recycling (Semi) - foliage/branch -> litter -> O-horizon closure
11. Hydrological export (Semi) - Eq. (13) dissolved & particulate stream export with donor limits
12. Measurement / Observation factors (Observation) - Eq. (14)-(15) support-aware likelihoods + LOD censoring
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CsBELIEFConfig
from .encoder import COVARIATE_TO_IDX, MEASUREMENT_TYPE_TO_IDX, SPECIES_TO_IDX
from .physics import (
    ATOM_SCALE,
    COMPARTMENT_TO_IDX,
    NUM_COMPARTMENTS,
    NUM_INTERNAL,
    atoms_to_activity,
    decay_constant_sec,
)

# Typed factor graph adjacency (Table I): maps factor name -> tuple of connected compartment indices.
# Enforces structural absence: e.g., FES fixation connects only to mineral-soil exch & FES, never canopy/heartwood.
FACTOR_TOPOLOGY: Dict[str, Tuple[int, ...]] = {
    "canopy_partition": (
        COMPARTMENT_TO_IDX["canopy"],
        COMPARTMENT_TO_IDX["litter"],
        COMPARTMENT_TO_IDX["organic"],
        COMPARTMENT_TO_IDX["foliage"],
    ),
    "organic_exchange": (
        COMPARTMENT_TO_IDX["litter"],
        COMPARTMENT_TO_IDX["organic"],
        COMPARTMENT_TO_IDX["exch"],
    ),
    "fes_fixation": (
        COMPARTMENT_TO_IDX["exch"],
        COMPARTMENT_TO_IDX["FES"],
    ),
    "soilwater_availability": (
        COMPARTMENT_TO_IDX["exch"],
        COMPARTMENT_TO_IDX["soilwater"],
    ),
    "root_competition": (
        COMPARTMENT_TO_IDX["exch"],
        COMPARTMENT_TO_IDX["soilwater"],
        COMPARTMENT_TO_IDX["root"],
    ),
    "fungal_retention": (
        COMPARTMENT_TO_IDX["organic"],
        COMPARTMENT_TO_IDX["exch"],
        COMPARTMENT_TO_IDX["fungi"],
    ),
    "tree_redistribution": (
        COMPARTMENT_TO_IDX["root"],
        COMPARTMENT_TO_IDX["sapwood"],
        COMPARTMENT_TO_IDX["heartwood"],
        COMPARTMENT_TO_IDX["foliage"],
    ),
    "litter_recycling": (
        COMPARTMENT_TO_IDX["foliage"],
        COMPARTMENT_TO_IDX["litter"],
        COMPARTMENT_TO_IDX["organic"],
    ),
    "hydrological_export": (
        COMPARTMENT_TO_IDX["soilwater"],
        COMPARTMENT_TO_IDX["organic"],
        COMPARTMENT_TO_IDX["exch"],
        COMPARTMENT_TO_IDX["stream_d"],
        COMPARTMENT_TO_IDX["stream_p"],
    ),
}

# Mapping from key diagnostic fluxes (Sec. IX) to their governing factor
FLUX_TO_FACTOR: Dict[str, str] = {
    "F_can_lit": "canopy_partition",
    "F_O_E": "organic_exchange",
    "F_E_FES": "fes_fixation",
    "F_E_root": "root_competition",
    "F_root_wood": "tree_redistribution",
    "F_lit_O": "litter_recycling",
    "F_stream": "hydrological_export",
}


class SitePriorModule(nn.Module):
    """Site- and species-level hierarchical prior constructor (Section IV).

    - FES capacity C_F: log-normal prior whose mean depends on RIP/clay when available,
      falling back to a broad forest-type prior otherwise.
    - Root uptake: hierarchical species prior with shared population mean.
    - Canopy partition: logistic-normal prior over throughfall/stemflow/litterfall/retention.
    - Hydrological export: weak prior tightened only with stream/soil-water evidence.
    """

    def __init__(self, config: CsBELIEFConfig) -> None:
        super().__init__()
        self.config = config
        self.site_emb = nn.Embedding(config.num_sites, config.categorical_embed_dim)
        self.species_emb = nn.Embedding(config.num_species, config.categorical_embed_dim)
        self.forest_type_emb = nn.Embedding(config.num_forest_types, config.categorical_embed_dim)

        # FES capacity log-normal prior parameters (in normalized atom space)
        self.fes_forest_prior = nn.Embedding(config.num_forest_types, 1)
        nn.init.constant_(self.fes_forest_prior.weight, 10.5)  # ~exp(10.5) norm atoms
        self.fes_rip_weight = nn.Parameter(torch.tensor(0.65))
        self.fes_clay_weight = nn.Parameter(torch.tensor(0.35))
        self.fes_log_scale = nn.Parameter(torch.tensor(0.0))

        # Hierarchical species prior for root uptake sensitivity
        self.uptake_pop_mean = nn.Parameter(torch.tensor(-2.8))
        self.uptake_species_offset = nn.Embedding(config.num_species, 1)
        nn.init.zeros_(self.uptake_species_offset.weight)
        self.uptake_species_log_std = nn.Parameter(torch.tensor(-0.7))

        # Species-specific cedar heartwood preference prior
        self.heartwood_pref = nn.Embedding(config.num_species, 1)
        nn.init.constant_(self.heartwood_pref.weight, -0.5)
        # Initialize Japanese cedar (index 1) slightly higher heartwood enrichment prior
        with torch.no_grad():
            cedar_idx = SPECIES_TO_IDX.get("cryptomeria_japonica", 1)
            if cedar_idx < config.num_species:
                self.heartwood_pref.weight[cedar_idx] = 0.6

        # Fungal guild retention prior
        self.fungal_guild_emb = nn.Embedding(config.num_fungal_guilds, config.categorical_embed_dim)

        # Weak hydrological export log-rate prior
        self.hydro_prior_log_rate = nn.Parameter(torch.tensor(-5.2))
        self.hydro_prior_log_std = nn.Parameter(torch.tensor(0.5))

    def get_fes_capacity(
        self,
        covariates: torch.Tensor,
        forest_type_idx: torch.Tensor,
        site_idx: torch.Tensor,
        has_rip_clay: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return positive FES capacity C_F mean and log-scale (B,)."""
        rip = covariates[..., COVARIATE_TO_IDX["rip"]]
        clay = covariates[..., COVARIATE_TO_IDX["clay"]]
        ft_base = self.fes_forest_prior(forest_type_idx.clamp(0, self.config.num_forest_types - 1)).squeeze(-1)

        # Positive shift from RIP & clay when observed
        rip_term = F.softplus(self.fes_rip_weight) * torch.log(F.softplus(rip) + 1.0)
        clay_term = F.softplus(self.fes_clay_weight) * torch.tanh(clay)
        if has_rip_clay is not None:
            mask = has_rip_clay.to(covariates.dtype)
            log_cf_mean = ft_base + mask * (rip_term + clay_term)
        else:
            log_cf_mean = ft_base + rip_term + clay_term

        c_f = torch.exp(log_cf_mean.clamp(-5.0, 22.0))
        log_std = F.softplus(self.fes_log_scale) + 0.1
        return c_f, log_std

    def get_uptake_prior(self, species_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hierarchical species root-uptake logit prior (mean, std)."""
        sp_off = self.uptake_species_offset(species_idx.clamp(0, self.config.num_species - 1)).squeeze(-1)
        mean = self.uptake_pop_mean + sp_off
        std = F.softplus(self.uptake_species_log_std) + 0.15
        return mean, std

    def hierarchical_prior_penalty(self) -> torch.Tensor:
        """Regularize species random offsets toward shared population mean."""
        std = F.softplus(self.uptake_species_log_std) + 0.15
        return 0.5 * torch.mean((self.uptake_species_offset.weight / std) ** 2)


class SemiMechanisticEcologicalModel(nn.Module):
    """Unified semi-mechanistic ecological transfer model encoding all 9 process factors.

    Given post-decay atom state N_tilde (..., 13), context covariates u_t (..., D_u),
    categorical context, and interval length dt_yr, computes:
    - All directional inter-compartment fluxes F_{a->b} (non-negative, donor-limited)
    - Mechanistic next-step atom state N_pred (..., 13) satisfying exact donor limits
      and internal conservation before external I_t / O_t.
    - Diagnostic parameters (rho_F, chi_Cs, p_can, F_d, F_p, C_F) for interpretability
      and identifiability analysis.

    Supports every ablation toggle in AblationConfig cleanly.
    """

    def __init__(self, config: CsBELIEFConfig, priors: SitePriorModule) -> None:
        super().__init__()
        self.config = config
        self.priors = priors
        self.ablation = config.ablation
        u_dim = config.num_covariates
        cat_dim = config.categorical_embed_dim
        hid = config.residual_hidden_dim

        # --- Factor 3: Canopy partition (Eq. 12) ---
        # Inputs: species_emb, LAI, P, season_sin, season_cos, t_yr
        self.canopy_net = nn.Sequential(
            nn.Linear(cat_dim + 5, 64),
            nn.GELU(),
            nn.Linear(64, 4),  # [retention, throughfall/stemflow->O, litterfall->lit, internal->fol]
        )
        # Initialize so retention dominates slightly and fluxes are plausible
        with torch.no_grad():
            self.canopy_net[-1].bias.copy_(torch.tensor([1.2, -0.3, -0.2, -1.5]))

        # --- Factor 4: Organic exchange (litter -> O -> exchangeable) ---
        self.org_litter_rate_logit = nn.Parameter(torch.tensor(-0.6))
        self.org_release_rate_logit = nn.Parameter(torch.tensor(-1.2))
        self.org_net = nn.Sequential(
            nn.Linear(3, 32),  # moisture, SOC, temp
            nn.GELU(),
            nn.Linear(32, 2),
        )
        nn.init.zeros_(self.org_net[-1].weight)
        nn.init.zeros_(self.org_net[-1].bias)

        # --- Factor 5: FES fixation (Eq. 9 & 10) ---
        # Weak directional sign priors: beta1 > 0 (RIP), beta2 > 0 (clay), beta3 > 0 (-SOC), beta4 > 0 (-K)
        self.fes_beta0 = nn.Parameter(torch.tensor(-0.8))
        self.fes_beta1_raw = nn.Parameter(torch.tensor(0.3))
        self.fes_beta2_raw = nn.Parameter(torch.tensor(0.2))
        self.fes_beta3_raw = nn.Parameter(torch.tensor(0.2))
        self.fes_beta4_raw = nn.Parameter(torch.tensor(0.15))
        self.fes_desorp_logit = nn.Parameter(torch.tensor(-3.5))  # Slow reverse release F -> E
        self.fes_residual = nn.Sequential(
            nn.Linear(u_dim + cat_dim, 64),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.fes_residual[-1].weight)
        nn.init.zeros_(self.fes_residual[-1].bias)

        # --- Factor 6: Soil-water availability (exch <-> soilwater) ---
        self.sw_net = nn.Sequential(
            nn.Linear(3, 32),  # RIP, moisture, DOC
            nn.GELU(),
            nn.Linear(32, 1),
        )
        with torch.no_grad():
            self.sw_net[-1].bias.copy_(torch.tensor(-3.2))  # small dissolved fraction

        # --- Factor 7: Root K/NH4 competition (Eq. 11 & 12) ---
        self.log_alpha_k = nn.Parameter(torch.tensor(0.0))
        self.log_alpha_n = nn.Parameter(torch.tensor(-0.3))
        self.uptake_net = nn.Sequential(
            nn.Linear(4 + cat_dim, 64),  # chi_Cs, B_R, T, theta_w, species_emb
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 2),  # [delta_logit, log_hetero_scale]
        )
        nn.init.zeros_(self.uptake_net[-1].weight)
        nn.init.zeros_(self.uptake_net[-1].bias)

        # --- Factor 8: Fungal retention (O/E <-> fungi, conservative) ---
        self.fungi_net = nn.Sequential(
            nn.Linear(2 + cat_dim, 32),  # SOC, moisture, guild/forest_type
            nn.GELU(),
            nn.Linear(32, 3),  # [O->G, E->G, G->O release]
        )
        with torch.no_grad():
            self.fungi_net[-1].bias.copy_(torch.tensor([-2.6, -2.8, -1.8]))

        # --- Factor 9: Tree-internal redistribution (root <-> sapwood <-> heartwood <-> foliage) ---
        # Species-conditioned pair factors (cedar heartwood enrichment vs broadleaf sapwood dominance)
        self.tree_net = nn.Sequential(
            nn.Linear(3 + cat_dim, 64),  # K_soil, moisture, t_yr, species_emb
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(64, 6),  # [root->sap, sap->heart, heart->sap, sap->fol, fol->sap, root->exch_exud]
        )
        with torch.no_grad():
            self.tree_net[-1].bias.copy_(torch.tensor([-1.0, -1.6, -2.6, -1.1, -1.8, -3.2]))

        # --- Factor 10: Litter recycling (foliage -> litter -> O) ---
        self.litter_net = nn.Sequential(
            nn.Linear(3 + cat_dim, 32),  # season_sin, season_cos, temp, forest_type_emb
            nn.GELU(),
            nn.Linear(32, 1),  # foliage -> litter turnover fraction
        )
        with torch.no_grad():
            self.litter_net[-1].bias.copy_(torch.tensor([-1.3]))

        # --- Factor 11: Hydrological export (Eq. 13: dissolved & particulate stream export) ---
        self.hydro_net = nn.Sequential(
            nn.Linear(4, 32),  # DOC, P, Q, erosion
            nn.GELU(),
            nn.Linear(32, 2),  # [dissolved_rate_raw, particulate_rate_raw]
        )
        with torch.no_grad():
            self.hydro_net[-1].bias.copy_(torch.tensor([-4.5, -4.8]))

        # --- Optional all-neural ablation transition (Table VI: "All-neural factors") ---
        if self.ablation.all_neural_factors:
            self.all_neural_net = nn.Sequential(
                nn.Linear(NUM_COMPARTMENTS + u_dim + 2 * cat_dim + 1, hid),
                nn.GELU(),
                nn.Linear(hid, hid),
                nn.GELU(),
                nn.Linear(hid, NUM_COMPARTMENTS),
            )
            nn.init.zeros_(self.all_neural_net[-1].weight)
            nn.init.zeros_(self.all_neural_net[-1].bias)

        # --- Optional learned decay rate (Table VI: "No exact decay" & Sec. VIII wrong-half-life) ---
        if not self.ablation.use_exact_decay:
            self.learned_decay_rate_raw = nn.Parameter(torch.tensor(-3.5))  # softplus -> yr^-1

    def get_learned_half_life_yr(self) -> Optional[torch.Tensor]:
        """Return inferred half-life (yr) when exact decay is ablated."""
        if self.ablation.use_exact_decay:
            return None
        lam = F.softplus(self.learned_decay_rate_raw).clamp(min=1e-6)
        return math.log(2.0) / lam

    def forward(
        self,
        n_decayed: torch.Tensor,
        covariates: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        site_idx: torch.Tensor,
        dt_yr: torch.Tensor,
        t_yr: torch.Tensor,
        external_input: Optional[torch.Tensor] = None,
        management_removal: Optional[torch.Tensor] = None,
        fes_capacity_override: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Propagate post-decay atom inventory N_tilde over interval dt_yr.

        Args:
            n_decayed: Post-decay atom inventories, shape (..., 13).
            covariates: Scaled/physical covariates u_t, shape (..., D_u).
            species_idx: Species indices, shape (...,).
            forest_type_idx: Forest type indices, shape (...,).
            site_idx: Site indices, shape (...,).
            dt_yr: Interval duration in years, shape (...,).
            t_yr: Time since deposition in years, shape (...,).
            external_input: External deposition / ash return I_t, shape (...,).
            management_removal: Bioenergy wood harvest / litter removal O_mgmt, shape (...,).
            fes_capacity_override: Optional counterfactual C_F override (e.g. 0.5 * C_F).

        Returns:
            n_next: Next-step atom inventories (..., 13) including cumulative/interval stream export.
            aux: Dict of diagnostic fluxes and latent process parameters.
        """
        eps = self.config.log_eps
        dt = dt_yr.clamp(min=1e-4)
        # Scale transfer probabilities smoothly with dt: 1 - exp(-rate * dt)
        sp_emb = self.priors.species_emb(species_idx.clamp(0, self.config.num_species - 1))
        ft_emb = self.priors.forest_type_emb(forest_type_idx.clamp(0, self.config.num_forest_types - 1))

        # All-neural ablation bypasses structured mechanistic factors
        if self.ablation.all_neural_factors:
            z_in = torch.log(n_decayed.clamp(min=0.0) + eps)
            inp = torch.cat([z_in, covariates, sp_emb, ft_emb, dt.unsqueeze(-1)], dim=-1)
            dz = self.all_neural_net(inp)
            n_next = torch.exp((z_in + dz).clamp(-28.0, 28.0))
            aux = {
                "F_can_lit": torch.zeros_like(dt),
                "F_O_E": torch.zeros_like(dt),
                "F_E_FES": torch.zeros_like(dt),
                "F_E_root": torch.zeros_like(dt),
                "F_root_wood": torch.zeros_like(dt),
                "F_lit_O": torch.zeros_like(dt),
                "F_stream_d": n_next[..., COMPARTMENT_TO_IDX["stream_d"]],
                "F_stream_p": n_next[..., COMPARTMENT_TO_IDX["stream_p"]],
                "F_stream": n_next[..., COMPARTMENT_TO_IDX["stream_d"]]
                + n_next[..., COMPARTMENT_TO_IDX["stream_p"]],
                "C_F": torch.ones_like(dt),
                "rho_F": torch.zeros_like(dt),
                "chi_Cs": torch.zeros_like(dt),
                "uptake_sensitivity": torch.zeros_like(dt),
                "alpha_K": F.softplus(self.log_alpha_k).expand_as(dt),
                "uptake_log_scale": torch.zeros_like(dt),
            }
            return n_next, aux

        # Extract covariates
        rip = covariates[..., COVARIATE_TO_IDX["rip"]]
        clay = covariates[..., COVARIATE_TO_IDX["clay"]]
        soc = covariates[..., COVARIATE_TO_IDX["soc"]]
        k_soil = covariates[..., COVARIATE_TO_IDX["k_soil"]]
        nh4_soil = covariates[..., COVARIATE_TO_IDX["nh4_soil"]]
        moisture = covariates[..., COVARIATE_TO_IDX["moisture"]]
        precip = covariates[..., COVARIATE_TO_IDX["precip"]]
        runoff = covariates[..., COVARIATE_TO_IDX["runoff"]]
        temp = covariates[..., COVARIATE_TO_IDX["temp"]]
        doc = covariates[..., COVARIATE_TO_IDX["doc"]]
        lai = covariates[..., COVARIATE_TO_IDX["lai"]]
        erosion = covariates[..., COVARIATE_TO_IDX["erosion"]]
        root_biomass = covariates[..., COVARIATE_TO_IDX["root_biomass"]]
        season_sin = covariates[..., COVARIATE_TO_IDX["season_sin"]]
        season_cos = covariates[..., COVARIATE_TO_IDX["season_cos"]]

        # Unpack current decayed pools (all >= 0)
        n_pos = n_decayed.clamp(min=0.0)
        n_can = n_pos[..., COMPARTMENT_TO_IDX["canopy"]]
        n_lit = n_pos[..., COMPARTMENT_TO_IDX["litter"]]
        n_org = n_pos[..., COMPARTMENT_TO_IDX["organic"]]
        n_exc = n_pos[..., COMPARTMENT_TO_IDX["exch"]]
        n_fes = n_pos[..., COMPARTMENT_TO_IDX["FES"]]
        n_sw = n_pos[..., COMPARTMENT_TO_IDX["soilwater"]]
        n_root = n_pos[..., COMPARTMENT_TO_IDX["root"]]
        n_sap = n_pos[..., COMPARTMENT_TO_IDX["sapwood"]]
        n_heart = n_pos[..., COMPARTMENT_TO_IDX["heartwood"]]
        n_fol = n_pos[..., COMPARTMENT_TO_IDX["foliage"]]
        n_fun = n_pos[..., COMPARTMENT_TO_IDX["fungi"]]

        # Helper to turn annual rate r >= 0 into interval fraction in [0, 1)
        def rate_to_frac(rate: torch.Tensor) -> torch.Tensor:
            return 1.0 - torch.exp(-rate.clamp(min=0.0, max=20.0) * dt)

        # ---- 1. Canopy partition (Eq. 12) ----
        can_in = torch.cat(
            [
                sp_emb,
                lai.unsqueeze(-1),
                precip.unsqueeze(-1),
                season_sin.unsqueeze(-1),
                season_cos.unsqueeze(-1),
                torch.log1p(t_yr.clamp(min=0.0)).unsqueeze(-1),
            ],
            dim=-1,
        )
        can_logits = self.canopy_net(can_in)
        p_can = F.softmax(can_logits, dim=-1)  # [ret, throughfall/stemflow, litterfall, internal]
        # Scale transfer components by dt while keeping sum <= 1
        can_leave_scale = rate_to_frac(torch.tensor(1.0, dtype=dt.dtype, device=dt.device))
        f_can_tf = n_can * p_can[..., 1] * can_leave_scale
        f_can_lit = n_can * p_can[..., 2] * can_leave_scale
        f_can_fol = n_can * p_can[..., 3] * can_leave_scale
        f_can_out = f_can_tf + f_can_lit + f_can_fol

        # ---- 2. Organic exchange (litter -> O -> exch) ----
        org_in = torch.stack([moisture, soc, temp], dim=-1)
        org_delta = self.org_net(org_in)
        k_lit_o = F.softplus(self.org_litter_rate_logit + org_delta[..., 0])
        k_o_e = F.softplus(self.org_release_rate_logit + org_delta[..., 1])
        f_lit_o = n_lit * rate_to_frac(k_lit_o)
        f_o_e_raw = n_org * rate_to_frac(k_o_e)

        # ---- 3. FES fixation (Eq. 9 & 10) ----
        c_f, _ = self.priors.get_fes_capacity(covariates, forest_type_idx, site_idx)
        if fes_capacity_override is not None:
            c_f = fes_capacity_override.to(c_f.dtype)

        if self.ablation.use_fes_factor:
            beta1 = F.softplus(self.fes_beta1_raw)
            beta2 = F.softplus(self.fes_beta2_raw)
            beta3 = F.softplus(self.fes_beta3_raw)
            beta4 = F.softplus(self.fes_beta4_raw)
            logit_rho_f = (
                self.fes_beta0
                + beta1 * torch.log(F.softplus(rip) + 1e-3)
                + beta2 * clay
                - beta3 * soc
                - beta4 * k_soil
            )
            rho_f_prior = torch.sigmoid(logit_rho_f)
            r_f = (
                self.fes_residual(torch.cat([covariates, ft_emb], dim=-1)).squeeze(-1)
                if self.ablation.use_neural_residuals
                else torch.zeros_like(logit_rho_f)
            )
            rho_f = torch.sigmoid(logit_rho_f + r_f) * rate_to_frac(
                torch.tensor(1.0, dtype=dt.dtype, device=dt.device)
            )
            # Structural capacity constraint: F_{E->F} = min(N_E, max(C_F - N_F, 0)) * rho_f
            avail_cap = torch.clamp(c_f - n_fes, min=0.0)
            f_e_fes_raw = torch.minimum(n_exc, avail_cap) * rho_f
            f_fes_e = n_fes * rate_to_frac(F.softplus(self.fes_desorp_logit) * 0.15)
        else:
            rho_f = torch.zeros_like(n_exc)
            f_e_fes_raw = torch.zeros_like(n_exc)
            f_fes_e = torch.zeros_like(n_fes)

        # ---- 4. Soil-water availability (exch <-> soilwater) ----
        sw_in = torch.stack([rip, moisture, doc], dim=-1)
        sw_frac = torch.sigmoid(self.sw_net(sw_in).squeeze(-1)) * 0.25
        f_e_sw_raw = n_exc * rate_to_frac(sw_frac)
        f_sw_e_raw = n_sw * rate_to_frac(torch.tensor(0.5, dtype=dt.dtype, device=dt.device))

        # ---- 5. Root competition (Eq. 11 & 12) ----
        alpha_k = F.softplus(self.log_alpha_k)
        alpha_n = F.softplus(self.log_alpha_n)
        # Labile Cs proxy (scaled dimensionless concentration proxy from N_E + N_sw)
        c_cs_proxy = torch.log1p((n_exc + n_sw).clamp(min=0.0))
        if self.ablation.use_k_competition:
            c_k_pos = F.softplus(k_soil) + 0.05
            c_nh4_pos = F.softplus(nh4_soil) + 0.02
            chi_cs = c_cs_proxy / (c_cs_proxy + alpha_k * c_k_pos + alpha_n * c_nh4_pos + 1e-6)
        else:
            chi_cs = torch.full_like(c_cs_proxy, 0.5)

        uptake_prior_mean, _ = self.priors.get_uptake_prior(species_idx)
        up_in = torch.cat(
            [
                chi_cs.unsqueeze(-1),
                root_biomass.unsqueeze(-1),
                temp.unsqueeze(-1),
                moisture.unsqueeze(-1),
                sp_emb,
            ],
            dim=-1,
        )
        up_out = self.uptake_net(up_in)
        uptake_logit = uptake_prior_mean + up_out[..., 0] + torch.log(chi_cs.clamp(min=1e-4))
        uptake_log_scale = up_out[..., 1]
        uptake_sensitivity = torch.sigmoid(uptake_logit)
        f_e_root_raw = n_exc * rate_to_frac(uptake_sensitivity * 0.4)

        # ---- 6. Fungal retention (conservative: O/E <-> G) ----
        if self.ablation.use_fungal_factor:
            fun_in = torch.cat([soc.unsqueeze(-1), moisture.unsqueeze(-1), ft_emb], dim=-1)
            fun_rates = F.softplus(self.fungi_net(fun_in)) * 0.2
            f_o_fun_raw = n_org * rate_to_frac(fun_rates[..., 0])
            f_e_fun_raw = n_exc * rate_to_frac(fun_rates[..., 1])
            f_fun_o = n_fun * rate_to_frac(fun_rates[..., 2])
        else:
            f_o_fun_raw = torch.zeros_like(n_org)
            f_e_fun_raw = torch.zeros_like(n_exc)
            f_fun_o = torch.zeros_like(n_fun)

        # ---- 7. Tree-internal redistribution (root <-> sapwood <-> heartwood <-> foliage) ----
        if self.ablation.single_vegetation_pool:
            # Collapse internal tree transfers: root directly feeds sapwood/foliage evenly, no heartwood distinction
            f_root_sap = n_root * rate_to_frac(torch.tensor(0.25, dtype=dt.dtype, device=dt.device))
            f_root_exud = torch.zeros_like(n_root)
            f_sap_heart = torch.zeros_like(n_sap)
            f_heart_sap = torch.zeros_like(n_heart)
            f_sap_fol = n_sap * rate_to_frac(torch.tensor(0.20, dtype=dt.dtype, device=dt.device))
            f_fol_sap = n_fol * rate_to_frac(torch.tensor(0.10, dtype=dt.dtype, device=dt.device))
        else:
            tree_in = torch.cat(
                [
                    k_soil.unsqueeze(-1),
                    moisture.unsqueeze(-1),
                    torch.log1p(t_yr.clamp(min=0.0)).unsqueeze(-1),
                    sp_emb,
                ],
                dim=-1,
            )
            tree_raw = self.tree_net(tree_in)
            hw_bias = self.priors.heartwood_pref(species_idx.clamp(0, self.config.num_species - 1)).squeeze(-1)
            k_root_sap = F.softplus(tree_raw[..., 0]) * 0.5
            k_sap_heart = F.softplus(tree_raw[..., 1] + hw_bias) * 0.35
            k_heart_sap = F.softplus(tree_raw[..., 2]) * 0.1
            k_sap_fol = F.softplus(tree_raw[..., 3]) * 0.45
            k_fol_sap = F.softplus(tree_raw[..., 4]) * 0.25
            k_root_exud = F.softplus(tree_raw[..., 5]) * 0.08

            # Donor-normalized outflows per tree node
            r_tot_root = k_root_sap + k_root_exud + eps
            root_out_frac = rate_to_frac(r_tot_root)
            f_root_sap = n_root * root_out_frac * (k_root_sap / r_tot_root)
            f_root_exud = n_root * root_out_frac * (k_root_exud / r_tot_root)

            r_tot_sap = k_sap_heart + k_sap_fol + eps
            sap_out_frac = rate_to_frac(r_tot_sap)
            f_sap_heart = n_sap * sap_out_frac * (k_sap_heart / r_tot_sap)
            f_sap_fol = n_sap * sap_out_frac * (k_sap_fol / r_tot_sap)

            f_heart_sap = n_heart * rate_to_frac(k_heart_sap)
            f_fol_sap = n_fol * rate_to_frac(k_fol_sap)

        # ---- 8. Litter recycling (foliage -> litter) ----
        lit_in = torch.cat(
            [season_sin.unsqueeze(-1), season_cos.unsqueeze(-1), temp.unsqueeze(-1), ft_emb],
            dim=-1,
        )
        k_fol_lit = F.softplus(self.litter_net(lit_in).squeeze(-1)) * 0.4
        f_fol_lit_raw = n_fol * rate_to_frac(k_fol_lit)

        # Ensure donor-limit on foliage (f_fol_sap + f_fol_lit <= n_fol)
        fol_out_sum = f_fol_sap + f_fol_lit_raw + eps
        fol_scale = torch.clamp(n_fol / fol_out_sum, max=1.0)
        f_fol_sap = f_fol_sap * fol_scale
        f_fol_lit = f_fol_lit_raw * fol_scale

        # ---- 9. Hydrological export (Eq. 13: dissolved & particulate) ----
        hydro_in = torch.stack([doc, precip, runoff, erosion], dim=-1)
        hydro_raw = self.hydro_net(hydro_in)
        prior_base = F.softplus(self.priors.hydro_prior_log_rate) * 0.02
        k_stream_d = (prior_base + F.softplus(hydro_raw[..., 0]) * 0.05) * (1.0 + 0.2 * F.softplus(runoff))
        if self.ablation.split_hydrological_export:
            k_stream_p = (prior_base + F.softplus(hydro_raw[..., 1]) * 0.02) * (
                1.0 + 0.3 * F.softplus(erosion)
            )
            f_stream_d_raw = n_sw * rate_to_frac(k_stream_d)
            f_stream_p_org_raw = n_org * rate_to_frac(k_stream_p)
            f_stream_p_exc_raw = n_exc * rate_to_frac(k_stream_p * 0.5)
        else:
            # Combined hydrological export ablation
            f_stream_d_raw = n_sw * rate_to_frac(k_stream_d)
            f_stream_p_org_raw = torch.zeros_like(n_org)
            f_stream_p_exc_raw = torch.zeros_like(n_exc)

        # ---- Enforce strict donor limits on every multi-outflow pool ----
        # Organic pool outflows: f_o_e, f_o_fun, f_stream_p_org
        org_out_sum = f_o_e_raw + f_o_fun_raw + f_stream_p_org_raw + eps
        org_scale = torch.clamp(n_org / org_out_sum, max=1.0)
        f_o_e = f_o_e_raw * org_scale
        f_o_fun = f_o_fun_raw * org_scale
        f_stream_p_org = f_stream_p_org_raw * org_scale

        # Exchangeable pool outflows: f_e_fes, f_e_sw, f_e_root, f_e_fun, f_stream_p_exc
        exc_out_sum = f_e_fes_raw + f_e_sw_raw + f_e_root_raw + f_e_fun_raw + f_stream_p_exc_raw + eps
        exc_scale = torch.clamp(n_exc / exc_out_sum, max=1.0)
        f_e_fes = f_e_fes_raw * exc_scale
        f_e_sw = f_e_sw_raw * exc_scale
        f_e_root = f_e_root_raw * exc_scale
        f_e_fun = f_e_fun_raw * exc_scale
        f_stream_p_exc = f_stream_p_exc_raw * exc_scale

        # Soilwater pool outflows: f_sw_e, f_stream_d
        sw_out_sum = f_sw_e_raw + f_stream_d_raw + eps
        sw_scale = torch.clamp(n_sw / sw_out_sum, max=1.0)
        f_sw_e = f_sw_e_raw * sw_scale
        f_stream_d = f_stream_d_raw * sw_scale
        f_stream_p = f_stream_p_org + f_stream_p_exc

        # ---- Assemble next-step pools (exact internal mass balance) ----
        # External input I_t goes to canopy/organic; management removal O_mgmt removes proportionally from wood/organic
        i_t = external_input if external_input is not None else torch.zeros_like(n_can)
        o_mgmt = management_removal if management_removal is not None else torch.zeros_like(n_can)

        n_can_next = n_can - f_can_out + 0.6 * i_t
        n_lit_next = n_lit + f_can_lit + f_fol_lit - f_lit_o
        n_org_next = n_org + f_can_tf + f_lit_o + f_fun_o - f_o_e - f_o_fun - f_stream_p_org + 0.4 * i_t
        n_exc_next = (
            n_exc
            + f_o_e
            + f_fes_e
            + f_sw_e
            + f_root_exud
            - f_e_fes
            - f_e_sw
            - f_e_root
            - f_e_fun
            - f_stream_p_exc
        )
        n_fes_next = n_fes + f_e_fes - f_fes_e
        n_sw_next = n_sw + f_e_sw - f_sw_e - f_stream_d
        n_root_next = n_root + f_e_root - f_root_sap - f_root_exud
        n_sap_next = n_sap + f_root_sap + f_heart_sap + f_fol_sap - f_sap_heart - f_sap_fol
        n_heart_next = n_heart + f_sap_heart - f_heart_sap
        n_fol_next = n_fol + f_can_fol + f_sap_fol - f_fol_sap - f_fol_lit
        n_fun_next = n_fun + f_o_fun + f_e_fun - f_fun_o

        # Apply explicit management removal (e.g. wood fuel harvest) across internal pools if non-zero
        internal_next = torch.stack(
            [
                n_can_next,
                n_lit_next,
                n_org_next,
                n_exc_next,
                n_fes_next,
                n_sw_next,
                n_root_next,
                n_sap_next,
                n_heart_next,
                n_fol_next,
                n_fun_next,
            ],
            dim=-1,
        ).clamp(min=0.0)

        if management_removal is not None and (o_mgmt > 0).any():
            tot_int = internal_next.sum(dim=-1, keepdim=True).clamp(min=eps)
            remove_frac = (o_mgmt.unsqueeze(-1) / tot_int).clamp(min=0.0, max=0.9999)
            internal_next = internal_next * (1.0 - remove_frac)

        n_next = torch.cat(
            [internal_next, f_stream_d.unsqueeze(-1), f_stream_p.unsqueeze(-1)],
            dim=-1,
        )

        aux = {
            "F_can_lit": f_can_lit + f_can_tf,
            "F_O_E": f_o_e,
            "F_E_FES": f_e_fes,
            "F_E_root": f_e_root,
            "F_root_wood": f_root_sap,
            "F_lit_O": f_lit_o,
            "F_fol_lit": f_fol_lit,
            "F_stream_d": f_stream_d,
            "F_stream_p": f_stream_p,
            "F_stream": f_stream_d + f_stream_p,
            "C_F": c_f,
            "rho_F": rho_f,
            "chi_Cs": chi_cs,
            "uptake_sensitivity": uptake_sensitivity,
            "alpha_K": alpha_k.expand_as(dt),
            "p_can": p_can,
            "uptake_log_scale": uptake_log_scale,
        }
        return n_next, aux


class ObservationFactorModel(nn.Module):
    """Support-aware observation factors H_j(N, b, lambda) and censored likelihood (Eq. 14-15).

    Supports:
    - areal_inventory (Bq/m^2): H = lambda * N / A_g
    - tissue_concentration (Bq/kg): H = lambda * N / M_dry when biomass is available;
      otherwise uses a dedicated concentration factor so incompatible supports are never conflated.
    - exchangeable_frac: H = N_E / (N_E + N_F + N_sw + N_org)
    - flux (Bq/m^2/yr): H = lambda * F / (A_g * dt)
    - o_layer_frac: H = N_O / (N_O + N_E + N_F + N_sw)
    - migration_center (cm) & relaxation_depth (cm): soil depth profile mapping from O/E/F partition
    - soilwater_conc (Bq/L) & fungal_conc (Bq/kg)
    - Left-censored Tobit likelihood for values < LOD (Eq. 15).
    """

    def __init__(self, config: CsBELIEFConfig) -> None:
        super().__init__()
        self.config = config
        # Learned log-observation noise per measurement type (used when reported sigma_i is absent)
        self.default_log_sigma = nn.Parameter(torch.full((config.num_measurement_types,), 0.3))

        # Dedicated concentration-support scaling when dry biomass M_dry is unavailable
        # Initialized near radioecological -log(M_dry) priors (kg/m^2) per compartment:
        # [canopy, litter, organic, exch, FES, soilwater, root, sapwood, heartwood, foliage, fungi, sd, sp]
        init_conc_offset = torch.tensor(
            [-0.8, -0.5, -1.2, -3.2, -4.0, -3.5, -1.2, -2.5, -3.5, -1.0, -3.5, 0.0, 0.0],
            dtype=torch.float32,
        )
        self.conc_scale_per_comp = nn.Parameter(init_conc_offset)
        self.conc_slope_per_comp = nn.Parameter(torch.ones(config.num_compartments))

        # Soil vertical migration profile mapping (O-layer vs mineral E/F -> migration center & relaxation depth)
        self.mig_center_net = nn.Sequential(
            nn.Linear(4, 32),  # [frac_O, frac_E, frac_F, log1p(t_yr)]
            nn.GELU(),
            nn.Linear(32, 2),  # [log_migration_center_cm, log_relaxation_depth_cm]
        )
        with torch.no_grad():
            self.mig_center_net[-1].bias.copy_(torch.tensor([1.0, 1.1]))

        # Dissolved concentration conversion (m^3 water per m^2 soil column -> Bq/L)
        self.log_water_vol_l_m2 = nn.Parameter(torch.tensor(math.log(50.0)))

    def predict_observation(
        self,
        atoms: torch.Tensor,
        compartment_idx: torch.Tensor,
        meas_type_idx: torch.Tensor,
        isotope_idx: torch.Tensor,
        biomass_log: torch.Tensor,
        has_biomass: torch.Tensor,
        dt_yr: torch.Tensor,
        t_yr: torch.Tensor,
        flux_val: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map latent atom state (..., 13) to predicted observation mean in native target space.

        - Activity / inventory / concentration / flux / depth targets are returned in log space: log(H + eps)
        - Fractional targets (exchangeable_frac, o_layer_frac) are returned on linear [0, 1] scale.
        """
        eps = self.config.log_eps
        # Gather target compartment atom inventory
        c_idx = compartment_idx.clamp(0, NUM_COMPARTMENTS - 1)
        n_c = torch.gather(atoms, dim=-1, index=c_idx.unsqueeze(-1)).squeeze(-1).clamp(min=0.0)

        # Isotope-specific activity conversion A = lambda * N (Bq/m^2)
        lam_137 = decay_constant_sec(137) * ATOM_SCALE
        lam_134 = decay_constant_sec(134) * ATOM_SCALE
        lam_eff = torch.where(isotope_idx == 1, torch.full_like(n_c, lam_134), torch.full_like(n_c, lam_137))
        act_m2 = n_c * lam_eff  # Bq / m^2
        log_act_m2 = torch.log(act_m2 + eps)

        # 1. Tissue concentration (Bq/kg): use measured biomass when available, else concentration factor
        m_dry = torch.exp(biomass_log.clamp(-10.0, 10.0))
        log_conc_with_bio = torch.log(act_m2 / m_dry.clamp(min=1e-6) + eps)
        comp_slope = self.conc_slope_per_comp[c_idx]
        comp_bias = self.conc_scale_per_comp[c_idx]
        log_conc_no_bio = comp_slope * log_act_m2 + comp_bias
        log_tissue_conc = torch.where(has_biomass > 0.5, log_conc_with_bio, log_conc_no_bio)

        # 2. Exchangeable fraction: N_E / (N_E + N_F + N_sw + N_org)
        n_org = atoms[..., COMPARTMENT_TO_IDX["organic"]].clamp(min=0.0)
        n_exc = atoms[..., COMPARTMENT_TO_IDX["exch"]].clamp(min=0.0)
        n_fes = atoms[..., COMPARTMENT_TO_IDX["FES"]].clamp(min=0.0)
        n_sw = atoms[..., COMPARTMENT_TO_IDX["soilwater"]].clamp(min=0.0)
        soil_tot = (n_org + n_exc + n_fes + n_sw).clamp(min=eps)
        exch_frac = n_exc / soil_tot
        o_layer_frac = n_org / soil_tot

        # 3. Flux (Bq/m^2/yr)
        if flux_val is not None:
            flux_act = flux_val.clamp(min=0.0) * lam_eff / dt_yr.clamp(min=1e-4)
        else:
            flux_act = act_m2 / dt_yr.clamp(min=1e-4)
        log_flux = torch.log(flux_act + eps)

        # 4. Soil profile depth endpoints (migration center & relaxation depth in log-cm)
        frac_f = n_fes / soil_tot
        prof_in = torch.stack(
            [o_layer_frac, exch_frac, frac_f, torch.log1p(t_yr.clamp(min=0.0))],
            dim=-1,
        )
        prof_out = self.mig_center_net(prof_in)
        log_mig_center = prof_out[..., 0]
        log_relax_depth = prof_out[..., 1]

        # 5. Soilwater concentration (Bq/L)
        water_vol = torch.exp(self.log_water_vol_l_m2).clamp(min=1.0, max=5000.0)
        sw_act_m2 = n_sw * lam_eff
        log_sw_conc = torch.log(sw_act_m2 / water_vol + eps)

        # Select prediction according to measurement type m_i
        pred = log_act_m2
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["tissue_concentration"], log_tissue_conc, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["fungal_conc"], log_tissue_conc, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"], exch_frac, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["o_layer_frac"], o_layer_frac, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["flux"], log_flux, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["migration_center"], log_mig_center, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["relaxation_depth"], log_relax_depth, pred)
        pred = torch.where(meas_type_idx == MEASUREMENT_TYPE_TO_IDX["soilwater_conc"], log_sw_conc, pred)
        return pred

    def get_observation_sigma(
        self,
        meas_type_idx: torch.Tensor,
        reported_sigma: torch.Tensor,
        has_sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Return observation noise std combining reported uncertainty and learned floor."""
        learned = F.softplus(self.default_log_sigma[meas_type_idx.clamp(0, self.config.num_measurement_types - 1)]) + 0.05
        # Keep fractional targets on a tighter scale
        is_frac = (meas_type_idx == MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"]) | (
            meas_type_idx == MEASUREMENT_TYPE_TO_IDX["o_layer_frac"]
        )
        learned = torch.where(is_frac, learned * 0.25, learned)
        rep = reported_sigma.clamp(min=0.02)
        return torch.where(has_sigma > 0.5, torch.sqrt(rep * rep + 0.1 * learned * learned), learned)

    @staticmethod
    def observation_nll(
        y_obs: torch.Tensor,
        mu_pred: torch.Tensor,
        sigma_pred: torch.Tensor,
        is_censored: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Gaussian NLL for uncensored records and left-censored Tobit NLL (Eq. 15) for <LOD.

        Eq. (15): L_cens = -log Phi((log LOD - mu_y) / sigma_y)
        where y_obs holds log(LOD) when is_censored == 1.
        """
        sigma = sigma_pred.clamp(min=1e-3)
        # Uncensored Gaussian NLL
        nll_unc = 0.5 * math.log(2.0 * math.pi) + torch.log(sigma) + 0.5 * ((y_obs - mu_pred) / sigma) ** 2

        # Left-censored Tobit NLL: -log Phi(z) using numerically stable log_ndtr
        z_lod = (y_obs - mu_pred) / sigma
        nll_cens = -torch.special.log_ndtr(z_lod).clamp(min=-50.0)

        loss = torch.where(is_censored > 0.5, nll_cens, nll_unc)
        valid = mask.to(loss.dtype)
        return (loss * valid).sum() / valid.sum().clamp(min=1.0)
