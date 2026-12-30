"""Method-aware evidence encoder E_phi (Section IV, Eq. 5 & Table II).

Encodes each heterogeneous observation record:
    e_i = E_phi[y_i, t_i, s_i, c_i, m_i, q_i, sigma_i, u_i]
preserving analytical method, measurement unit/support, compartment, site/species
context, reported uncertainty, and censoring status so incompatible supports
(e.g. tissue Bq/kg vs. areal Bq/m^2 vs. chemical extraction fraction) are never conflated.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from .config import CsBELIEFConfig

# Canonical covariate ordering in u_i (16 continuous covariates)
COVARIATE_NAMES: Tuple[str, ...] = (
    "rip",              # Radiocesium interception potential (meq/kg or log-scaled)
    "clay",             # Clay content (%)
    "soc",              # Soil organic carbon (%)
    "k_soil",           # Exchangeable / soil potassium (cmol(+)/kg)
    "nh4_soil",         # Soil ammonium (cmol(+)/kg)
    "ph",               # Soil pH
    "moisture",         # Soil moisture theta_w (m^3/m^3)
    "precip",           # Precipitation P (mm/yr)
    "runoff",           # Runoff Q (mm/yr)
    "temp",             # Air/soil temperature T (deg C)
    "doc",              # Dissolved organic carbon DOC (mg/L)
    "lai",              # Leaf area index LAI (m^2/m^2)
    "erosion",          # Geomorphological erosion / sediment yield index
    "root_biomass",     # Fine root biomass B_R (kg/m^2)
    "season_sin",       # Seasonal phase sin(2*pi*doy/365.25)
    "season_cos",       # Seasonal phase cos(2*pi*doy/365.25)
)
COVARIATE_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(COVARIATE_NAMES)}

# Measurement types m_i
MEASUREMENT_TYPES: Tuple[str, ...] = (
    "areal_inventory",      # Bq/m^2 -> H = lambda * N / A_g
    "tissue_concentration", # Bq/kg -> H = lambda * N / M_dry (or standalone concentration factor)
    "exchangeable_frac",    # unitless -> H = N_E / (N_E + N_F + N_other)
    "flux",                 # Bq/m^2/yr -> H = lambda * dN / (A_g * dt)
    "o_layer_frac",         # unitless -> H = N_O / (N_O + N_E + N_F + N_sw)
    "migration_center",     # cm -> vertical migration center depth
    "relaxation_depth",     # cm -> exponential relaxation depth beta
    "soilwater_conc",       # Bq/L -> dissolved 137Cs concentration
    "fungal_conc",          # Bq/kg -> mushroom activity concentration
    "stable_cs_ratio",      # Bq/ug -> 137Cs / 133Cs ratio check
)
MEASUREMENT_TYPE_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(MEASUREMENT_TYPES)}

# Unit / support descriptors q_i
UNIT_TYPES: Tuple[str, ...] = (
    "bq_per_m2",
    "bq_per_kg_dry",
    "bq_per_kg_fresh",
    "fraction",
    "bq_per_m2_per_yr",
    "cm",
    "bq_per_l",
    "unknown",
)
UNIT_TYPE_TO_IDX: Dict[str, int] = {u: i for i, u in enumerate(UNIT_TYPES)}

# Standard forest species / forest types
SPECIES_LIST: Tuple[str, ...] = (
    "unknown",
    "cryptomeria_japonica",    # Japanese cedar (heartwood-enriching)
    "chamaecyparis_obtusa",    # Japanese cypress
    "pinus_densiflora",        # Japanese red pine
    "quercus_serrata",         # Konara oak (deciduous broadleaf)
    "quercus_crispula",        # Mizunara oak
    "fagus_crenata",           # Japanese beech
    "other_conifer",
    "other_broadleaf",
    "mixed",
)
SPECIES_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(SPECIES_LIST)}

FOREST_TYPES: Tuple[str, ...] = (
    "unknown",
    "evergreen_conifer",
    "deciduous_broadleaf",
    "mixed",
)
FOREST_TYPE_TO_IDX: Dict[str, int] = {f: i for i, f in enumerate(FOREST_TYPES)}


class EvidenceEncoder(nn.Module):
    """Two-layer 128-unit GELU MLP + LayerNorm with 16-dim categorical embeddings (Sec. IV)."""

    def __init__(self, config: CsBELIEFConfig) -> None:
        super().__init__()
        self.config = config
        cat_dim = config.categorical_embed_dim

        # 16-dimensional categorical embeddings (Sec. IV)
        self.site_emb = nn.Embedding(config.num_sites, cat_dim)
        self.species_emb = nn.Embedding(config.num_species, cat_dim)
        self.forest_type_emb = nn.Embedding(config.num_forest_types, cat_dim)
        self.compartment_emb = nn.Embedding(config.num_compartments, cat_dim)
        self.meas_type_emb = nn.Embedding(config.num_measurement_types, cat_dim)
        self.unit_emb = nn.Embedding(config.num_unit_types, cat_dim)
        self.isotope_emb = nn.Embedding(2, cat_dim)  # 0: 137Cs, 1: 134Cs

        # Continuous inputs:
        # y_val (1), t_yr (1), sigma_val (1), has_sigma (1), is_censored (1),
        # biomass_log (1), has_biomass (1), covariates u_i (num_covariates)
        cont_dim = 7 + config.num_covariates
        in_dim = cont_dim + 7 * cat_dim
        hid = config.evidence_hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.LayerNorm(hid),
            nn.Linear(hid, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
        )

    def forward(
        self,
        y_val: torch.Tensor,
        t_yr: torch.Tensor,
        site_idx: torch.Tensor,
        species_idx: torch.Tensor,
        forest_type_idx: torch.Tensor,
        compartment_idx: torch.Tensor,
        meas_type_idx: torch.Tensor,
        unit_idx: torch.Tensor,
        isotope_idx: torch.Tensor,
        sigma_val: torch.Tensor,
        has_sigma: torch.Tensor,
        is_censored: torch.Tensor,
        biomass_log: torch.Tensor,
        has_biomass: torch.Tensor,
        covariates: torch.Tensor,
    ) -> torch.Tensor:
        """Encode observation tensors of arbitrary leading shape (...,) -> (..., embedding_dim)."""
        cat_feats = torch.cat(
            [
                self.site_emb(site_idx.clamp(0, self.config.num_sites - 1)),
                self.species_emb(species_idx.clamp(0, self.config.num_species - 1)),
                self.forest_type_emb(forest_type_idx.clamp(0, self.config.num_forest_types - 1)),
                self.compartment_emb(compartment_idx.clamp(0, self.config.num_compartments - 1)),
                self.meas_type_emb(meas_type_idx.clamp(0, self.config.num_measurement_types - 1)),
                self.unit_emb(unit_idx.clamp(0, self.config.num_unit_types - 1)),
                self.isotope_emb(isotope_idx.clamp(0, 1)),
            ],
            dim=-1,
        )
        cont_feats = torch.cat(
            [
                y_val.unsqueeze(-1),
                t_yr.unsqueeze(-1),
                sigma_val.unsqueeze(-1),
                has_sigma.unsqueeze(-1),
                is_censored.unsqueeze(-1),
                biomass_log.unsqueeze(-1),
                has_biomass.unsqueeze(-1),
                covariates,
            ],
            dim=-1,
        )
        x = torch.cat([cont_feats, cat_feats], dim=-1)
        return self.mlp(x)
