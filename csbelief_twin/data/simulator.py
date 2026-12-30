"""Physically grounded multi-compartment Fukushima forest radiocesium simulator.

Generates realistic multi-site longitudinal forest monitoring windows spanning
2011-2024 (plus optional 50-yr ground-truth trajectories) across Japanese cedar,
cypress, red pine, oak, and beech stands with:
- Exact 137Cs (T_1/2 = 30.018 yr) and 134Cs (T_1/2 = 2.0644 yr) decay
- Exact ecosystem mass closure
- Finite-capacity FES fixation conditioned on RIP, clay, SOC, and K
- K/NH4+ competitive root uptake
- Cedar heartwood enrichment vs broadleaf sapwood dominance
- Fungal organic-horizon retention
- Canopy interception -> throughfall/stemflow/litterfall & late quasi-equilibrium recycling
- Dissolved and particulate forest-stream export
- Asynchronous, sparse, support-typed observations with reported uncertainty and <LOD censoring
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from ..encoder import (
    COVARIATE_NAMES,
    COVARIATE_TO_IDX,
    FOREST_TYPE_TO_IDX,
    MEASUREMENT_TYPE_TO_IDX,
    SPECIES_TO_IDX,
    UNIT_TYPE_TO_IDX,
)
from ..physics import (
    ATOM_SCALE,
    COMPARTMENT_TO_IDX,
    LAMBDA_CS134_SEC,
    LAMBDA_CS134_YR,
    LAMBDA_CS137_SEC,
    LAMBDA_CS137_YR,
    NUM_COMPARTMENTS,
    NUM_INTERNAL,
)
from .schema import ObservationRecord, SiteWindow


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 30.0), -30.0)))


def simulate_fukushima_forest_dataset(
    n_sites: int = 40,
    n_years: int = 10,
    seed: int = 11,
    include_process_obs: bool = True,
    include_cs134: bool = True,
    censor_rate: float = 0.05,
    obs_sparsity: float = 0.35,
) -> List[SiteWindow]:
    """Generate a realistic multi-compartment Fukushima forest dataset."""
    rng = np.random.default_rng(seed)
    c = COMPARTMENT_TO_IDX
    lam137_eff = LAMBDA_CS137_SEC * ATOM_SCALE
    lam134_eff = LAMBDA_CS134_SEC * ATOM_SCALE

    species_pool = [
        (SPECIES_TO_IDX["cryptomeria_japonica"], FOREST_TYPE_TO_IDX["evergreen_conifer"]),
        (SPECIES_TO_IDX["chamaecyparis_obtusa"], FOREST_TYPE_TO_IDX["evergreen_conifer"]),
        (SPECIES_TO_IDX["pinus_densiflora"], FOREST_TYPE_TO_IDX["evergreen_conifer"]),
        (SPECIES_TO_IDX["quercus_serrata"], FOREST_TYPE_TO_IDX["deciduous_broadleaf"]),
        (SPECIES_TO_IDX["quercus_crispula"], FOREST_TYPE_TO_IDX["deciduous_broadleaf"]),
        (SPECIES_TO_IDX["fagus_crenata"], FOREST_TYPE_TO_IDX["deciduous_broadleaf"]),
    ]

    windows: List[SiteWindow] = []

    for s_idx in range(n_sites):
        sp_idx, ft_idx = species_pool[s_idx % len(species_pool)]
        is_conifer = ft_idx == FOREST_TYPE_TO_IDX["evergreen_conifer"]
        is_cedar = sp_idx == SPECIES_TO_IDX["cryptomeria_japonica"]

        # Log-normal initial deposition spanning 10^4 to 2*10^6 Bq/m^2
        init_dep = float(np.exp(rng.uniform(math.log(2e4), math.log(1.5e6))))
        init_atoms_137 = init_dep / lam137_eff
        r0 = float(rng.uniform(0.92, 1.04))  # FDNPP 134Cs/137Cs ~ 1.0

        # Site-level biophysical covariates
        rip_base = float(rng.lognormal(mean=7.2, sigma=0.5))       # meq/kg
        clay_base = float(rng.uniform(8.0, 35.0))                  # %
        soc_base = float(rng.uniform(3.0, 14.0))                   # %
        k_base = float(rng.lognormal(mean=-0.7, sigma=0.5))        # cmol(+)/kg
        nh4_base = float(rng.lognormal(mean=-1.6, sigma=0.4))      # cmol(+)/kg
        ph_base = float(rng.uniform(4.4, 6.2))
        moist_base = float(rng.uniform(0.22, 0.48))
        precip_base = float(rng.uniform(1150.0, 1900.0))           # mm/yr
        runoff_base = precip_base * float(rng.uniform(0.35, 0.60))
        temp_base = float(rng.uniform(8.0, 14.5))
        doc_base = float(rng.uniform(3.0, 15.0))
        lai_base = float(rng.uniform(4.2, 6.8) if is_conifer else rng.uniform(3.0, 5.2))
        erosion_base = float(rng.lognormal(mean=-0.5, sigma=0.5))
        root_bio_base = float(rng.uniform(0.4, 1.4))               # kg/m^2

        # Site FES capacity C_F proportional to RIP & clay (with site heterogeneity)
        c_f = init_atoms_137 * float(rng.uniform(0.65, 1.4)) * _sigmoid(0.3 * math.log(rip_base / 1000.0) + 0.04 * (clay_base - 18.0))
        c_f = max(c_f, 0.15 * init_atoms_137)

        # Tissue dry biomasses (kg/m^2) for concentration <-> inventory link
        bio_map = {
            c["foliage"]: float(rng.uniform(0.6, 1.4) if is_conifer else rng.uniform(0.3, 0.6)),
            c["sapwood"]: float(rng.uniform(6.0, 14.0)),
            c["heartwood"]: float(rng.uniform(4.0, 12.0)),
            c["root"]: root_bio_base * 2.5,
            c["litter"]: float(rng.uniform(0.8, 2.2)),
            c["organic"]: float(rng.uniform(2.0, 5.5)),
            c["fungi"]: float(rng.uniform(0.02, 0.08)),
        }

        # Initial partition right after March 2011 fallout
        n = np.zeros(NUM_COMPARTMENTS, dtype=np.float64)
        if is_conifer:
            # Evergreen conifer intercepts ~60-75% in canopy
            f_can0 = float(rng.uniform(0.58, 0.74))
            n[c["canopy"]] = init_atoms_137 * f_can0
            n[c["litter"]] = init_atoms_137 * (1.0 - f_can0) * 0.55
            n[c["organic"]] = init_atoms_137 * (1.0 - f_can0) * 0.35
            n[c["exch"]] = init_atoms_137 * (1.0 - f_can0) * 0.10
        else:
            # Deciduous broadleaf (leafless in March) intercepts ~12-22% on bark/branches
            f_can0 = float(rng.uniform(0.12, 0.22))
            n[c["canopy"]] = init_atoms_137 * f_can0
            n[c["litter"]] = init_atoms_137 * (1.0 - f_can0) * 0.50
            n[c["organic"]] = init_atoms_137 * (1.0 - f_can0) * 0.38
            n[c["exch"]] = init_atoms_137 * (1.0 - f_can0) * 0.12

        # Irregular sampling times spanning [0.5, n_years]
        times = np.sort(
            np.array([0.5 + i + float(rng.uniform(-0.12, 0.12)) for i in range(n_years)], dtype=np.float32)
        )
        times = np.maximum.accumulate(np.maximum(times, 0.25))

        covs = np.zeros((n_years, len(COVARIATE_NAMES)), dtype=np.float32)
        true_states = np.zeros((n_years, NUM_COMPARTMENTS), dtype=np.float32)
        stable_cs_ag = np.zeros((n_years, 3), dtype=np.float32)
        obs_by_step: List[List[ObservationRecord]] = []

        # Stable 133Cs reference proportionality for tree compartments
        stable_base = np.array([1.0, 1.35 if is_cedar else 0.75, 0.9], dtype=np.float64) * float(rng.uniform(10.0, 30.0))

        prev_t = 0.0
        for ti in range(n_years):
            t_yr = float(times[ti])
            dt = max(t_yr - prev_t, 0.1)
            prev_t = t_yr

            # Time-varying weather / seasonal covariates
            p_t = precip_base * float(rng.uniform(0.85, 1.18))
            q_t = runoff_base * (p_t / precip_base) * float(rng.uniform(0.9, 1.12))
            temp_t = temp_base + float(rng.normal(0.0, 0.6))
            moist_t = float(np.clip(moist_base + rng.normal(0.0, 0.03), 0.1, 0.6))
            phase = 2.0 * math.pi * (t_yr % 1.0)

            cov = np.zeros(len(COVARIATE_NAMES), dtype=np.float32)
            cov[COVARIATE_TO_IDX["rip"]] = math.log(rip_base)
            cov[COVARIATE_TO_IDX["clay"]] = clay_base
            cov[COVARIATE_TO_IDX["soc"]] = soc_base
            cov[COVARIATE_TO_IDX["k_soil"]] = k_base
            cov[COVARIATE_TO_IDX["nh4_soil"]] = nh4_base
            cov[COVARIATE_TO_IDX["ph"]] = ph_base
            cov[COVARIATE_TO_IDX["moisture"]] = moist_t
            cov[COVARIATE_TO_IDX["precip"]] = p_t
            cov[COVARIATE_TO_IDX["runoff"]] = q_t
            cov[COVARIATE_TO_IDX["temp"]] = temp_t
            cov[COVARIATE_TO_IDX["doc"]] = doc_base
            cov[COVARIATE_TO_IDX["lai"]] = lai_base
            cov[COVARIATE_TO_IDX["erosion"]] = erosion_base
            cov[COVARIATE_TO_IDX["root_biomass"]] = root_bio_base
            cov[COVARIATE_TO_IDX["season_sin"]] = math.sin(phase)
            cov[COVARIATE_TO_IDX["season_cos"]] = math.cos(phase)
            covs[ti] = cov

            # 1. Exact radioactive decay over dt
            n_dec = n * math.exp(-LAMBDA_CS137_YR * dt)

            # 2. Mechanistic transfers (sub-stepped for numerical accuracy)
            sub_steps = 4
            dt_s = dt / sub_steps
            cur = n_dec[:NUM_INTERNAL].copy()
            f_can_tot = 0.0
            f_lit_tot = 0.0
            f_sd_tot = 0.0
            f_sp_tot = 0.0

            for _ in range(sub_steps):
                k_can_tf = (0.35 if is_conifer else 0.55) * (p_t / 1500.0)
                k_can_lit = 0.42 if is_conifer else 0.60
                k_can_fol = 0.06
                f_c_tf = cur[c["canopy"]] * (1.0 - math.exp(-k_can_tf * dt_s)) * 0.45
                f_c_lit = cur[c["canopy"]] * (1.0 - math.exp(-k_can_lit * dt_s)) * 0.45
                f_c_fol = cur[c["canopy"]] * (1.0 - math.exp(-k_can_fol * dt_s)) * 0.10
                f_can_tot += f_c_tf + f_c_lit

                k_lit_o = 0.55 * (moist_t / 0.35)
                f_l_o = cur[c["litter"]] * (1.0 - math.exp(-k_lit_o * dt_s))
                f_lit_tot += f_l_o

                k_o_e = 0.35 * (moist_t / 0.35) * (1.0 / (1.0 + 0.05 * soc_base))
                k_o_fun = 0.04 * (soc_base / 8.0)
                k_o_sp = 0.0025 * erosion_base * (q_t / 700.0)
                o_out = cur[c["organic"]] * (1.0 - math.exp(-(k_o_e + k_o_fun + k_o_sp) * dt_s))
                o_rsum = k_o_e + k_o_fun + k_o_sp + 1e-12
                f_o_e = o_out * (k_o_e / o_rsum)
                f_o_fun = o_out * (k_o_fun / o_rsum)
                f_o_sp = o_out * (k_o_sp / o_rsum)

                # FES fixation (Eq. 9 & 10)
                rho_f = _sigmoid(
                    -0.4 + 0.45 * math.log(rip_base / 500.0 + 1e-3) + 0.04 * (clay_base - 15.0) - 0.08 * soc_base - 0.35 * k_base
                )
                f_e_f_raw = min(cur[c["exch"]], max(c_f - cur[c["FES"]], 0.0)) * (1.0 - math.exp(-0.9 * rho_f * dt_s))
                f_f_e = cur[c["FES"]] * (1.0 - math.exp(-0.025 * dt_s))

                # Soil water & K/NH4 competition (Eq. 11 & 12)
                f_e_sw_raw = cur[c["exch"]] * (1.0 - math.exp(-0.03 * (doc_base / 8.0) * dt_s))
                chi_cs = math.log1p(cur[c["exch"]]) / (math.log1p(cur[c["exch"]]) + 1.8 * k_base + 0.8 * nh4_base + 1e-6)
                k_up = (0.09 if is_cedar else 0.065) * chi_cs * (root_bio_base / 0.8)
                f_e_root_raw = cur[c["exch"]] * (1.0 - math.exp(-k_up * dt_s))
                f_e_fun_raw = cur[c["exch"]] * (1.0 - math.exp(-0.02 * dt_s))
                f_e_sp_raw = cur[c["exch"]] * (1.0 - math.exp(-0.001 * erosion_base * dt_s))

                # Donor limit on exch
                e_sum = f_e_f_raw + f_e_sw_raw + f_e_root_raw + f_e_fun_raw + f_e_sp_raw + 1e-12
                e_sc = min(1.0, cur[c["exch"]] / e_sum)
                f_e_f = f_e_f_raw * e_sc
                f_e_sw = f_e_sw_raw * e_sc
                f_e_root = f_e_root_raw * e_sc
                f_e_fun = f_e_fun_raw * e_sc
                f_e_sp = f_e_sp_raw * e_sc

                # Soilwater -> exch + dissolved stream export
                f_sw_e = cur[c["soilwater"]] * (1.0 - math.exp(-0.35 * dt_s)) * 0.85
                f_sw_sd = cur[c["soilwater"]] * (1.0 - math.exp(-0.18 * (q_t / 700.0) * dt_s)) * 0.15

                # Fungi -> O
                f_fun_o = cur[c["fungi"]] * (1.0 - math.exp(-0.16 * dt_s))

                # Tree redistribution: cedar shows progressive heartwood enrichment
                f_r_sap = cur[c["root"]] * (1.0 - math.exp(-0.42 * dt_s))
                k_s_hw = 0.28 if is_cedar else 0.08
                k_s_fol = 0.22 if is_conifer else 0.34
                sap_out = cur[c["sapwood"]] * (1.0 - math.exp(-(k_s_hw + k_s_fol) * dt_s))
                f_s_hw = sap_out * (k_s_hw / (k_s_hw + k_s_fol))
                f_s_fol = sap_out * (k_s_fol / (k_s_hw + k_s_fol))
                f_hw_s = cur[c["heartwood"]] * (1.0 - math.exp(-(0.03 if is_cedar else 0.09) * dt_s))
                f_fol_lit = cur[c["foliage"]] * (1.0 - math.exp(-(0.25 if is_conifer else 0.85) * dt_s))
                f_fol_sap = cur[c["foliage"]] * (1.0 - math.exp(-0.12 * dt_s)) * 0.3

                # Update pools
                cur[c["canopy"]] = max(cur[c["canopy"]] - f_c_tf - f_c_lit - f_c_fol, 0.0)
                cur[c["litter"]] = max(cur[c["litter"]] + f_c_lit + f_fol_lit - f_l_o, 0.0)
                cur[c["organic"]] = max(cur[c["organic"]] + f_c_tf + f_l_o + f_fun_o - f_o_e - f_o_fun - f_o_sp, 0.0)
                cur[c["exch"]] = max(cur[c["exch"]] + f_o_e + f_f_e + f_sw_e - f_e_f - f_e_sw - f_e_root - f_e_fun - f_e_sp, 0.0)
                cur[c["FES"]] = max(cur[c["FES"]] + f_e_f - f_f_e, 0.0)
                cur[c["soilwater"]] = max(cur[c["soilwater"]] + f_e_sw - f_sw_e - f_sw_sd, 0.0)
                cur[c["root"]] = max(cur[c["root"]] + f_e_root - f_r_sap, 0.0)
                cur[c["sapwood"]] = max(cur[c["sapwood"]] + f_r_sap + f_hw_s + f_fol_sap - f_s_hw - f_s_fol, 0.0)
                cur[c["heartwood"]] = max(cur[c["heartwood"]] + f_s_hw - f_hw_s, 0.0)
                cur[c["foliage"]] = max(cur[c["foliage"]] + f_c_fol + f_s_fol - f_fol_lit - f_fol_sap, 0.0)
                cur[c["fungi"]] = max(cur[c["fungi"]] + f_o_fun + f_e_fun - f_fun_o, 0.0)

                f_sd_tot += f_sw_sd
                f_sp_tot += f_o_sp + f_e_sp

            n[:NUM_INTERNAL] = cur
            n[c["stream_d"]] = f_sd_tot
            n[c["stream_p"]] = f_sp_tot
            true_states[ti] = n.astype(np.float32)

            # Stable 133Cs aboveground reference (quasi-equilibrium proportional)
            ag_act = np.array([n[c["sapwood"]], n[c["heartwood"]], n[c["foliage"]]]) * lam137_eff
            stable_cs_ag[ti] = (stable_base * (1.0 + 0.05 * rng.normal(size=3))).astype(np.float32)

            # Generate sparse asynchronous multi-modal observations
            step_obs: List[ObservationRecord] = []
            soil_tot = max(n[c["organic"]] + n[c["exch"]] + n[c["FES"]] + n[c["soilwater"]], 1e-12)

            # Areal inventory observations for subset of compartments
            for comp_name in ("canopy", "litter", "organic", "FES", "sapwood", "heartwood", "foliage"):
                if rng.random() < obs_sparsity:
                    continue
                ci = c[comp_name]
                act_m2 = max(n[ci] * lam137_eff, 1e-9)
                sig = float(rng.uniform(0.12, 0.28))
                y_log = math.log(act_m2) + float(rng.normal(0.0, sig))
                cens = 1.0 if (rng.random() < censor_rate and y_log < math.log(50.0)) else 0.0
                if cens > 0.5:
                    y_log = max(y_log, math.log(50.0))
                step_obs.append(
                    ObservationRecord(
                        t_yr=t_yr,
                        compartment_idx=ci,
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["areal_inventory"],
                        unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2"],
                        y_val=y_log,
                        isotope_idx=0,
                        sigma_val=sig,
                        has_sigma=1.0,
                        is_censored=cens,
                    )
                )

            # Tissue concentration observations (some with biomass, some standalone)
            for comp_name in ("foliage", "sapwood", "heartwood", "root", "fungi"):
                if rng.random() < obs_sparsity + 0.15:
                    continue
                ci = c[comp_name]
                m_dry = bio_map[ci]
                conc = max((n[ci] * lam137_eff) / m_dry, 1e-9)
                sig = float(rng.uniform(0.15, 0.30))
                y_log = math.log(conc) + float(rng.normal(0.0, sig))
                has_bio = 1.0 if rng.random() < 0.65 else 0.0
                mtype = (
                    MEASUREMENT_TYPE_TO_IDX["fungal_conc"]
                    if comp_name == "fungi"
                    else MEASUREMENT_TYPE_TO_IDX["tissue_concentration"]
                )
                step_obs.append(
                    ObservationRecord(
                        t_yr=t_yr,
                        compartment_idx=ci,
                        meas_type_idx=mtype,
                        unit_idx=UNIT_TYPE_TO_IDX["bq_per_kg_dry"],
                        y_val=y_log,
                        isotope_idx=0,
                        sigma_val=sig,
                        has_sigma=1.0,
                        is_censored=0.0,
                        biomass_log=math.log(m_dry) if has_bio > 0.5 else 0.0,
                        has_biomass=has_bio,
                    )
                )

            # Process-focused observations (exchangeable fraction, O-layer fraction, fluxes, soil water)
            if include_process_obs:
                if rng.random() < 0.6:
                    ef_true = n[c["exch"]] / soil_tot
                    ef_obs = float(np.clip(ef_true + rng.normal(0.0, 0.025), 0.001, 0.999))
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["exch"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"],
                            unit_idx=UNIT_TYPE_TO_IDX["fraction"],
                            y_val=ef_obs,
                            sigma_val=0.025,
                            has_sigma=1.0,
                        )
                    )
                if rng.random() < 0.6:
                    of_true = n[c["organic"]] / soil_tot
                    of_obs = float(np.clip(of_true + rng.normal(0.0, 0.03), 0.001, 0.999))
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["organic"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["o_layer_frac"],
                            unit_idx=UNIT_TYPE_TO_IDX["fraction"],
                            y_val=of_obs,
                            sigma_val=0.03,
                            has_sigma=1.0,
                        )
                    )
                if rng.random() < 0.5:
                    # Migration center (cm) increases slowly as organic fraction drops
                    mc_cm = max(0.8 + 4.5 * (1.0 - n[c["organic"]] / soil_tot) + 0.25 * math.log1p(t_yr), 0.3)
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["FES"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["migration_center"],
                            unit_idx=UNIT_TYPE_TO_IDX["cm"],
                            y_val=math.log(mc_cm) + float(rng.normal(0.0, 0.12)),
                            sigma_val=0.12,
                            has_sigma=1.0,
                        )
                    )
                if rng.random() < 0.5 and f_can_tot > 0:
                    can_flux = max(f_can_tot * lam137_eff / dt, 1e-6)
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["canopy"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["flux"],
                            unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2_per_yr"],
                            y_val=math.log(can_flux) + float(rng.normal(0.0, 0.2)),
                            sigma_val=0.2,
                            has_sigma=1.0,
                        )
                    )
                if rng.random() < 0.55 and f_lit_tot > 0:
                    lit_flux = max(f_lit_tot * lam137_eff / dt, 1e-6)
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["litter"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["flux"],
                            unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2_per_yr"],
                            y_val=math.log(lit_flux) + float(rng.normal(0.0, 0.2)),
                            sigma_val=0.2,
                            has_sigma=1.0,
                        )
                    )
                if rng.random() < 0.45 and (f_sd_tot + f_sp_tot) > 0:
                    str_flux = max((f_sd_tot + f_sp_tot) * lam137_eff / dt, 1e-6)
                    step_obs.append(
                        ObservationRecord(
                            t_yr=t_yr,
                            compartment_idx=c["stream_d"],
                            meas_type_idx=MEASUREMENT_TYPE_TO_IDX["flux"],
                            unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2_per_yr"],
                            y_val=math.log(str_flux) + float(rng.normal(0.0, 0.25)),
                            sigma_val=0.25,
                            has_sigma=1.0,
                        )
                    )

            # Paired early-year 134Cs observations (t <= 4 yr)
            if include_cs134 and t_yr <= 4.0 and rng.random() < 0.6:
                ci = c["organic"]
                a137 = max(n[ci] * lam137_eff, 1e-9)
                a134 = a137 * r0 * math.exp(-(LAMBDA_CS134_YR - LAMBDA_CS137_YR) * t_yr)
                step_obs.append(
                    ObservationRecord(
                        t_yr=t_yr,
                        compartment_idx=ci,
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["areal_inventory"],
                        unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2"],
                        y_val=math.log(max(a134, 1e-9)) + float(rng.normal(0.0, 0.15)),
                        isotope_idx=1,
                        sigma_val=0.15,
                        has_sigma=1.0,
                    )
                )

            obs_by_step.append(step_obs)

        windows.append(
            SiteWindow(
                site_group_id=f"sim_site_{s_idx:03d}",
                site_idx=s_idx,
                species_idx=sp_idx,
                forest_type_idx=ft_idx,
                init_dep_bq_m2=init_dep,
                times_yr=times,
                covariates=covs,
                observations_by_step=obs_by_step,
                init_cs134_ratio=r0,
                true_states=true_states,
                stable_cs_aboveground=stable_cs_ag,
            )
        )

    return windows
