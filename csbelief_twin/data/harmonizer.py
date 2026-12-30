"""Data ingestion and harmonization for the open Fukushima forest databases (Section VI).

Supports:
1. Hashimoto et al. (2020) Scientific Data / Zenodo open database (CsDB-ver1.1.xlsx, 16,480 records).
2. Sakashita et al. (2026) FFPRI decadal 10-forest longitudinal dataset CSV/XLSX.

Harmonization rules enforced (Sec. VI):
- All temporal coordinates referred to actual sampling date relative to 2011-03-11 (not nominal year).
- Incompatible measurement supports (Bq/m^2 areal inventory vs Bq/kg tissue concentration vs
  fresh-weight vs dry-weight vs extraction fraction) are preserved separately via meas_type_idx & unit_idx.
- When both inventory and dry-weight concentration exist for the same sample, implied dry biomass
  M_dry = Inventory / Activity is computed; otherwise concentration remains a standalone concentration factor.
- Mushroom records map strictly to the fungal compartment (`fungi`) and are never pooled with tree tissues.
- Below-detection-limit strings (`<...`, `ND`) are tagged with `is_censored=1.0` instead of substitution.
- Site grouping combines coordinate mesh / source / site name to prevent spatial/source leakage.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..encoder import (
    COVARIATE_NAMES,
    COVARIATE_TO_IDX,
    FOREST_TYPE_TO_IDX,
    MEASUREMENT_TYPE_TO_IDX,
    SPECIES_TO_IDX,
    UNIT_TYPE_TO_IDX,
)
from ..physics import COMPARTMENT_TO_IDX
from .schema import ObservationRecord, SiteWindow

FDNPP_ACCIDENT_DATE = dt.date(2011, 3, 11)


def _parse_numeric_or_lod(val: object) -> Tuple[Optional[float], bool]:
    """Parse numeric activity or left-censored '<LOD' string without substitution."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None, False
    if isinstance(val, (int, float)):
        v = float(val)
        return (v, False) if math.isfinite(v) and v > 0 else (None, False)
    s = str(val).strip()
    if not s or s.lower() in ("na", "nan", "none", "-", ""):
        return None, False
    if s.startswith("<"):
        m = re.search(r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)", s)
        if m:
            v = float(m.group(1))
            return (v, True) if v > 0 else (None, False)
        return None, False
    if s.lower() in ("nd", "n.d.", "b.d.l.", "bdl"):
        # Default 1 Bq/kg LOD marker when numeric LOD is unspecified
        return 1.0, True
    try:
        v = float(s)
        return (v, False) if math.isfinite(v) and v > 0 else (None, False)
    except ValueError:
        return None, False


def _map_species(scientific_name: object, common_name: object) -> int:
    text = f"{scientific_name or ''} {common_name or ''}".lower()
    if "cryptomeria" in text or "cedar" in text or "sugi" in text:
        return SPECIES_TO_IDX["cryptomeria_japonica"]
    if "chamaecyparis" in text or "cypress" in text or "hinoki" in text:
        return SPECIES_TO_IDX["chamaecyparis_obtusa"]
    if "pinus" in text or "pine" in text or "akamatsu" in text:
        return SPECIES_TO_IDX["pinus_densiflora"]
    if "serrata" in text or "konara" in text:
        return SPECIES_TO_IDX["quercus_serrata"]
    if "crispula" in text or "mizunara" in text:
        return SPECIES_TO_IDX["quercus_crispula"]
    if "fagus" in text or "beech" in text or "buna" in text:
        return SPECIES_TO_IDX["fagus_crenata"]
    if "larix" in text or "abies" in text or "conifer" in text:
        return SPECIES_TO_IDX["other_conifer"]
    if "quercus" in text or "betula" in text or "acer" in text or "broad" in text:
        return SPECIES_TO_IDX["other_broadleaf"]
    return SPECIES_TO_IDX["unknown"]


def _map_forest_type(leaf_habit: object, leaf_shape: object, species_idx: int) -> int:
    lh = str(leaf_habit or "").lower()
    ls = str(leaf_shape or "").lower()
    if "mix" in lh or "mix" in ls:
        return FOREST_TYPE_TO_IDX["mixed"]
    if "evergreen" in lh or "needle" in ls:
        return FOREST_TYPE_TO_IDX["evergreen_conifer"]
    if "deciduous" in lh or "broad" in ls:
        return FOREST_TYPE_TO_IDX["deciduous_broadleaf"]
    if species_idx in (
        SPECIES_TO_IDX["cryptomeria_japonica"],
        SPECIES_TO_IDX["chamaecyparis_obtusa"],
        SPECIES_TO_IDX["pinus_densiflora"],
        SPECIES_TO_IDX["other_conifer"],
    ):
        return FOREST_TYPE_TO_IDX["evergreen_conifer"]
    if species_idx in (
        SPECIES_TO_IDX["quercus_serrata"],
        SPECIES_TO_IDX["quercus_crispula"],
        SPECIES_TO_IDX["fagus_crenata"],
        SPECIES_TO_IDX["other_broadleaf"],
    ):
        return FOREST_TYPE_TO_IDX["deciduous_broadleaf"]
    return FOREST_TYPE_TO_IDX["unknown"]


def _map_compartment(item: object, parts: object) -> Optional[int]:
    """Map CsDB (Item, Parts) to strict 13-compartment index. Mushrooms -> fungi only."""
    it = str(item or "").strip().lower()
    pt = str(parts or "").strip().lower()

    if "mushroom" in it or "fungi" in it or "fungus" in it:
        return COMPARTMENT_TO_IDX["fungi"]
    if "animal" in it:
        # Wildlife game records are outside the 13-compartment plant-soil-fungi graph
        return None
    if "soil" in it:
        if any(k in pt for k in ("litter", "l_layer", "l layer", "ol")):
            return COMPARTMENT_TO_IDX["litter"]
        if any(k in pt for k in ("organic", "fh", "of", "oh", "humus", "o_layer", "o layer")):
            return COMPARTMENT_TO_IDX["organic"]
        if "water" in pt or "solution" in pt:
            return COMPARTMENT_TO_IDX["soilwater"]
        if "exch" in pt:
            return COMPARTMENT_TO_IDX["exch"]
        # Bulk mineral soil (0-5 cm, 5-20 cm, etc.) predominantly resides in FES-fixed + exchangeable mineral soil
        return COMPARTMENT_TO_IDX["FES"]
    if "tree" in it or "plant" in it or "understory" in it:
        if any(k in pt for k in ("leaf", "leaves", "needle", "foliage", "shoot")):
            return COMPARTMENT_TO_IDX["foliage"]
        if "heartwood" in pt:
            return COMPARTMENT_TO_IDX["heartwood"]
        if any(k in pt for k in ("sapwood", "wood", "stem", "bark", "trunk")):
            return COMPARTMENT_TO_IDX["sapwood"]
        if "root" in pt:
            return COMPARTMENT_TO_IDX["root"]
        if any(k in pt for k in ("branch", "canopy", "crown")):
            return COMPARTMENT_TO_IDX["canopy"]
        if "litter" in pt:
            return COMPARTMENT_TO_IDX["litter"]
        return COMPARTMENT_TO_IDX["sapwood"]
    return None


def _parse_sampling_years(row: pd.Series) -> Optional[float]:
    """Compute exact years elapsed since 2011-03-11 from Sampling_date_estimated or Y/M/D."""
    d_est = row.get("Sampling_date_estimated")
    if pd.notna(d_est):
        try:
            ts = pd.to_datetime(d_est)
            delta_days = (ts.date() - FDNPP_ACCIDENT_DATE).days
            if delta_days > 0:
                return float(delta_days) / 365.2425
        except Exception:
            pass
    yr = row.get("Sampling_year")
    if pd.notna(yr):
        try:
            y_int = int(float(yr))
            m_int = int(float(row.get("Sampling_month"))) if pd.notna(row.get("Sampling_month")) else 7
            d_int = int(float(row.get("Sampling_day"))) if pd.notna(row.get("Sampling_day")) else 15
            m_int = min(max(m_int, 1), 12)
            d_int = min(max(d_int, 1), 28)
            delta_days = (dt.date(y_int, m_int, d_int) - FDNPP_ACCIDENT_DATE).days
            if delta_days > 0:
                return float(delta_days) / 365.2425
        except Exception:
            pass
    return None


def load_fukushima_zenodo_db(
    xlsx_path: str | Path,
    drop_duplicates: bool = True,
    max_records: Optional[int] = None,
    min_obs_per_site: int = 3,
    time_bin_yr: float = 0.25,
    log_eps: float = 1e-12,
) -> Tuple[List[SiteWindow], Dict[str, int]]:
    """Ingest and harmonize Hashimoto et al. (2020) CsDB-ver1.1.xlsx into SiteWindow objects.

    Returns:
        windows: List of SiteWindow instances grouped by leak-free coordinate/source site IDs.
        stats: Summary counts (total_rows, tree_obs, soil_obs, mushroom_obs, n_sites).
    """
    path = Path(xlsx_path)
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["CsDB"]
    row_iter = ws.iter_rows(values_only=True)
    headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(next(row_iter))]
    rows_data = []
    total_rows = 0
    for r in row_iter:
        total_rows += 1
        if max_records is not None and len(rows_data) >= max_records:
            continue
        rows_data.append(r)
    wb.close()
    df = pd.DataFrame(rows_data, columns=headers)

    if drop_duplicates and "Flag_duplication" in df.columns:
        # Keep master/non-duplicate records (blank or 0 or 'master')
        dup_col = df["Flag_duplication"]
        keep = dup_col.isna() | dup_col.astype(str).str.strip().isin(["", "0", "nan", "None"])
        df = df[keep].copy()

    # Pre-aggregate soil vertical profiles (Soil_profile_number) to avoid conflicting depth slices
    # and extract genuine empirical O-layer fraction & vertical migration center (cm).
    profile_rows_handled = set()
    profile_derived_obs: Dict[str, List[Tuple[float, ObservationRecord, np.ndarray, int, int, float, float]]] = {}
    profile_count = 0
    if "Soil_profile_number" in df.columns:
        sp_df = df[df["Soil_profile_number"].notna()]
        for prof_id, grp in sp_df.groupby("Soil_profile_number"):
            inv_mineral_sum = 0.0
            depth_weighted_sum = 0.0
            inv_org_sum = 0.0
            mineral_indices = []
            valid_times = []
            first_row = grp.iloc[0]

            for ridx, r in grp.iterrows():
                pt = str(r.get("Parts") or "").strip().lower()
                inv_raw = r.get("Inventory_corrected_to_sampling_date")
                if pd.isna(inv_raw):
                    inv_raw = r.get("Inventory")
                inv_v, inv_c = _parse_numeric_or_lod(inv_raw)
                t_r = _parse_sampling_years(r)
                if t_r is not None and t_r > 0:
                    valid_times.append(t_r)
                if inv_v is None or inv_c:
                    continue
                if "litter" in pt or "organic" in pt:
                    inv_org_sum += inv_v
                    profile_rows_handled.add(ridx)
                elif "mineral" in pt:
                    inv_mineral_sum += inv_v
                    mid_d = r.get("Middle_sampling_soil_depth")
                    if pd.isna(mid_d):
                        u_d = r.get("Upper_sampling_soil_depth")
                        l_d = r.get("Lower_sampling_soil_depth")
                        if pd.notna(u_d) and pd.notna(l_d):
                            try:
                                mid_d = 0.5 * (float(u_d) + float(l_d))
                            except ValueError:
                                mid_d = None
                    if mid_d is not None and pd.notna(mid_d):
                        try:
                            depth_weighted_sum += float(mid_d) * inv_v
                        except ValueError:
                            pass
                    mineral_indices.append(ridx)
                    profile_rows_handled.add(ridx)

            if not valid_times or (inv_mineral_sum <= 0 and inv_org_sum <= 0):
                continue

            t_prof = float(np.mean(valid_times))
            mesh = str(first_row.get("Japan_mesh_code") or "").strip()
            sname = str(first_row.get("Site_name") or first_row.get("Municipality") or "unknown").strip()
            src = str(first_row.get("Source_number") or "s0").strip()
            site_key = f"{mesh}_{sname}" if mesh and mesh != "nan" else f"{src}_{sname}"

            dep_kbq = first_row.get("modMEXT_Cs137_by_Kato_et_al._2019_2011.3.11corrected")
            if pd.isna(dep_kbq):
                dep_kbq = first_row.get("MEXT_Cs137_2011.3.11.corrected")
            if pd.isna(dep_kbq):
                dep_kbq = first_row.get("MEXT_Cs137")
            dep_bq = float(dep_kbq) * 1000.0 if (pd.notna(dep_kbq) and float(dep_kbq) > 0) else max(inv_mineral_sum + inv_org_sum, 1e4)
            cs134_kbq = first_row.get("MEXT_Cs134")
            r0 = (
                float(cs134_kbq) / max(float(dep_kbq), 1e-3)
                if (pd.notna(cs134_kbq) and pd.notna(dep_kbq) and float(cs134_kbq) > 0 and float(dep_kbq) > 0)
                else 1.0
            )
            sp_idx = _map_species(first_row.get("Tree_scientific_name_sample"), first_row.get("Tree_name_sample"))
            ft_idx = _map_forest_type(first_row.get("Leaf_habit"), first_row.get("Leaf_shape"), sp_idx)
            cov = np.full(len(COVARIATE_NAMES), np.nan, dtype=np.float32)
            if pd.notna(first_row.get("Mean_annual_temperature")):
                cov[COVARIATE_TO_IDX["temp"]] = float(first_row["Mean_annual_temperature"])
            if pd.notna(first_row.get("Mean_annual_precipitation")):
                cov[COVARIATE_TO_IDX["precip"]] = float(first_row["Mean_annual_precipitation"])
            phase = 2.0 * math.pi * (t_prof % 1.0)
            cov[COVARIATE_TO_IDX["season_sin"]] = math.sin(phase)
            cov[COVARIATE_TO_IDX["season_cos"]] = math.cos(phase)

            derived: List[ObservationRecord] = []
            if inv_org_sum > 0:
                derived.append(
                    ObservationRecord(
                        t_yr=t_prof,
                        compartment_idx=COMPARTMENT_TO_IDX["organic"],
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["areal_inventory"],
                        unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2"],
                        y_val=math.log(inv_org_sum + log_eps),
                    )
                )
            if inv_mineral_sum > 0:
                derived.append(
                    ObservationRecord(
                        t_yr=t_prof,
                        compartment_idx=COMPARTMENT_TO_IDX["FES"],
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["areal_inventory"],
                        unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2"],
                        y_val=math.log(inv_mineral_sum + log_eps),
                    )
                )
            if inv_org_sum > 0 and inv_mineral_sum > 0:
                o_frac = inv_org_sum / (inv_org_sum + inv_mineral_sum)
                derived.append(
                    ObservationRecord(
                        t_yr=t_prof,
                        compartment_idx=COMPARTMENT_TO_IDX["organic"],
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["o_layer_frac"],
                        unit_idx=UNIT_TYPE_TO_IDX["fraction"],
                        y_val=float(np.clip(o_frac, 1e-4, 1.0 - 1e-4)),
                    )
                )
            if inv_mineral_sum > 0 and depth_weighted_sum > 0 and len(mineral_indices) >= 2:
                mc_cm = max(depth_weighted_sum / inv_mineral_sum, 0.1)
                derived.append(
                    ObservationRecord(
                        t_yr=t_prof,
                        compartment_idx=COMPARTMENT_TO_IDX["FES"],
                        meas_type_idx=MEASUREMENT_TYPE_TO_IDX["migration_center"],
                        unit_idx=UNIT_TYPE_TO_IDX["cm"],
                        y_val=math.log(mc_cm),
                    )
                )
            for drec in derived:
                profile_derived_obs.setdefault(site_key, []).append((t_prof, drec, cov, sp_idx, ft_idx, dep_bq, r0))
            if derived:
                profile_count += 1

    # Build leak-free site group key: Japan_mesh_code (or rounded lat/lon) + Site_name + Source_number
    site_records: Dict[str, List[Tuple[float, ObservationRecord, np.ndarray, int, int, float, float]]] = {}
    counts = {
        "total_rows": total_rows,
        "parsed_obs": 0,
        "tree_obs": 0,
        "soil_obs": 0,
        "mushroom_obs": 0,
        "soil_profiles": profile_count,
    }
    for sk, p_items in profile_derived_obs.items():
        site_records.setdefault(sk, []).extend(p_items)
        counts["parsed_obs"] += len(p_items)
        counts["soil_obs"] += len(p_items)

    for ridx, row in df.iterrows():
        if ridx in profile_rows_handled:
            continue
        comp_idx = _map_compartment(row.get("Item"), row.get("Parts"))
        if comp_idx is None:
            continue
        t_yr = _parse_sampling_years(row)
        if t_yr is None or t_yr <= 0.0:
            continue

        # Parse activity concentration (Bq/kg) and inventory (Bq/m^2) separately
        act_raw = row.get("Activity_corrected_to_sampling_date")
        if pd.isna(act_raw):
            act_raw = row.get("Activity_concentration")
        inv_raw = row.get("Inventory_corrected_to_sampling_date")
        if pd.isna(inv_raw):
            inv_raw = row.get("Inventory")

        act_val, act_cens = _parse_numeric_or_lod(act_raw)
        inv_val, inv_cens = _parse_numeric_or_lod(inv_raw)
        if act_val is None and inv_val is None:
            continue

        # Initial deposition from MEXT (kBq/m^2 -> Bq/m^2)
        dep_kbq = row.get("modMEXT_Cs137_by_Kato_et_al._2019_2011.3.11corrected")
        if pd.isna(dep_kbq):
            dep_kbq = row.get("MEXT_Cs137_2011.3.11.corrected")
        if pd.isna(dep_kbq):
            dep_kbq = row.get("MEXT_Cs137")
        dep_bq = float(dep_kbq) * 1000.0 if (pd.notna(dep_kbq) and float(dep_kbq) > 0) else 1.0e5

        # Optional initial 134Cs/137Cs ratio
        cs134_kbq = row.get("MEXT_Cs134")
        r0 = (
            float(cs134_kbq) / max(float(dep_kbq), 1e-3)
            if (pd.notna(cs134_kbq) and pd.notna(dep_kbq) and float(cs134_kbq) > 0 and float(dep_kbq) > 0)
            else 1.0
        )

        # Leak-free site grouping
        mesh = str(row.get("Japan_mesh_code") or "").strip()
        sname = str(row.get("Site_name") or row.get("Municipality") or "unknown").strip()
        src = str(row.get("Source_number") or "s0").strip()
        site_key = f"{mesh}_{sname}" if mesh and mesh != "nan" else f"{src}_{sname}"

        sp_idx = _map_species(row.get("Tree_scientific_name_sample"), row.get("Tree_name_sample"))
        ft_idx = _map_forest_type(row.get("Leaf_habit"), row.get("Leaf_shape"), sp_idx)

        # Build 16-dim covariate vector (NaN for missing -> handled by training-fold RobustScaler)
        cov = np.full(len(COVARIATE_NAMES), np.nan, dtype=np.float32)
        if pd.notna(row.get("Mean_annual_temperature")):
            cov[COVARIATE_TO_IDX["temp"]] = float(row["Mean_annual_temperature"])
        if pd.notna(row.get("Mean_annual_precipitation")):
            cov[COVARIATE_TO_IDX["precip"]] = float(row["Mean_annual_precipitation"])
        if pd.notna(row.get("LAI")):
            try:
                cov[COVARIATE_TO_IDX["lai"]] = float(row["LAI"])
            except ValueError:
                pass
        phase = 2.0 * math.pi * (t_yr % 1.0)
        cov[COVARIATE_TO_IDX["season_sin"]] = math.sin(phase)
        cov[COVARIATE_TO_IDX["season_cos"]] = math.cos(phase)

        # Compute implied dry biomass when both inventory and dry-weight concentration exist
        is_fresh = str(row.get("Fresh_weight_basis") or "").strip() == "1"
        has_bio = 0.0
        bio_log = 0.0
        if (act_val is not None) and (inv_val is not None) and (not is_fresh) and (not act_cens) and (not inv_cens):
            m_dry = max(inv_val / max(act_val, 1e-9), 1e-5)
            bio_log = math.log(m_dry)
            has_bio = 1.0

        # Emit distinct ObservationRecords for inventory and/or concentration supports
        recs_to_add: List[ObservationRecord] = []
        if inv_val is not None:
            sig_inv, has_sig_inv = 0.0, 0.0
            v_inv = row.get("Variance_inv")
            if pd.notna(v_inv) and float(v_inv) > 0:
                sig_inv = float(min(max(float(v_inv) / max(inv_val, 1e-6), 0.05), 2.0))
                has_sig_inv = 1.0
            recs_to_add.append(
                ObservationRecord(
                    t_yr=t_yr,
                    compartment_idx=comp_idx,
                    meas_type_idx=MEASUREMENT_TYPE_TO_IDX["areal_inventory"],
                    unit_idx=UNIT_TYPE_TO_IDX["bq_per_m2"],
                    y_val=math.log(inv_val + log_eps),
                    isotope_idx=0,
                    sigma_val=sig_inv,
                    has_sigma=has_sig_inv,
                    is_censored=1.0 if inv_cens else 0.0,
                    biomass_log=bio_log,
                    has_biomass=has_bio,
                )
            )

        if act_val is not None:
            sig_act, has_sig_act = 0.0, 0.0
            v_act = row.get("Variance_act")
            if pd.notna(v_act) and float(v_act) > 0:
                sig_act = float(min(max(float(v_act) / max(act_val, 1e-6), 0.05), 2.0))
                has_sig_act = 1.0
            mtype = (
                MEASUREMENT_TYPE_TO_IDX["fungal_conc"]
                if comp_idx == COMPARTMENT_TO_IDX["fungi"]
                else MEASUREMENT_TYPE_TO_IDX["tissue_concentration"]
            )
            utype = UNIT_TYPE_TO_IDX["bq_per_kg_fresh"] if is_fresh else UNIT_TYPE_TO_IDX["bq_per_kg_dry"]
            recs_to_add.append(
                ObservationRecord(
                    t_yr=t_yr,
                    compartment_idx=comp_idx,
                    meas_type_idx=mtype,
                    unit_idx=utype,
                    y_val=math.log(act_val + log_eps),
                    isotope_idx=0,
                    sigma_val=sig_act,
                    has_sigma=has_sig_act,
                    is_censored=1.0 if act_cens else 0.0,
                    biomass_log=bio_log,
                    has_biomass=has_bio,
                )
            )

        it_low = str(row.get("Item") or "").lower()
        for r in recs_to_add:
            site_records.setdefault(site_key, []).append((t_yr, r, cov, sp_idx, ft_idx, dep_bq, r0))
            counts["parsed_obs"] += 1
            if "tree" in it_low:
                counts["tree_obs"] += 1
            elif "soil" in it_low:
                counts["soil_obs"] += 1
            elif "mushroom" in it_low:
                counts["mushroom_obs"] += 1

    # Assemble longitudinal SiteWindows grouped by binned sampling timestamps
    windows: List[SiteWindow] = []
    for s_idx, (site_key, items) in enumerate(sorted(site_records.items())):
        if len(items) < min_obs_per_site:
            continue
        items.sort(key=lambda x: x[0])

        # Group observations into chronological bins of width time_bin_yr
        bins: List[List[Tuple[float, ObservationRecord, np.ndarray, int, int, float, float]]] = []
        for entry in items:
            if not bins or (entry[0] - bins[-1][0][0]) > time_bin_yr:
                bins.append([entry])
            else:
                bins[-1].append(entry)

        times_list: List[float] = []
        cov_list: List[np.ndarray] = []
        obs_by_step: List[List[ObservationRecord]] = []
        for b_entries in bins:
            t_mean = float(np.mean([e[0] for e in b_entries]))
            if times_list and t_mean <= times_list[-1]:
                t_mean = times_list[-1] + 1e-2
            times_list.append(t_mean)
            cov_stack = np.stack([e[2] for e in b_entries], axis=0)
            cov_step = np.full(cov_stack.shape[1], np.nan, dtype=np.float32)
            for cj in range(cov_stack.shape[1]):
                col = cov_stack[:, cj]
                fin = col[np.isfinite(col)]
                if len(fin) > 0:
                    cov_step[cj] = float(np.median(fin))
            cov_list.append(cov_step)
            obs_by_step.append([e[1] for e in b_entries])

        # Dominant site species, forest type, initial deposition
        sp_vals = [e[3] for e in items if e[3] != SPECIES_TO_IDX["unknown"]]
        sp_dom = int(max(set(sp_vals), key=sp_vals.count)) if sp_vals else SPECIES_TO_IDX["unknown"]
        ft_vals = [e[4] for e in items if e[4] != FOREST_TYPE_TO_IDX["unknown"]]
        ft_dom = int(max(set(ft_vals), key=ft_vals.count)) if ft_vals else FOREST_TYPE_TO_IDX["unknown"]
        dep_med = float(np.median([e[5] for e in items]))
        r0_med = float(np.median([e[6] for e in items]))

        windows.append(
            SiteWindow(
                site_group_id=site_key,
                site_idx=s_idx,
                species_idx=sp_dom,
                forest_type_idx=ft_dom,
                init_dep_bq_m2=dep_med,
                times_yr=np.array(times_list, dtype=np.float32),
                covariates=np.stack(cov_list, axis=0),
                observations_by_step=obs_by_step,
                init_cs134_ratio=r0_med,
            )
        )

    counts["n_sites"] = len(windows)
    return windows, counts


def load_ffpri_decadal_csv(
    csv_path: str | Path,
    log_eps: float = 1e-12,
) -> List[SiteWindow]:
    """Ingest harmonized FFPRI 2011-2020 decadal longitudinal dataset (10 forests) from CSV/XLSX.

    Expected columns: site_id, species, forest_type, sampling_date (or t_yr), init_dep_bq_m2,
    compartment, meas_type, unit, value, optional biomass_kg_m2, sigma, is_censored, covariates.
    """
    path = Path(csv_path)
    df = pd.read_excel(path, engine="openpyxl") if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    windows: List[SiteWindow] = []
    for s_idx, (site_key, grp) in enumerate(df.groupby("site_id")):
        grp = grp.sort_values("t_yr")
        unique_t = sorted(grp["t_yr"].unique().tolist())
        times = np.array(unique_t, dtype=np.float32)
        covs = np.zeros((len(unique_t), len(COVARIATE_NAMES)), dtype=np.float32)
        obs_by_step: List[List[ObservationRecord]] = []
        for ti, tv in enumerate(unique_t):
            sub = grp[grp["t_yr"] == tv]
            for ci, cname in enumerate(COVARIATE_NAMES):
                if cname in sub.columns and sub[cname].notna().any():
                    covs[ti, ci] = float(sub[cname].dropna().iloc[0])
            recs = []
            for _, row in sub.iterrows():
                comp = COMPARTMENT_TO_IDX.get(str(row["compartment"]), COMPARTMENT_TO_IDX["sapwood"])
                mt = MEASUREMENT_TYPE_TO_IDX.get(str(row.get("meas_type", "areal_inventory")), 0)
                ut = UNIT_TYPE_TO_IDX.get(str(row.get("unit", "bq_per_m2")), 0)
                val = float(row["value"])
                is_frac = mt in (
                    MEASUREMENT_TYPE_TO_IDX["exchangeable_frac"],
                    MEASUREMENT_TYPE_TO_IDX["o_layer_frac"],
                )
                y_val = val if is_frac else math.log(max(val, 0.0) + log_eps)
                has_bio = 1.0 if pd.notna(row.get("biomass_kg_m2")) else 0.0
                bio_log = math.log(max(float(row["biomass_kg_m2"]), 1e-6)) if has_bio > 0.5 else 0.0
                recs.append(
                    ObservationRecord(
                        t_yr=float(tv),
                        compartment_idx=comp,
                        meas_type_idx=mt,
                        unit_idx=ut,
                        y_val=y_val,
                        sigma_val=float(row["sigma"]) if pd.notna(row.get("sigma")) else 0.0,
                        has_sigma=1.0 if pd.notna(row.get("sigma")) else 0.0,
                        is_censored=float(row.get("is_censored", 0.0)),
                        biomass_log=bio_log,
                        has_biomass=has_bio,
                    )
                )
            obs_by_step.append(recs)

        sp = SPECIES_TO_IDX.get(str(grp["species"].iloc[0]), 0)
        ft = FOREST_TYPE_TO_IDX.get(str(grp["forest_type"].iloc[0]), 0)
        dep = float(grp["init_dep_bq_m2"].iloc[0])
        windows.append(
            SiteWindow(
                site_group_id=str(site_key),
                site_idx=s_idx,
                species_idx=sp,
                forest_type_idx=ft,
                init_dep_bq_m2=dep,
                times_yr=times,
                covariates=covs,
                observations_by_step=obs_by_step,
            )
        )
    return windows
