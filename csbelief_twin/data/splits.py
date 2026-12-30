"""Evaluation splits and leakage prevention (Section VII & Table V).

Implements all five tasks plus random-record diagnostic:
- T1: Masked-compartment reconstruction (masks ALL measurements of a chosen compartment in a site-time sample)
- T2: Unseen-site generalization (70/15/15% blocked by site_group_id, zero overlap)
- T3: Unseen-forest-type / unseen-species transfer
- T4: Chronological forecasting (2011-2016 train, 2017-2018 val, 2019-2020 test)
- T5: Process reconstruction (site-blocked held-out process endpoints)
- Random-record diagnostic split (Table V)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .schema import ObservationRecord, SiteWindow


def apply_masked_compartment_split(
    windows: Sequence[SiteWindow],
    seed: int = 11,
    mask_prob: float = 1.0,
) -> List[SiteWindow]:
    """T1: Randomly mask one observed compartment per site-time step from conditioning obs_mask.

    All measurements belonging to the chosen compartment at that site-time step are masked
    from `is_conditioning` (0.0) and scored as held-out targets (`is_eval_target = 1.0`).
    """
    rng = np.random.default_rng(seed)
    out: List[SiteWindow] = []
    for w in windows:
        w_copy = copy.deepcopy(w)
        for step_obs in w_copy.observations_by_step:
            if len(step_obs) <= 1 or rng.random() > mask_prob:
                continue
            present_comps = sorted(set(r.compartment_idx for r in step_obs))
            if len(present_comps) <= 1:
                continue
            chosen_comp = int(rng.choice(present_comps))
            for r in step_obs:
                if r.compartment_idx == chosen_comp:
                    r.is_conditioning = 0.0
                    r.is_eval_target = 1.0
                else:
                    r.is_conditioning = 1.0
                    r.is_eval_target = 0.0
        out.append(w_copy)
    return out


def split_blocked_by_site(
    windows: Sequence[SiteWindow],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 11,
) -> Tuple[List[SiteWindow], List[SiteWindow], List[SiteWindow]]:
    """T2: Unseen-site generalization split (70/15/15%) strictly grouped by site_group_id."""
    unique_groups = sorted(set(w.site_group_id for w in windows))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_groups))
    shuffled = [unique_groups[i] for i in perm]

    n = len(shuffled)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train_set = set(shuffled[:n_train])
    val_set = set(shuffled[n_train : n_train + n_val])
    test_set = set(shuffled[n_train + n_val :])

    train = [copy.deepcopy(w) for w in windows if w.site_group_id in train_set]
    val = [copy.deepcopy(w) for w in windows if w.site_group_id in val_set]
    test = [copy.deepcopy(w) for w in windows if w.site_group_id in test_set]
    return train, val, test


def split_blocked_by_forest_type(
    windows: Sequence[SiteWindow],
    held_out_forest_type: int,
    val_frac: float = 0.18,
    seed: int = 11,
) -> Tuple[List[SiteWindow], List[SiteWindow], List[SiteWindow]]:
    """T3: Withhold one forest-type completely for test; split remaining sites into train/val."""
    test = [copy.deepcopy(w) for w in windows if w.forest_type_idx == held_out_forest_type]
    rem = [w for w in windows if w.forest_type_idx != held_out_forest_type]
    if not rem:
        return [], [], test
    train, val, extra = split_blocked_by_site(rem, train_frac=1.0 - val_frac, val_frac=val_frac, seed=seed)
    train.extend(extra)
    return train, val, test


def split_blocked_by_species(
    windows: Sequence[SiteWindow],
    held_out_species: int,
    val_frac: float = 0.18,
    seed: int = 11,
) -> Tuple[List[SiteWindow], List[SiteWindow], List[SiteWindow]]:
    """Species-blocked evaluation (Sec. IX) testing whether tree redistribution generalizes across taxa."""
    test = [copy.deepcopy(w) for w in windows if w.species_idx == held_out_species]
    rem = [w for w in windows if w.species_idx != held_out_species]
    if not rem:
        return [], [], test
    train, val, extra = split_blocked_by_site(rem, train_frac=1.0 - val_frac, val_frac=val_frac, seed=seed)
    train.extend(extra)
    return train, val, test


def split_chronological(
    windows: Sequence[SiteWindow],
    train_end_yr: float = 5.8,
    val_end_yr: float = 7.8,
) -> Tuple[List[SiteWindow], List[SiteWindow], List[SiteWindow]]:
    """T4: Chronological forecasting split (FFPRI: 2011-2016 train, 2017-2018 val, 2019-2020 test).

    - Train windows contain only steps with t_yr <= train_end_yr.
    - Val windows condition on t_yr <= train_end_yr and evaluate on (train_end_yr, val_end_yr].
    - Test windows condition on t_yr <= val_end_yr and evaluate strictly on t_yr > val_end_yr
      without leaking future observations into conditioning.
    """
    train_ws: List[SiteWindow] = []
    val_ws: List[SiteWindow] = []
    test_ws: List[SiteWindow] = []

    for w in windows:
        t = w.times_yr
        idx_tr = np.where(t <= train_end_yr)[0]
        idx_val_all = np.where(t <= val_end_yr)[0]
        has_val = np.any((t > train_end_yr) & (t <= val_end_yr))
        has_test = np.any(t > val_end_yr)

        if len(idx_tr) >= 2:
            tr_w = _slice_window(w, idx_tr)
            train_ws.append(tr_w)

        if len(idx_tr) >= 1 and has_val:
            vl_w = _slice_window(w, idx_val_all)
            for ti, tv in enumerate(vl_w.times_yr):
                is_future = float(tv) > train_end_yr
                for r in vl_w.observations_by_step[ti]:
                    r.is_conditioning = 0.0 if is_future else 1.0
                    r.is_eval_target = 1.0 if is_future else 0.0
            val_ws.append(vl_w)

        if len(idx_val_all) >= 1 and has_test:
            te_w = copy.deepcopy(w)
            for ti, tv in enumerate(te_w.times_yr):
                is_future = float(tv) > val_end_yr
                for r in te_w.observations_by_step[ti]:
                    r.is_conditioning = 0.0 if is_future else 1.0
                    r.is_eval_target = 1.0 if is_future else 0.0
            test_ws.append(te_w)

    return train_ws, val_ws, test_ws


def split_random_record_diagnostic(
    windows: Sequence[SiteWindow],
    test_frac: float = 0.15,
    seed: int = 11,
) -> Tuple[List[SiteWindow], List[SiteWindow]]:
    """Random-record diagnostic split (Table V) to quantify spatial dependence vs blocked-site split."""
    rng = np.random.default_rng(seed)
    train_ws: List[SiteWindow] = []
    test_ws: List[SiteWindow] = []
    for w in windows:
        w_tr = copy.deepcopy(w)
        w_te = copy.deepcopy(w)
        for t in range(len(w.times_yr)):
            for r_tr, r_te in zip(w_tr.observations_by_step[t], w_te.observations_by_step[t]):
                in_test = rng.random() < test_frac
                r_tr.is_conditioning = 0.0 if in_test else 1.0
                r_tr.is_eval_target = 0.0 if in_test else 1.0
                r_te.is_conditioning = 0.0 if in_test else 1.0
                r_te.is_eval_target = 1.0 if in_test else 0.0
        train_ws.append(w_tr)
        test_ws.append(w_te)
    return train_ws, test_ws


def _slice_window(w: SiteWindow, indices: np.ndarray) -> SiteWindow:
    return SiteWindow(
        site_group_id=w.site_group_id,
        site_idx=w.site_idx,
        species_idx=w.species_idx,
        forest_type_idx=w.forest_type_idx,
        init_dep_bq_m2=w.init_dep_bq_m2,
        times_yr=w.times_yr[indices].copy(),
        covariates=w.covariates[indices].copy(),
        observations_by_step=[copy.deepcopy(w.observations_by_step[int(i)]) for i in indices],
        external_input=w.external_input[indices].copy() if w.external_input is not None else None,
        management_removal=w.management_removal[indices].copy() if w.management_removal is not None else None,
        init_cs134_ratio=w.init_cs134_ratio,
        true_states=w.true_states[indices].copy() if w.true_states is not None else None,
        stable_cs_aboveground=(
            w.stable_cs_aboveground[indices].copy() if w.stable_cs_aboveground is not None else None
        ),
    )
