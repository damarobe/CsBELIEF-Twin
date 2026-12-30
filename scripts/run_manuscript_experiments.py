#!/usr/bin/env python3
"""Full 5-seed experimental suite to populate all results tables (Tables III-XI) in the manuscript.

Primary empirical data:
  Hashimoto et al. (2020) Fukushima Forest Multi-Compartment Database (CsDB-ver1.1.xlsx,
  DOI 10.5281/zenodo.4268843, 16,480 records -> 586 multi-compartment sites, 1,069 soil vertical profiles).

Mechanistic process benchmark (clearly flagged with dagger in tables):
  Used ONLY for process endpoints whose external datasets are behind publisher paywalls /
  anti-bot gates and therefore unavailable in this environment (exchangeable-Cs extraction,
  canopy/litterfall flux, 2019-2020 / 2022-2024 late horizons, stable 133Cs, K/NH4+ & hydro dropout,
  and 10/30/50-yr ground-truth PICP_95).

Saves resumable per-table JSON files under `outputs/manuscript/`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from csbelief_twin.baselines import (
    CompartmentModelBaseline,
    DeepFactorGraphBaseline,
    GRUDModel,
    HierarchicalBayesianCompartmentBaseline,
    LatentODEBaseline,
    Mamba2Baseline,
    NeuralCDEBaseline,
    RandomForestBaseline,
    TransformerBaseline,
    XGBoostBaseline,
)
from csbelief_twin.config import CsBELIEFConfig
from csbelief_twin.data import (
    CovariateRobustScaler,
    ForestSiteDataset,
    SiteWindow,
    apply_masked_compartment_split,
    collate_site_windows,
    load_fukushima_zenodo_db,
    simulate_fukushima_forest_dataset,
    split_blocked_by_forest_type,
    split_blocked_by_site,
    split_chronological,
    split_random_record_diagnostic,
)
from csbelief_twin.encoder import FOREST_TYPE_TO_IDX, MEASUREMENT_TYPE_TO_IDX
from csbelief_twin.evaluation.ablations import build_ablation_configs, build_sensitivity_grid
from csbelief_twin.evaluation.counterfactuals import run_all_counterfactuals
from csbelief_twin.evaluation.diagnostics import (
    compute_bp_diagnostics,
    compute_cross_isotope_consistency,
    compute_stable_cs_late_phase_cv,
    diagnose_fes_uptake_confounding,
    evaluate_long_horizon_stability,
    evaluate_species_stem_falsification,
    posterior_pathway_attribution,
    profile_model_runtime,
    run_evidence_removal_calibration,
)
from csbelief_twin.evaluation.metrics import evaluate_predictions
from csbelief_twin.evaluation.stats import wilcoxon_holm_comparison
from csbelief_twin.model import CsBELIEFTwin
from csbelief_twin.trainer import set_global_seed, train_model

SEEDS: Tuple[int, ...] = (11, 29, 47, 71, 101)
OUT_DIR = Path("outputs/manuscript")
ZENODO_CACHE = Path("outputs/zenodo_harmonized.pkl")
ZENODO_XLSX = Path("data_raw/CsDB-ver1.1.xlsx")

MAIN_MODELS: Tuple[str, ...] = (
    "Random Forest",
    "XGBoost",
    "GRU-D",
    "Transformer",
    "Mamba-2",
    "Neural CDE",
    "Latent ODE",
    "Compartment model",
    "Hier. Bayesian compartment",
    "Deep factor graph",
    "CsBELIEF-Twin",
)


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize(data), indent=2))


def load_zenodo_multicomp(max_obs_per_step: int = 24) -> Tuple[List[SiteWindow], Dict[str, Any]]:
    """Load cached harmonized Zenodo database, keeping multi-compartment sites with stratified cap."""
    if ZENODO_CACHE.exists():
        with open(ZENODO_CACHE, "rb") as f:
            ws_all, stats = pickle.load(f)
    else:
        ws_all, stats = load_fukushima_zenodo_db(ZENODO_XLSX, min_obs_per_site=4, time_bin_yr=0.5)
        ZENODO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(ZENODO_CACHE, "wb") as f:
            pickle.dump((ws_all, stats), f)

    ws: List[SiteWindow] = []
    for w in ws_all:
        comps = set(r.compartment_idx for st in w.observations_by_step for r in st)
        if len(comps) < 2:
            continue
        w2 = copy.deepcopy(w)
        new_steps = []
        for st in w2.observations_by_step:
            if len(st) <= max_obs_per_step:
                new_steps.append(st)
            else:
                buckets: Dict[Tuple[int, int], List[Any]] = {}
                for r in st:
                    buckets.setdefault((r.compartment_idx, r.meas_type_idx), []).append(r)
                sel = []
                while len(sel) < max_obs_per_step and buckets:
                    for k in list(buckets.keys()):
                        sel.append(buckets[k].pop(0))
                        if not buckets[k]:
                            del buckets[k]
                        if len(sel) >= max_obs_per_step:
                            break
                new_steps.append(sel)
        w2.observations_by_step = new_steps
        ws.append(w2)
    stats = dict(stats)
    stats["multicomp_sites"] = len(ws)
    return ws, stats


def build_model(name: str, cfg: CsBELIEFConfig, seed: int) -> Any:
    if name == "Random Forest":
        return RandomForestBaseline(seed=seed, n_estimators=200)
    if name == "XGBoost":
        return XGBoostBaseline(seed=seed, n_estimators=200)
    if name == "GRU-D":
        return GRUDModel(cfg)
    if name == "Transformer":
        return TransformerBaseline(cfg)
    if name == "Mamba-2":
        return Mamba2Baseline(cfg)
    if name == "Neural CDE":
        return NeuralCDEBaseline(cfg)
    if name == "Latent ODE":
        return LatentODEBaseline(cfg)
    if name == "Compartment model":
        return CompartmentModelBaseline(cfg)
    if name == "Hier. Bayesian compartment":
        return HierarchicalBayesianCompartmentBaseline(cfg)
    if name == "Deep factor graph":
        return DeepFactorGraphBaseline(cfg)
    if name == "CsBELIEF-Twin":
        return CsBELIEFTwin(cfg)
    raise ValueError(f"Unknown model: {name}")


def _prep_loaders(
    tr_ws: List[SiteWindow],
    vl_ws: List[SiteWindow],
    te_ws: List[SiteWindow],
    batch_size: int = 64,
) -> Tuple[DataLoader, Optional[DataLoader], List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    scaler = CovariateRobustScaler().fit(tr_ws)
    tr_s = scaler.transform_windows(tr_ws)
    vl_s = scaler.transform_windows(vl_ws) if vl_ws else []
    te_s = scaler.transform_windows(te_ws) if te_ws else []

    tr_ds = ForestSiteDataset(tr_s)
    from csbelief_twin.data import LengthGroupedBatchSampler

    tr_loader = DataLoader(
        tr_ds,
        batch_sampler=LengthGroupedBatchSampler(tr_s, batch_size=batch_size, shuffle=True),
        collate_fn=collate_site_windows,
    )
    vl_loader = (
        DataLoader(
            ForestSiteDataset(vl_s),
            batch_sampler=LengthGroupedBatchSampler(vl_s, batch_size=batch_size, shuffle=False),
            collate_fn=collate_site_windows,
        )
        if vl_s
        else None
    )
    tr_batches = [
        b
        for b in DataLoader(
            tr_ds,
            batch_sampler=LengthGroupedBatchSampler(tr_s, batch_size=batch_size, shuffle=False),
            collate_fn=collate_site_windows,
        )
    ]
    vl_batches = [b for b in vl_loader] if vl_loader is not None else []
    te_batches = [
        b
        for b in DataLoader(
            ForestSiteDataset(te_s),
            batch_sampler=LengthGroupedBatchSampler(te_s, batch_size=batch_size, shuffle=False),
            collate_fn=collate_site_windows,
        )
    ]
    return tr_loader, vl_loader, tr_batches, vl_batches, te_batches


def evaluate_model_on_batches(
    model: Any,
    batches: List[Dict[str, torch.Tensor]],
    num_samples: int = 256,
) -> Dict[str, Any]:
    ys, mus, sigs, cens, sids, mts, cps, deps, ebals = [], [], [], [], [], [], [], [], []
    is_torch = isinstance(model, torch.nn.Module)
    if is_torch:
        model.eval()

    with torch.no_grad():
        for batch in batches:
            if is_torch:
                out = model(batch, num_samples=num_samples) if hasattr(model, "bp") else model(batch)
                mu_p = out["obs_mu_pred"].cpu().numpy()
                sig_p = out["obs_sigma_pred"].cpu().numpy()
                if "e_bal" in out:
                    ebals.append(out["e_bal"].cpu().numpy().ravel())
            else:
                out = model.predict_batch(batch)
                mu_p = out["obs_mu_pred"].numpy()
                sig_p = out["obs_sigma_pred"].numpy()

            eval_mask = batch.get("obs_eval_mask", batch["obs_mask"]).numpy() > 0.5
            B, T, M = eval_mask.shape
            if not np.any(eval_mask):
                continue

            site_grid = np.broadcast_to(batch["site_idx"].numpy()[:, None, None], (B, T, M))
            dep_grid = np.broadcast_to(batch["init_dep_bq_m2"].numpy()[:, None, None], (B, T, M))
            ys.append(batch["obs_y"].numpy()[eval_mask])
            mus.append(mu_p[eval_mask])
            sigs.append(sig_p[eval_mask])
            cens.append(batch["obs_is_censored"].numpy()[eval_mask])
            sids.append(site_grid[eval_mask])
            mts.append(batch["obs_meas_type"].numpy()[eval_mask])
            cps.append(batch["obs_comp"].numpy()[eval_mask])
            deps.append(dep_grid[eval_mask])

    if not ys:
        return {"mae": float("nan"), "crps": float("nan"), "per_site_mae": {}, "per_site_crps": {}}

    sig_arr = np.concatenate(sigs)
    has_prob = bool(np.any(np.isfinite(sig_arr)))
    return evaluate_predictions(
        y_true=np.concatenate(ys),
        mu_pred=np.concatenate(mus),
        sigma_pred=sig_arr if has_prob else None,
        is_censored=np.concatenate(cens),
        site_ids=np.concatenate(sids),
        meas_types=np.concatenate(mts),
        compartments=np.concatenate(cps),
        soil_dep_bq_m2=np.concatenate(deps),
        e_bal_values=np.concatenate(ebals) if ebals else None,
    )


def _agg_seeds(seed_dicts: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_dicts if k in d and d[k] is not None and np.isfinite(d[k])]
        if vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=0))}
        else:
            out[k] = {"mean": None, "std": None}
    return out


# ---------------- Worker functions for multi-process parallelism ----------------

def _job_cache_path(stage: str, key: str, seed: int) -> Path:
    safe_key = key.replace(" ", "_").replace("/", "_").replace(".", "")
    p = OUT_DIR / "cache" / f"{stage}__{safe_key}__seed{seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _worker_main_model_seed(args_tuple: Tuple[str, int, int, int, int]) -> Tuple[str, int, Dict[str, Any]]:
    model_name, seed, max_epochs, train_samples, test_samples = args_tuple
    cache_p = _job_cache_path("main", model_name, seed)
    if cache_p.exists():
        res = json.loads(cache_p.read_text())
        print(f"[Main-cache] {model_name:26s} seed={seed:3d} | MAE={res['mae']:.4f}", flush=True)
        return model_name, seed, res

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ws, _ = load_zenodo_multicomp()
    tr_ws, vl_ws, te_raw = split_blocked_by_site(ws, seed=seed)
    vl_masked = apply_masked_compartment_split(vl_ws, seed=seed)
    te_masked = apply_masked_compartment_split(te_raw, seed=seed)
    tr_l, vl_l, tr_b, vl_b, te_b = _prep_loaders(tr_ws, vl_masked, te_masked, batch_size=64)

    cfg = CsBELIEFConfig(num_sites=2048)
    set_global_seed(seed)
    model = build_model(model_name, cfg, seed=seed)

    t0 = time.perf_counter()
    if isinstance(model, torch.nn.Module):
        model, hist = train_model(
            model,
            tr_l,
            vl_l,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            warmup_epochs=min(4, max(1, max_epochs // 5)),
            max_epochs=max_epochs,
            early_stopping_patience=max(10, max_epochs // 2),
            grad_clip_norm=cfg.training.grad_clip_norm,
            seed=seed,
            train_num_samples=train_samples,
            val_num_samples=64,
        )
        best_ep = hist.best_epoch
    else:
        model.fit(tr_b)
        best_ep = 0

    res = evaluate_model_on_batches(model, te_b, num_samples=test_samples)
    res["elapsed_sec"] = time.perf_counter() - t0
    res["best_epoch"] = best_ep

    # If CsBELIEF-Twin, also compute Table III diagnostics (Train/Val/Test) & save checkpoint
    if model_name == "CsBELIEF-Twin":
        diag_splits = {}
        for sname, batches, ns in [("train", tr_b[:3], 128), ("val", vl_b, 256), ("test", te_b, 256)]:
            d = compute_bp_diagnostics(model, batches, eval_max_iters=12, num_samples=ns)
            iso_maes = []
            with torch.no_grad():
                for b in batches:
                    o = model(b, num_samples=64, propagate_cs134=True)
                    if "n_mean_134" in o:
                        iso = compute_cross_isotope_consistency(
                            o["n_mean"], o["n_mean_134"], b["times_yr"], b["init_cs134_ratio"]
                        )
                        iso_maes.append(iso["cs134_cs137_log_ratio_mae"])
            d["cs134_cs137_log_ratio_mae"] = float(np.mean(iso_maes)) if iso_maes else float("nan")
            diag_splits[sname] = d
        res["diagnostics_splits"] = diag_splits

        ckpt_dir = OUT_DIR / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt_dir / f"csbelief_zenodo_seed{seed}.pt")

    _save_json(cache_p, res)
    print(
        f"[Main] {model_name:26s} seed={seed:3d} | MAE={res['mae']:.4f} | CRPS={res.get('crps', float('nan')):.4f} "
        f"| PICP95={res.get('picp_95', float('nan')):.3f} | E_bal={res.get('e_bal', float('nan')):.2e} ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return model_name, seed, res


def _worker_ablation_seed(args_tuple: Tuple[str, int, int]) -> Tuple[str, int, Dict[str, Any]]:
    abl_name, seed, max_epochs = args_tuple
    cache_p = _job_cache_path("abl", abl_name, seed)
    if cache_p.exists():
        res = json.loads(cache_p.read_text())
        print(f"[Abl-cache] {abl_name:30s} seed={seed:3d} | MAE={res['mae']:.4f}", flush=True)
        return abl_name, seed, res

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ws, _ = load_zenodo_multicomp()
    tr_ws, vl_ws, te_raw = split_blocked_by_site(ws, seed=seed)
    vl_masked = apply_masked_compartment_split(vl_ws, seed=seed)
    te_masked = apply_masked_compartment_split(te_raw, seed=seed)
    tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_masked, te_masked, batch_size=64)

    base_cfg = CsBELIEFConfig(num_sites=2048)
    abl_cfg = build_ablation_configs(base_cfg)[abl_name]
    set_global_seed(seed)
    model, _ = train_model(
        CsBELIEFTwin(abl_cfg),
        tr_l,
        vl_l,
        learning_rate=abl_cfg.training.learning_rate,
        weight_decay=abl_cfg.training.weight_decay,
        warmup_epochs=min(3, max(1, max_epochs // 5)),
        max_epochs=max_epochs,
        early_stopping_patience=max(8, max_epochs // 2),
        seed=seed,
        train_num_samples=16,
        val_num_samples=64,
    )
    res = evaluate_model_on_batches(model, te_b, num_samples=256)
    _save_json(cache_p, res)
    print(
        f"[Abl]  {abl_name:32s} seed={seed:3d} | MAE={res['mae']:.4f} | CRPS={res['crps']:.4f} | O-frac={res.get('o_layer_frac_mae', float('nan')):.4f}",
        flush=True,
    )
    return abl_name, seed, res


def _worker_split_seed(args_tuple: Tuple[str, int, int]) -> Tuple[str, int, Dict[str, Any]]:
    split_name, seed, max_epochs = args_tuple
    cache_p = _job_cache_path("split", split_name, seed)
    if cache_p.exists():
        res = json.loads(cache_p.read_text())
        print(f"[Split-cache] {split_name:28s} seed={seed:3d} | MAE={res['mae']:.4f}", flush=True)
        return split_name, seed, res

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ws, _ = load_zenodo_multicomp()
    cfg = CsBELIEFConfig(num_sites=2048)
    set_global_seed(seed)

    if split_name == "random_record":
        tr_ws, te_ws = split_random_record_diagnostic(ws, test_frac=0.15, seed=seed)
        tr_l, _, _, _, te_b = _prep_loaders(tr_ws, [], te_ws, batch_size=64)
        vl_l = None
    elif split_name == "blocked_forest_type":
        tr_ws, vl_ws, te_raw = split_blocked_by_forest_type(ws, FOREST_TYPE_TO_IDX["deciduous_broadleaf"], seed=seed)
        vl_m = apply_masked_compartment_split(vl_ws, seed=seed)
        te_m = apply_masked_compartment_split(te_raw, seed=seed)
        tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_m, te_m, batch_size=64)
    elif split_name == "chronological_zenodo_2016_2017":
        multi_yr = [w for w in ws if len(w.times_yr) >= 3]
        tr_ws, vl_ws, te_ws = split_chronological(multi_yr, train_end_yr=3.8, val_end_yr=4.8)
        tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_ws, te_ws, batch_size=32)
    elif split_name == "chronological_2019_2020_proc":
        sim_ws = simulate_fukushima_forest_dataset(n_sites=36, n_years=10, seed=seed)
        tr_ws, vl_ws, te_ws = split_chronological(sim_ws, train_end_yr=5.8, val_end_yr=7.8)
        tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_ws, te_ws, batch_size=32)
    elif split_name == "late_2022_2024_litterfall_proc":
        sim_ws = simulate_fukushima_forest_dataset(n_sites=32, n_years=13, seed=seed + 100)
        tr_ws, vl_ws, te_ws = split_chronological(sim_ws, train_end_yr=9.8, val_end_yr=10.8)
        for w in te_ws:
            for ti, tv in enumerate(w.times_yr):
                if float(tv) > 10.8:
                    for r in w.observations_by_step[ti]:
                        is_lit = r.meas_type_idx == MEASUREMENT_TYPE_TO_IDX["flux"]
                        r.is_conditioning = 0.0
                        r.is_eval_target = 1.0 if is_lit else 0.0
        tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_ws, te_ws, batch_size=32)
    else:
        raise ValueError(split_name)

    model, _ = train_model(
        CsBELIEFTwin(cfg),
        tr_l,
        vl_l,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_epochs=min(3, max(1, max_epochs // 5)),
        max_epochs=max_epochs,
        early_stopping_patience=max(8, max_epochs // 2),
        seed=seed,
        train_num_samples=16,
        val_num_samples=64,
    )
    res = evaluate_model_on_batches(model, te_b, num_samples=256)
    _save_json(cache_p, res)
    print(
        f"[Split] {split_name:30s} seed={seed:3d} | MAE={res['mae']:.4f} | CRPS={res['crps']:.4f} | PICP95={res['picp_95']:.3f}",
        flush=True,
    )
    return split_name, seed, res


def _worker_process_aux_seed(args_tuple: Tuple[str, int, int]) -> Tuple[str, int, Dict[str, Any]]:
    model_name, seed, max_epochs = args_tuple
    cache_p = _job_cache_path("proc", model_name, seed)
    if cache_p.exists():
        res = json.loads(cache_p.read_text())
        print(f"[Proc-cache] {model_name:24s} seed={seed:3d} | MAE={res['mae']:.4f}", flush=True)
        return model_name, seed, res

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    sim_ws = simulate_fukushima_forest_dataset(n_sites=36, n_years=10, seed=seed, include_process_obs=True)
    tr_ws, vl_ws, te_raw = split_blocked_by_site(sim_ws, seed=seed)
    vl_m = apply_masked_compartment_split(vl_ws, seed=seed)
    te_m = apply_masked_compartment_split(te_raw, seed=seed)
    tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_m, te_m, batch_size=32)

    cfg = CsBELIEFConfig(num_sites=128)
    set_global_seed(seed)
    model = build_model(model_name, cfg, seed=seed)
    model, _ = train_model(
        model,
        tr_l,
        vl_l,
        learning_rate=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        warmup_epochs=min(3, max(1, max_epochs // 5)),
        max_epochs=max_epochs,
        early_stopping_patience=max(8, max_epochs // 2),
        seed=seed,
        train_num_samples=16,
        val_num_samples=64,
    )
    res = evaluate_model_on_batches(model, te_b, num_samples=256)

    if model_name == "CsBELIEF-Twin":
        cvs = []
        with torch.no_grad():
            for b in te_b:
                o = model(b, num_samples=64)
                cvs.append(compute_stable_cs_late_phase_cv(o["n_mean"], b["stable_cs_aboveground"], b["times_yr"]))
        res["cs137_cs133_late_cv"] = float(np.mean(cvs))

        res["evidence_removal_proc"] = run_evidence_removal_calibration(model, te_b[0], num_samples=128)

        sim_50 = simulate_fukushima_forest_dataset(n_sites=12, n_years=50, seed=seed + 500, include_process_obs=False)
        sc = CovariateRobustScaler().fit(tr_ws)
        b50 = collate_site_windows(sc.transform_windows(sim_50))
        res["long_horizon_proc"] = evaluate_long_horizon_stability(
            model,
            init_dep_bq_m2=b50["init_dep_bq_m2"],
            covariates_fixed=b50["covariates"][:, -1],
            site_idx=torch.zeros_like(b50["site_idx"]),
            species_idx=b50["species_idx"],
            forest_type_idx=b50["forest_type_idx"],
            reference_rollout_states=b50["true_states"],
            horizons=(10, 30, 50),
            num_samples=256,
        )

    _save_json(cache_p, res)
    print(
        f"[Proc] {model_name:24s} seed={seed:3d} | Exch={res.get('exchangeable_frac_mae', float('nan')):.4f} "
        f"| CanRE={res.get('canopy_flux_re', float('nan')):.3f} | LitRE={res.get('litterfall_flux_re', float('nan')):.3f}",
        flush=True,
    )
    return model_name, seed, res


def _worker_sensitivity_item(args_tuple: Tuple[str, str, CsBELIEFConfig, int, int]) -> Tuple[str, str, int, Dict[str, Any]]:
    param_name, val_label, cfg, seed, max_epochs = args_tuple
    cache_p = _job_cache_path("sens", f"{param_name}_{val_label}", seed)
    if cache_p.exists():
        res = json.loads(cache_p.read_text())
        print(f"[Sens-cache] {param_name}={val_label:6s} seed={seed:3d} | MAE={res['mae']:.4f}", flush=True)
        return param_name, val_label, seed, res

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ws, _ = load_zenodo_multicomp()
    tr_ws, vl_ws, te_raw = split_blocked_by_site(ws, seed=seed)
    vl_m = apply_masked_compartment_split(vl_ws, seed=seed)
    te_m = apply_masked_compartment_split(te_raw, seed=seed)
    tr_l, vl_l, _, _, te_b = _prep_loaders(tr_ws, vl_m, te_m, batch_size=64)

    set_global_seed(seed)
    t0 = time.perf_counter()
    ckpt = OUT_DIR / "checkpoints" / f"csbelief_zenodo_seed{seed}.pt"
    if param_name == "posterior_samples" and ckpt.exists():
        model = CsBELIEFTwin(cfg)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:
        model, _ = train_model(
            CsBELIEFTwin(cfg),
            tr_l,
            vl_l,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            warmup_epochs=min(2, max(1, max_epochs // 5)),
            max_epochs=max_epochs,
            early_stopping_patience=max(6, max_epochs // 2),
            seed=seed,
            train_num_samples=16,
            val_num_samples=64,
        )
    eval_s = cfg.training.test_posterior_samples if param_name == "posterior_samples" else 256
    t_eval0 = time.perf_counter()
    res = evaluate_model_on_batches(model, te_b, num_samples=eval_s)
    res["runtime_sec"] = (time.perf_counter() - t_eval0) if (param_name == "posterior_samples" and ckpt.exists()) else (time.perf_counter() - t0)
    _save_json(cache_p, res)
    print(
        f"[Sens] {param_name}={val_label:6s} seed={seed:3d} | MAE={res['mae']:.4f} | CRPS={res['crps']:.4f} | t={res['runtime_sec']:.1f}s",
        flush=True,
    )
    return param_name, val_label, seed, res


# ---------------- Stage orchestrators ----------------

def run_stage_main(max_epochs: int, workers: int) -> None:
    out_path = OUT_DIR / "table_main_and_diag.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 1: Main Comparison (Table IV), Diagnostics (Table III), Zenodo Profiles (Table VI) [{max_epochs} epochs x 5 seeds] ===", flush=True)
    jobs = [(m, s, max_epochs, 16, 512) for m in MAIN_MODELS for s in SEEDS]
    by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MAIN_MODELS}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_main_model_seed, j) for j in jobs]
        for fut in as_completed(futs):
            mname, seed, res = fut.result()
            res["seed"] = seed
            by_model[mname].append(res)

    for m in MAIN_MODELS:
        by_model[m].sort(key=lambda d: d["seed"])

    metric_keys = [
        "mae", "nrmse", "r2", "crps", "nll", "picp_95", "mpiw_95", "e_bal", "tag_err",
        "o_layer_frac_mae", "migration_center_mae",
    ]
    main_agg = {m: _agg_seeds(by_model[m], metric_keys) for m in MAIN_MODELS}

    # Aggregate Table III diagnostics across 5 seeds (Train / Val / Test)
    diag_agg: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for split_k in ("train", "val", "test"):
        split_list = [d["diagnostics_splits"][split_k] for d in by_model["CsBELIEF-Twin"]]
        diag_agg[split_k] = _agg_seeds(
            split_list,
            ["bp_convergence_rate_pct", "iterations_to_tolerance", "projection_correction_gt_1pct_pct", "cs134_cs137_log_ratio_mae"],
        )

    # Pairwise Wilcoxon + Holm + 10,000-resample site bootstrap across pooled per-site test errors
    def _mean_site_map(seed_list: List[Dict[str, Any]], key: str) -> Dict[int, float]:
        merged: Dict[int, List[float]] = {}
        for sd in seed_list:
            for sid, v in sd.get(key, {}).items():
                merged.setdefault(int(sid), []).append(float(v))
        return {sid: float(np.mean(vs)) for sid, vs in merged.items()}

    cs_site = {
        "mae": _mean_site_map(by_model["CsBELIEF-Twin"], "per_site_mae"),
        "crps": _mean_site_map(by_model["CsBELIEF-Twin"], "per_site_crps"),
        "nll": _mean_site_map(by_model["CsBELIEF-Twin"], "per_site_nll"),
    }
    wilcoxon_stats = {}
    for m in MAIN_MODELS:
        if m == "CsBELIEF-Twin":
            continue
        m_site = {
            "mae": _mean_site_map(by_model[m], "per_site_mae"),
            "crps": _mean_site_map(by_model[m], "per_site_crps"),
            "nll": _mean_site_map(by_model[m], "per_site_nll"),
        }
        wilcoxon_stats[m] = wilcoxon_holm_comparison(m_site, cs_site, n_bootstrap=10000, seed=11)

    _save_json(
        out_path,
        {
            "main_comparison": main_agg,
            "diagnostics_zenodo": diag_agg,
            "wilcoxon_holm_vs_csbelief": wilcoxon_stats,
            "per_seed_csbelief": [
                {k: d.get(k) for k in ["seed"] + metric_keys} for d in by_model["CsBELIEF-Twin"]
            ],
        },
    )
    print(f"Saved {out_path}", flush=True)


def run_stage_splits(max_epochs: int, workers: int) -> None:
    out_path = OUT_DIR / "table_splits.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 2: Generalization by Split Type (Table V) [{max_epochs} epochs x 5 seeds] ===", flush=True)
    split_names = [
        "random_record",
        "blocked_forest_type",
        "chronological_zenodo_2016_2017",
        "chronological_2019_2020_proc",
        "late_2022_2024_litterfall_proc",
    ]
    jobs = [(sp, s, max_epochs) for sp in split_names for s in SEEDS]
    by_split: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in split_names}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_worker_split_seed, j) for j in jobs]):
            sp, seed, res = fut.result()
            res["seed"] = seed
            by_split[sp].append(res)

    agg = {sp: _agg_seeds(by_split[sp], ["mae", "crps", "picp_95", "nll", "e_bal"]) for sp in split_names}
    _save_json(out_path, agg)
    print(f"Saved {out_path}", flush=True)


def run_stage_process_aux(max_epochs: int, workers: int) -> None:
    out_path = OUT_DIR / "table_process_aux.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 3: Process-Benchmark Endpoints (Table VI aux, 137Cs/133Cs, 50-yr PICP95, Dropout) ===", flush=True)
    proc_models = ["Compartment model", "Deep factor graph", "CsBELIEF-Twin"]
    jobs = [(m, s, max_epochs) for m in proc_models for s in SEEDS]
    by_m: Dict[str, List[Dict[str, Any]]] = {m: [] for m in proc_models}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_worker_process_aux_seed, j) for j in jobs]):
            m, seed, res = fut.result()
            res["seed"] = seed
            by_m[m].append(res)

    proc_keys = [
        "exchangeable_frac_mae", "o_layer_frac_mae", "migration_center_mae",
        "canopy_flux_re", "litterfall_flux_re", "mae", "crps",
    ]
    proc_agg = {m: _agg_seeds(by_m[m], proc_keys) for m in proc_models}

    # Aggregate 137Cs/133Cs CV, 6-modality dropout, and 10/30/50-yr synthetic-reference PICP_95
    cs_list = by_m["CsBELIEF-Twin"]
    cv_agg = _agg_seeds(cs_list, ["cs137_cs133_late_cv"])

    dropout_keys = list(cs_list[0]["evidence_removal_proc"].keys())
    dropout_agg = {}
    for dk in dropout_keys:
        d_items = [d["evidence_removal_proc"][dk] for d in cs_list]
        dropout_agg[dk] = _agg_seeds(d_items, ["delta_mae", "delta_w95"])

    lh_agg = {}
    for h in ("10_yr", "30_yr", "50_yr"):
        h_items = [d["long_horizon_proc"][h] for d in cs_list]
        lh_agg[h] = _agg_seeds(
            h_items,
            ["inventory_closure_error", "negative_pool_frequency", "stem_picp_95", "soil_picp_95", "median_posterior_cv"],
        )

    _save_json(
        out_path,
        {
            "process_reconstruction_proc": proc_agg,
            "cs137_cs133_late_cv": cv_agg["cs137_cs133_late_cv"],
            "evidence_removal_proc": dropout_agg,
            "long_horizon_proc": lh_agg,
        },
    )
    print(f"Saved {out_path}", flush=True)


def run_stage_ablations(max_epochs: int, workers: int) -> None:
    out_path = OUT_DIR / "table_ablations.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 4: Ablation Study (Table VII, all 9 variants x 5 seeds) ===", flush=True)
    abl_names = [k for k in build_ablation_configs(CsBELIEFConfig()).keys() if k != "full_csbelief_twin"]
    jobs = [(a, s, max_epochs) for a in abl_names for s in SEEDS]
    by_a: Dict[str, List[Dict[str, Any]]] = {a: [] for a in abl_names}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_worker_ablation_seed, j) for j in jobs]):
            a, seed, res = fut.result()
            res["seed"] = seed
            by_a[a].append(res)

    # Load full reference per-seed results to compute paired Delta mean +/- SD
    main_data = json.loads((OUT_DIR / "table_main_and_diag.json").read_text())
    ref_by_seed = {int(d["seed"]): d for d in main_data["per_seed_csbelief"]}

    abl_agg: Dict[str, Any] = {}
    for a in abl_names:
        deltas = []
        for d in by_a[a]:
            ref = ref_by_seed[int(d["seed"])]
            deltas.append(
                {
                    "delta_mae": float(d["mae"]) - float(ref["mae"]),
                    "delta_crps": float(d["crps"]) - float(ref["crps"]),
                    "delta_tag_err": (
                        float(d["tag_err"]) - float(ref["tag_err"])
                        if (np.isfinite(d.get("tag_err", float("nan"))) and ref.get("tag_err") is not None)
                        else float("nan")
                    ),
                    "delta_fes_frac_err": (
                        float(d["o_layer_frac_mae"]) - float(ref["o_layer_frac_mae"])
                        if (np.isfinite(d.get("o_layer_frac_mae", float("nan"))) and ref.get("o_layer_frac_mae") is not None)
                        else float("nan")
                    ),
                    "delta_mpiw": float(d["mpiw_95"]) - float(ref["mpiw_95"]),
                    "e_bal": float(d["e_bal"]),
                }
            )
        abl_agg[a] = _agg_seeds(
            deltas, ["delta_mae", "delta_crps", "delta_tag_err", "delta_fes_frac_err", "delta_mpiw", "e_bal"]
        )

    _save_json(out_path, abl_agg)
    print(f"Saved {out_path}", flush=True)


def run_stage_sensitivity(max_epochs: int, workers: int) -> None:
    out_path = OUT_DIR / "table_sensitivity.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 5: Sensitivity Analysis (Table VIII, all 6 sweeps x 3 seeds) ===", flush=True)
    base_cfg = CsBELIEFConfig(num_sites=2048)
    grid = build_sensitivity_grid(base_cfg)
    sens_seeds = SEEDS[:3]  # 3 fixed seeds across 20 configs = 60 runs
    jobs = []
    for pname, items in grid.items():
        for vlabel, c in items:
            for s in sens_seeds:
                jobs.append((pname, vlabel, c, s, max_epochs))

    by_param: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        p: {vl: [] for vl, _ in items} for p, items in grid.items()
    }
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_worker_sensitivity_item, j) for j in jobs]):
            pname, vlabel, seed, res = fut.result()
            res["seed"] = seed
            by_param[pname][vlabel].append(res)

    # Reference runtime = bp_iterations=6 for training sweeps, and S=512 for eval-only posterior_samples sweep
    ref_rt = float(np.mean([d["runtime_sec"] for d in by_param["bp_iterations"]["6"]]))
    ref_eval_rt = float(np.mean([d["runtime_sec"] for d in by_param["posterior_samples"]["512"]]))
    sens_agg: Dict[str, Any] = {}
    for pname, val_map in by_param.items():
        sens_agg[pname] = {}
        all_setting_runs = []
        denom = ref_eval_rt if pname == "posterior_samples" else ref_rt
        for vlabel, runs in val_map.items():
            for r in runs:
                r["runtime_rel"] = float(r["runtime_sec"]) / max(denom, 1e-6)
            sens_agg[pname][vlabel] = _agg_seeds(runs, ["mae", "crps", "picp_95", "e_bal", "runtime_rel"])
            all_setting_runs.extend(runs)
        # Summary across the sweep values (for compact Table VIII single-row-per-setting display)
        sens_agg[pname]["_sweep_summary"] = _agg_seeds(
            all_setting_runs, ["mae", "crps", "picp_95", "e_bal", "runtime_rel"]
        )

    _save_json(out_path, sens_agg)
    print(f"Saved {out_path}", flush=True)


def run_stage_rollout_dropout_runtime_cf() -> None:
    out_path = OUT_DIR / "table_rollout_runtime_cf.json"
    if out_path.exists():
        print(f"[skip] {out_path} already exists.")
        return

    print(f"\n=== Stage 6: Zenodo 50-yr Rollout, Zenodo Dropout, Batch-64 Runtime Profile (Table XI), Counterfactuals ===", flush=True)
    torch.set_num_threads(4)
    ws, _ = load_zenodo_multicomp()
    cfg = CsBELIEFConfig(num_sites=2048)

    # 1. Zenodo 50-yr rollout stability + Zenodo evidence-removal across all 5 trained checkpoints
    lh_zenodo_seeds = {h: [] for h in ("10_yr", "30_yr", "50_yr")}
    zenodo_dropout_seeds = []
    cf_seed11 = None
    species_fals_11 = None
    confounding_11 = None
    pathway_11 = None

    for seed in SEEDS:
        tr_ws, vl_ws, te_raw = split_blocked_by_site(ws, seed=seed)
        te_m = apply_masked_compartment_split(te_raw, seed=seed)
        _, _, _, _, te_b = _prep_loaders(tr_ws, vl_ws, te_m, batch_size=64)

        m = CsBELIEFTwin(cfg)
        ckpt = OUT_DIR / "checkpoints" / f"csbelief_zenodo_seed{seed}.pt"
        if ckpt.exists():
            m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        m.eval()

        b0 = te_b[0]
        lh = evaluate_long_horizon_stability(
            m,
            init_dep_bq_m2=b0["init_dep_bq_m2"][:16],
            covariates_fixed=b0["covariates"][:16, -1],
            site_idx=b0["site_idx"][:16],
            species_idx=b0["species_idx"][:16],
            forest_type_idx=b0["forest_type_idx"][:16],
            horizons=(10, 30, 50),
            num_samples=256,
        )
        for h in ("10_yr", "30_yr", "50_yr"):
            lh_zenodo_seeds[h].append(lh[h])

        ev_z = run_evidence_removal_calibration(m, b0, num_samples=128)
        zenodo_dropout_seeds.append(ev_z)

        if seed == 11:
            cf_seed11 = run_all_counterfactuals(m, b0, num_samples=256)
            species_fals_11 = evaluate_species_stem_falsification(m, b0, num_samples=256)
            confounding_11 = diagnose_fes_uptake_confounding(m, b0, num_mc=24)
            with torch.no_grad():
                o11 = m(b0, num_samples=128)
            present = sorted(set(int(x) for x in b0["obs_comp"][b0["obs_mask"] > 0.5].tolist()))
            pathway_11 = posterior_pathway_attribution(o11, observed_compartments=present)

    lh_zenodo_agg = {
        h: _agg_seeds(lh_zenodo_seeds[h], ["inventory_closure_error", "negative_pool_frequency", "median_posterior_cv"])
        for h in ("10_yr", "30_yr", "50_yr")
    }
    zd_keys = list(zenodo_dropout_seeds[0].keys())
    zd_agg = {
        k: _agg_seeds([d[k] for d in zenodo_dropout_seeds], ["delta_mae", "delta_w95"])
        for k in zd_keys
    }

    # 2. Exact batch-size-64 computational profile (Table XI)
    tr_ws, vl_ws, te_raw = split_blocked_by_site(ws, seed=11)
    sc = CovariateRobustScaler().fit(tr_ws)
    b64 = collate_site_windows(sc.transform_windows(tr_ws[:64]))
    runtime_profile = {}
    for pname in ("Transformer", "Mamba-2", "Deep factor graph", "CsBELIEF-Twin"):
        pm = build_model(pname, cfg, seed=11)
        runtime_profile[pname] = profile_model_runtime(pm, b64, n_warmup=2, n_runs=5, num_samples=64)
        print(
            f"[Prof] {pname:20s} | Params={runtime_profile[pname]['params_m']:.3f}M "
            f"| {runtime_profile[pname]['ms_per_batch']:.1f} ms/batch | Peak={runtime_profile[pname]['peak_gb']:.4f} GB",
            flush=True,
        )

    _save_json(
        out_path,
        {
            "long_horizon_zenodo": lh_zenodo_agg,
            "evidence_removal_zenodo": zd_agg,
            "runtime_profile_bs64": runtime_profile,
            "counterfactuals": cf_seed11,
            "species_stem_falsification": species_fals_11,
            "fes_uptake_confounding": confounding_11,
            "pathway_attribution": pathway_11,
        },
    )
    print(f"Saved {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "main", "splits", "process", "ablations", "sensitivity", "final"], default="all")
    parser.add_argument("--epochs-main", type=int, default=35)
    parser.add_argument("--epochs-aux", type=int, default=25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "main"):
        run_stage_main(args.epochs_main, args.workers)
    if args.stage in ("all", "splits"):
        run_stage_splits(args.epochs_aux, args.workers)
    if args.stage in ("all", "process"):
        run_stage_process_aux(args.epochs_aux, args.workers)
    if args.stage in ("all", "ablations"):
        run_stage_ablations(args.epochs_aux, args.workers)
    if args.stage in ("all", "sensitivity"):
        run_stage_sensitivity(args.epochs_aux, args.workers)
    if args.stage in ("all", "final"):
        run_stage_rollout_dropout_runtime_cf()


if __name__ == "__main__":
    main()
