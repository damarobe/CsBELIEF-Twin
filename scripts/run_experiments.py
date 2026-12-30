#!/usr/bin/env python3
"""End-to-end experimental runner for CsBELIEF-Twin (Sections VII-X, Tables III-X).

Supports:
  --dataset simulated  Full multi-compartment + process + 134Cs + 50-yr simulated benchmark
  --dataset zenodo     Real Hashimoto et al. (2020) Zenodo Fukushima forest database (CsDB-ver1.1.xlsx)
  --mode quick         Fast verification (1 seed, fewer epochs, subset of sweeps)
  --mode full          Full paper protocol (5 fixed seeds {11,29,47,71,101}, 300 epoch cap)

Outputs structured JSON results and formatted summary tables to --output-dir.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from csbelief_twin.encoder import FOREST_TYPE_TO_IDX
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


def _collect_predictions(
    model: object,
    batches: List[Dict[str, torch.Tensor]],
    num_samples: int = 128,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Run inference over a list of batches and aggregate all Table IV/V metrics by site."""
    ys, mus, sigs, cens, sites, mtypes, comps, deps, ebals = [], [], [], [], [], [], [], [], []
    is_torch = isinstance(model, torch.nn.Module)
    if is_torch:
        dev = device if device is not None else next(model.parameters()).device
        model.eval()

    with torch.no_grad():
        for batch in batches:
            if is_torch:
                b_dev = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in batch.items()}
                out = model(b_dev, num_samples=num_samples) if hasattr(model, "bp") else model(b_dev)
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
            sites.append(site_grid[eval_mask])
            mtypes.append(batch["obs_meas_type"].numpy()[eval_mask])
            comps.append(batch["obs_comp"].numpy()[eval_mask])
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
        site_ids=np.concatenate(sites),
        meas_types=np.concatenate(mtypes),
        compartments=np.concatenate(comps),
        soil_dep_bq_m2=np.concatenate(deps),
        e_bal_values=np.concatenate(ebals) if ebals else None,
    )


def _prepare_loaders(
    train_ws: List[SiteWindow],
    val_ws: List[SiteWindow],
    test_ws: List[SiteWindow],
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]]]:
    scaler = CovariateRobustScaler().fit(train_ws)
    tr_s = scaler.transform_windows(train_ws)
    vl_s = scaler.transform_windows(val_ws) if val_ws else []
    te_s = scaler.transform_windows(test_ws) if test_ws else []

    tr_loader = DataLoader(ForestSiteDataset(tr_s), batch_size=batch_size, shuffle=True, collate_fn=collate_site_windows)
    vl_loader = DataLoader(ForestSiteDataset(vl_s), batch_size=batch_size, shuffle=False, collate_fn=collate_site_windows)
    te_loader = DataLoader(ForestSiteDataset(te_s), batch_size=batch_size, shuffle=False, collate_fn=collate_site_windows)
    tr_batches = [b for b in DataLoader(ForestSiteDataset(tr_s), batch_size=batch_size, shuffle=False, collate_fn=collate_site_windows)]
    te_batches = [b for b in te_loader]
    return tr_loader, vl_loader, te_loader, tr_batches, te_batches


def _build_model(name: str, cfg: CsBELIEFConfig, seed: int) -> object:
    if name == "RandomForest":
        return RandomForestBaseline(seed=seed, n_estimators=100)
    if name == "XGBoost":
        return XGBoostBaseline(seed=seed, n_estimators=100)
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
    raise ValueError(f"Unknown model name: {name}")


def _sanitize_json(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CsBELIEF-Twin study experiments.")
    parser.add_argument("--dataset", choices=["simulated", "zenodo"], default="simulated")
    parser.add_argument("--zenodo-path", type=str, default="data_raw/CsDB-ver1.1.xlsx")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--max-epochs", type=int, default=None)
    args = parser.parse_args()

    torch.set_num_threads(2)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CsBELIEFConfig()
    if args.mode == "quick":
        seeds = (11,)
        max_epochs = args.max_epochs or 5
        warmup_epochs = 1
        patience = 5
        batch_size = 16
        train_samples = 16
        eval_samples = 32
        n_sim_sites = 24
        n_boot = 500
    else:
        seeds = cfg.training.seeds
        max_epochs = args.max_epochs or cfg.training.max_epochs
        warmup_epochs = cfg.training.warmup_epochs
        patience = cfg.training.early_stopping_patience
        batch_size = cfg.training.batch_size
        train_samples = cfg.training.train_posterior_samples
        eval_samples = cfg.training.test_posterior_samples
        n_sim_sites = 60
        n_boot = 10000

    # ---- Load dataset ----
    if args.dataset == "zenodo":
        windows, data_stats = load_fukushima_zenodo_db(
            args.zenodo_path,
            max_records=3000 if args.mode == "quick" else None,
            min_obs_per_site=4,
        )
        print(f"Loaded Zenodo CsDB: {data_stats}")
    else:
        windows = simulate_fukushima_forest_dataset(n_sites=n_sim_sites, n_years=10, seed=11)
        data_stats = {"n_sites": len(windows), "source": "simulated_fukushima_10yr"}
        print(f"Simulated Fukushima multi-compartment dataset: {len(windows)} sites")

    # Adjust num_sites embedding size to cover all loaded sites
    cfg.num_sites = max(cfg.num_sites, len(windows) + 4)

    # T2 blocked-site split + T1 masked-compartment evaluation on test sites
    tr_ws, vl_ws, te_ws_raw = split_blocked_by_site(windows, seed=11)
    te_ws = apply_masked_compartment_split(te_ws_raw, seed=11)
    tr_loader, vl_loader, _, tr_batches, te_batches = _prepare_loaders(tr_ws, vl_ws, te_ws, batch_size)

    model_names = [
        "RandomForest",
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
    ]

    # ---- 1. Main Comparison (Table IV) & Process Reconstruction (Table V) ----
    main_results: Dict[str, Dict[str, object]] = {}
    trained_csbelief: Optional[CsBELIEFTwin] = None
    per_site_maps: Dict[str, Dict[str, Dict[int, float]]] = {}

    for mname in model_names:
        seed_metrics: List[Dict[str, object]] = []
        for s in seeds:
            set_global_seed(s)
            model = _build_model(mname, cfg, seed=s)
            if isinstance(model, torch.nn.Module):
                model, _ = train_model(
                    model,
                    tr_loader,
                    vl_loader if len(vl_ws) > 0 else None,
                    learning_rate=cfg.training.learning_rate,
                    weight_decay=cfg.training.weight_decay,
                    warmup_epochs=warmup_epochs,
                    max_epochs=max_epochs,
                    early_stopping_patience=patience,
                    grad_clip_norm=cfg.training.grad_clip_norm,
                    seed=s,
                    train_num_samples=train_samples,
                    val_num_samples=eval_samples,
                )
            else:
                model.fit(tr_batches)

            res = _collect_predictions(model, te_batches, num_samples=eval_samples)
            seed_metrics.append(res)
            if mname == "CsBELIEF-Twin" and trained_csbelief is None:
                trained_csbelief = model

        # Aggregate mean +/- std across seeds
        scalar_keys = [
            "mae", "nrmse", "r2", "crps", "nll", "picp_95", "mpiw_95", "e_bal", "tag_err",
            "exchangeable_frac_mae", "o_layer_frac_mae", "migration_center_mae",
            "canopy_flux_re", "litterfall_flux_re",
        ]
        agg = {}
        for k in scalar_keys:
            vals = [m[k] for m in seed_metrics if k in m and np.isfinite(m[k])]
            agg[k] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
            }
        main_results[mname] = agg
        per_site_maps[mname] = {
            "mae": seed_metrics[0].get("per_site_mae", {}),
            "crps": seed_metrics[0].get("per_site_crps", {}),
            "nll": seed_metrics[0].get("per_site_nll", {}),
        }
        print(
            f"  {mname:28s} | MAE={agg['mae']['mean']:.4f} | CRPS={agg['crps']['mean']:.4f} "
            f"| PICP95={agg['picp_95']['mean']:.3f} | E_bal={agg['e_bal']['mean']:.2e}"
        )

    assert trained_csbelief is not None

    # ---- 2. Pairwise Wilcoxon + Holm Statistical Tests vs CsBELIEF-Twin ----
    stat_tests: Dict[str, object] = {}
    for mname in model_names:
        if mname == "CsBELIEF-Twin":
            continue
        stat_tests[mname] = wilcoxon_holm_comparison(
            per_site_maps[mname], per_site_maps["CsBELIEF-Twin"], n_bootstrap=n_boot, seed=11
        )

    # ---- 3. Generalization by Split Type (Table V / tab:split) ----
    split_results: Dict[str, object] = {"blocked_site": main_results["CsBELIEF-Twin"]}
    # Random-record diagnostic
    rr_tr, rr_te = split_random_record_diagnostic(windows, seed=11)
    rr_tr_l, _, _, _, rr_te_b = _prepare_loaders(rr_tr, [], rr_te, batch_size)
    m_rr, _ = train_model(
        CsBELIEFTwin(cfg), rr_tr_l, None, max_epochs=max_epochs, warmup_epochs=warmup_epochs,
        seed=11, train_num_samples=train_samples, val_num_samples=eval_samples
    )
    split_results["random_record_diagnostic"] = _collect_predictions(m_rr, rr_te_b, num_samples=eval_samples)

    # Blocked forest type (withhold deciduous broadleaf)
    ft_tr, ft_vl, ft_te = split_blocked_by_forest_type(windows, FOREST_TYPE_TO_IDX["deciduous_broadleaf"], seed=11)
    if ft_tr and ft_te:
        ft_te_m = apply_masked_compartment_split(ft_te, seed=11)
        ft_tr_l, ft_vl_l, _, _, ft_te_b = _prepare_loaders(ft_tr, ft_vl, ft_te_m, batch_size)
        m_ft, _ = train_model(
            CsBELIEFTwin(cfg), ft_tr_l, ft_vl_l if ft_vl else None, max_epochs=max_epochs,
            warmup_epochs=warmup_epochs, seed=11, train_num_samples=train_samples, val_num_samples=eval_samples
        )
        split_results["blocked_forest_type"] = _collect_predictions(m_ft, ft_te_b, num_samples=eval_samples)

    # Chronological 2019-2020 forecasting (T4)
    ch_tr, ch_vl, ch_te = split_chronological(windows, train_end_yr=5.8, val_end_yr=7.8)
    if ch_tr and ch_te:
        ch_tr_l, ch_vl_l, _, _, ch_te_b = _prepare_loaders(ch_tr, ch_vl, ch_te, batch_size)
        m_ch, _ = train_model(
            CsBELIEFTwin(cfg), ch_tr_l, ch_vl_l if ch_vl else None, max_epochs=max_epochs,
            warmup_epochs=warmup_epochs, seed=11, train_num_samples=train_samples, val_num_samples=eval_samples
        )
        split_results["chronological_2019_2020"] = _collect_predictions(m_ch, ch_te_b, num_samples=eval_samples)

    # ---- 4. Ablation Study (Table VI) ----
    ablation_results: Dict[str, object] = {}
    full_ref = main_results["CsBELIEF-Twin"]
    abl_configs = build_ablation_configs(cfg)
    abl_keys = (
        ["no_exact_decay", "no_fes_factor", "no_k_nh4_competition", "no_neural_residuals", "no_conservation_projection"]
        if args.mode == "quick"
        else [k for k in abl_configs if k != "full_csbelief_twin"]
    )
    for aname in abl_keys:
        acfg = abl_configs[aname]
        m_a, _ = train_model(
            CsBELIEFTwin(acfg), tr_loader, vl_loader if vl_ws else None,
            max_epochs=max_epochs, warmup_epochs=warmup_epochs, seed=11,
            train_num_samples=train_samples, val_num_samples=eval_samples,
        )
        ares = _collect_predictions(m_a, te_batches, num_samples=eval_samples)
        ablation_results[aname] = {
            "delta_mae": ares["mae"] - full_ref["mae"]["mean"],
            "delta_crps": ares["crps"] - full_ref["crps"]["mean"],
            "delta_tag_err": ares["tag_err"] - full_ref["tag_err"]["mean"],
            "delta_mpiw": ares["mpiw_95"] - full_ref["mpiw_95"]["mean"],
            "e_bal": ares["e_bal"],
        }

    # ---- 5. Diagnostics, Identifiability, Falsification, Evidence-Removal, Long-Horizon, Counterfactuals ----
    diag_test = compute_bp_diagnostics(trained_csbelief, te_batches, num_samples=eval_samples)
    sample_batch = te_batches[0]
    with torch.no_grad():
        out_iso = trained_csbelief(sample_batch, num_samples=eval_samples, propagate_cs134=True)
    if "n_mean_134" in out_iso:
        diag_test.update(
            compute_cross_isotope_consistency(
                out_iso["n_mean"], out_iso["n_mean_134"], sample_batch["times_yr"], sample_batch["init_cs134_ratio"]
            )
        )
    if "stable_cs_aboveground" in sample_batch:
        diag_test["cs137_cs133_late_cv"] = compute_stable_cs_late_phase_cv(
            out_iso["n_mean"], sample_batch["stable_cs_aboveground"], sample_batch["times_yr"]
        )

    present_comps = sorted(set(int(x) for x in sample_batch["obs_comp"][sample_batch["obs_mask"] > 0.5].tolist()))
    pathway_attr = posterior_pathway_attribution(out_iso, observed_compartments=present_comps)
    confounding = diagnose_fes_uptake_confounding(trained_csbelief, sample_batch, num_mc=24)
    species_fals = evaluate_species_stem_falsification(trained_csbelief, sample_batch, num_samples=eval_samples)
    ev_removal = run_evidence_removal_calibration(trained_csbelief, sample_batch, num_samples=eval_samples)

    # 50-year rollout stability (Table IX)
    long_horizon = evaluate_long_horizon_stability(
        trained_csbelief,
        init_dep_bq_m2=sample_batch["init_dep_bq_m2"],
        covariates_fixed=sample_batch["covariates"][:, -1],
        site_idx=sample_batch["site_idx"],
        species_idx=sample_batch["species_idx"],
        forest_type_idx=sample_batch["forest_type_idx"],
        horizons=(10, 30, 50),
        num_samples=eval_samples,
    )

    # Counterfactuals (Section X)
    counterfactuals = run_all_counterfactuals(trained_csbelief, sample_batch, num_samples=eval_samples)

    # Computational profile (Table X)
    runtime_profile = {}
    for pname in ("Transformer", "Mamba-2", "Deep factor graph", "CsBELIEF-Twin"):
        pm = trained_csbelief if pname == "CsBELIEF-Twin" else _build_model(pname, cfg, seed=11)
        runtime_profile[pname] = profile_model_runtime(pm, sample_batch, n_warmup=1, n_runs=3, num_samples=64)

    summary = {
        "dataset": args.dataset,
        "mode": args.mode,
        "data_stats": data_stats,
        "main_comparison": main_results,
        "wilcoxon_holm_vs_csbelief": stat_tests,
        "split_generalization": split_results,
        "ablation_study": ablation_results,
        "diagnostics": diag_test,
        "pathway_attribution": pathway_attr,
        "fes_uptake_confounding": confounding,
        "species_stem_falsification": species_fals,
        "evidence_removal_calibration": ev_removal,
        "long_horizon_stability": long_horizon,
        "counterfactuals": counterfactuals,
        "runtime_profile": runtime_profile,
    }

    out_json = out_dir / f"results_{args.dataset}_{args.mode}.json"
    out_json.write_text(json.dumps(_sanitize_json(summary), indent=2))
    print(f"\nSaved complete experiment report to {out_json}")


if __name__ == "__main__":
    main()
