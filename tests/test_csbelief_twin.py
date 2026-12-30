"""Comprehensive unit and integration tests for CsBELIEF-Twin."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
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
from csbelief_twin.config import AblationConfig, CsBELIEFConfig
from csbelief_twin.data import (
    CovariateRobustScaler,
    ForestSiteDataset,
    apply_masked_compartment_split,
    collate_site_windows,
    load_fukushima_zenodo_db,
    simulate_fukushima_forest_dataset,
    split_blocked_by_forest_type,
    split_blocked_by_site,
    split_chronological,
)
from csbelief_twin.encoder import FOREST_TYPE_TO_IDX
from csbelief_twin.evaluation.ablations import build_ablation_configs, build_sensitivity_grid
from csbelief_twin.evaluation.counterfactuals import run_all_counterfactuals
from csbelief_twin.evaluation.diagnostics import (
    build_evidence_support_graph,
    compute_bp_diagnostics,
    compute_cross_isotope_consistency,
    compute_stable_cs_late_phase_cv,
    diagnose_fes_uptake_confounding,
    evaluate_long_horizon_stability,
    evaluate_species_stem_falsification,
    profile_model_runtime,
    run_evidence_removal_calibration,
)
from csbelief_twin.evaluation.metrics import (
    compute_point_metrics,
    compute_probabilistic_metrics,
    crps_gaussian_np,
    crps_samples_np,
)
from csbelief_twin.evaluation.stats import wilcoxon_holm_comparison
from csbelief_twin.factors import ObservationFactorModel
from csbelief_twin.model import CsBELIEFTwin
from csbelief_twin.physics import (
    COMPARTMENT_TO_IDX,
    HALF_LIFE_CS134_YR,
    HALF_LIFE_CS137_YR,
    NUM_INTERNAL,
    activity_to_atoms,
    apply_exact_decay,
    atoms_to_activity,
    compute_inventory_closure_error,
    project_conservation_manifold,
)
from csbelief_twin.trainer import train_model


def test_exact_decay_and_atom_activity_roundtrip() -> None:
    """Verify Eq. (1), (4), (6): exact IAEA half-lives and atom <-> activity bijection."""
    n0 = torch.tensor([1000.0, 5000.0], dtype=torch.float64)
    # After 1 half-life, exactly half remains
    n_half_137 = apply_exact_decay(n0, HALF_LIFE_CS137_YR, isotope=137)
    n_half_134 = apply_exact_decay(n0, HALF_LIFE_CS134_YR, isotope=134)
    assert torch.allclose(n_half_137, 0.5 * n0, atol=1e-12, rtol=1e-12)
    assert torch.allclose(n_half_134, 0.5 * n0, atol=1e-12, rtol=1e-12)

    # Atom <-> activity bijection
    act = atoms_to_activity(n0, isotope=137)
    n_back = activity_to_atoms(act, isotope=137)
    assert torch.allclose(n_back, n0, atol=1e-10, rtol=1e-12)


def test_conservation_manifold_projection_exact_closure_and_nonnegativity() -> None:
    """Verify Eq. (7)-(8): Pi_cons enforces exact sum_c n_c = b and n_c >= 0 even under extreme shifts."""
    torch.manual_seed(11)
    samples = torch.exp(torch.randn(4, 32, NUM_INTERNAL))
    # Force some very large and very small values to stress active-set non-negativity
    samples[:, :, 0] *= 100.0
    samples[:, :, 5] *= 1e-4
    target_b = torch.full((4, 32), 50.0)

    proj = project_conservation_manifold(samples, target_b)
    assert torch.all(proj >= 0.0)
    sums = proj.sum(dim=-1)
    rel_err = torch.abs(sums - target_b) / target_b
    assert float(rel_err.max().item()) < 1e-6


def test_censored_tobit_likelihood_gradients() -> None:
    """Verify Eq. (15) left-censored Tobit likelihood produces finite loss and proper gradient sign."""
    y_lod = torch.tensor([[3.0, 3.0]])
    mu = torch.tensor([[2.0, 5.0]], requires_grad=True)  # first below LOD (good), second above LOD (bad)
    sigma = torch.tensor([[0.5, 0.5]])
    is_cens = torch.tensor([[1.0, 1.0]])
    mask = torch.tensor([[1.0, 1.0]])

    loss = ObservationFactorModel.observation_nll(y_lod, mu, sigma, is_cens, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert mu.grad is not None
    # Pushing mu down reduces censored NLL -> positive dL/dmu, stronger for mu > LOD
    assert float(mu.grad[0, 1].item()) > float(mu.grad[0, 0].item()) > 0.0


def test_csbelief_forward_loss_exact_closure_and_cs134() -> None:
    """Verify Algorithm 1 forward pass, Eq. (20) loss, E_bal ~ 0, and 134Cs cross-isotope consistency."""
    windows = simulate_fukushima_forest_dataset(n_sites=8, n_years=5, seed=11)
    scaler = CovariateRobustScaler().fit(windows)
    batch = collate_site_windows(scaler.transform_windows(windows))

    cfg = CsBELIEFConfig(num_sites=32)
    model = CsBELIEFTwin(cfg)
    out = model(batch, num_samples=32, check_convergence=True, propagate_cs134=True)

    assert out["n_samples"].shape == (8, 5, 32, 13)
    assert torch.all(out["n_samples"] >= 0.0)
    # Hard conservation projection guarantees numerical closure residual ~ 0
    assert float(out["e_bal"].mean().item()) < 1e-4

    loss_dict = model.compute_loss(batch, out)
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()
    # Verify gradients flow through encoder, ecological factors, and BP residuals
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 10 and all(math.isfinite(g) for g in grad_norms)

    # Cross-isotope 134Cs/137Cs consistency
    iso_diag = compute_cross_isotope_consistency(
        out["n_mean"], out["n_mean_134"], batch["times_yr"], batch["init_cs134_ratio"]
    )
    assert math.isfinite(iso_diag["cs134_cs137_log_ratio_mae"])
    assert iso_diag["cs134_cs137_log_ratio_mae"] < 0.5

    # Stable 137Cs/133Cs late-phase CV
    cv = compute_stable_cs_late_phase_cv(out["n_mean"], batch["stable_cs_aboveground"], batch["times_yr"])
    assert math.isfinite(cv) and cv >= 0.0


def test_all_9_ablations_and_sensitivity_grid() -> None:
    """Verify every single ablation variant in Table VI and sensitivity grid in Table VII."""
    windows = simulate_fukushima_forest_dataset(n_sites=4, n_years=3, seed=29)
    scaler = CovariateRobustScaler().fit(windows)
    batch = collate_site_windows(scaler.transform_windows(windows))

    base_cfg = CsBELIEFConfig(num_sites=16, bp_iterations=2)
    abl_cfgs = build_ablation_configs(base_cfg)
    assert len(abl_cfgs) == 10  # 9 ablations + full

    for name, cfg in abl_cfgs.items():
        m = CsBELIEFTwin(cfg)
        out = m(batch, num_samples=16)
        loss = m.compute_loss(batch, out)["loss"]
        assert torch.isfinite(loss), f"Non-finite loss in ablation {name}"
        if name == "no_exact_decay":
            assert m.eco_model.get_learned_half_life_yr() is not None
        else:
            assert m.eco_model.get_learned_half_life_yr() is None

    sens_grid = build_sensitivity_grid(base_cfg)
    assert set(sens_grid.keys()) == {
        "bp_iterations", "damping_rho", "residual_width", "posterior_samples", "lambda_fac", "lambda_cal"
    }


def test_all_10_baselines_forward_and_train() -> None:
    """Verify all 10 comparative baselines from Table IV execute cleanly on identical site-windows."""
    windows = simulate_fukushima_forest_dataset(n_sites=6, n_years=4, seed=47)
    scaler = CovariateRobustScaler().fit(windows)
    scaled = scaler.transform_windows(windows)
    batch = collate_site_windows(scaled)
    cfg = CsBELIEFConfig(num_sites=16, bp_iterations=2)

    # Tabular baselines
    for cls in (RandomForestBaseline, XGBoostBaseline):
        b = cls(seed=11, n_estimators=10).fit([batch])
        pred = b.predict_batch(batch)
        assert pred["obs_mu_pred"].shape == batch["obs_y"].shape

    # PyTorch baselines
    for cls in (
        GRUDModel,
        TransformerBaseline,
        Mamba2Baseline,
        NeuralCDEBaseline,
        LatentODEBaseline,
        CompartmentModelBaseline,
        HierarchicalBayesianCompartmentBaseline,
        DeepFactorGraphBaseline,
    ):
        m = cls(cfg)
        out = m(batch, num_samples=16) if hasattr(m, "bp") else m(batch)
        loss = m.compute_loss(batch, out)["loss"]
        assert torch.isfinite(loss), f"Non-finite loss in baseline {cls.__name__}"
        loss.backward()


def test_splits_leakage_free_and_chronological() -> None:
    """Verify blocked-site, forest-type, masked-compartment, and chronological splits never leak."""
    windows = simulate_fukushima_forest_dataset(n_sites=20, n_years=10, seed=11)

    tr, vl, te = split_blocked_by_site(windows, seed=11)
    tr_ids = {w.site_group_id for w in tr}
    vl_ids = {w.site_group_id for w in vl}
    te_ids = {w.site_group_id for w in te}
    assert tr_ids.isdisjoint(vl_ids) and tr_ids.isdisjoint(te_ids) and vl_ids.isdisjoint(te_ids)

    # T1 masked compartment: hidden compartment has conditioning=0, eval_target=1
    masked = apply_masked_compartment_split(te, seed=11)
    has_masked = any(
        (r.is_conditioning == 0.0 and r.is_eval_target == 1.0)
        for w in masked
        for step in w.observations_by_step
        for r in step
    )
    assert has_masked

    # T3 forest-type withholding
    ft_tr, _, ft_te = split_blocked_by_forest_type(windows, FOREST_TYPE_TO_IDX["deciduous_broadleaf"], seed=11)
    assert all(w.forest_type_idx != FOREST_TYPE_TO_IDX["deciduous_broadleaf"] for w in ft_tr)
    assert all(w.forest_type_idx == FOREST_TYPE_TO_IDX["deciduous_broadleaf"] for w in ft_te)

    # T4 chronological: future test targets never leak into conditioning
    ch_tr, ch_vl, ch_te = split_chronological(windows, train_end_yr=5.8, val_end_yr=7.8)
    assert all(float(w.times_yr.max()) <= 5.8 for w in ch_tr)
    for w in ch_te:
        for t_val, step in zip(w.times_yr, w.observations_by_step):
            for r in step:
                if float(t_val) > 7.8:
                    assert r.is_conditioning == 0.0 and r.is_eval_target == 1.0


def test_diagnostics_counterfactuals_rollout_and_stats() -> None:
    """Verify 50-yr rollout, 5 counterfactuals, evidence removal, identifiability, support graph, and Wilcoxon+Holm."""
    windows = simulate_fukushima_forest_dataset(n_sites=6, n_years=4, seed=71)
    scaler = CovariateRobustScaler().fit(windows)
    batch = collate_site_windows(scaler.transform_windows(windows))
    cfg = CsBELIEFConfig(num_sites=16, bp_iterations=3)
    model = CsBELIEFTwin(cfg)

    # Diagnostics
    bp_diag = compute_bp_diagnostics(model, [batch], eval_max_iters=6, num_samples=16)
    assert 0.0 <= bp_diag["bp_convergence_rate_pct"] <= 100.0

    # Support graph
    sg = build_evidence_support_graph([COMPARTMENT_TO_IDX["exch"], COMPARTMENT_TO_IDX["sapwood"]])
    assert sg["F_E_root"]["within_2hop_evidence_count"] >= 2

    # Confounding & species falsification & evidence removal
    conf = diagnose_fes_uptake_confounding(model, batch, num_mc=10)
    assert len(conf["mean_correlation_matrix"]) == 4
    sp_f = evaluate_species_stem_falsification(model, batch, num_samples=32)
    assert math.isfinite(sp_f["cedar_heartwood_to_sapwood"])
    ev = run_evidence_removal_calibration(model, batch, num_samples=32)
    assert len(ev) == 6

    # 50-yr long-horizon stability
    lh = evaluate_long_horizon_stability(
        model,
        init_dep_bq_m2=batch["init_dep_bq_m2"],
        covariates_fixed=batch["covariates"][:, -1],
        site_idx=batch["site_idx"],
        species_idx=batch["species_idx"],
        forest_type_idx=batch["forest_type_idx"],
        horizons=(10, 30, 50),
        num_samples=32,
    )
    assert lh["50_yr"]["negative_pool_frequency"] == 0.0
    assert lh["50_yr"]["inventory_closure_error"] < 1e-4

    # All 5 counterfactuals
    cfs = run_all_counterfactuals(model, batch, num_samples=32)
    assert len(cfs) == 5
    # Potassium enrichment reduces root/wood uptake relative to control
    assert cfs["potassium_enrichment"]["relative_change_root"] <= 0.05

    # Runtime profiling
    prof = profile_model_runtime(model, batch, n_warmup=1, n_runs=2, num_samples=16)
    assert prof["params_m"] > 0.0 and prof["ms_per_batch"] > 0.0

    # Metrics & Wilcoxon+Holm
    rng = np.random.default_rng(11)
    y = rng.normal(0.0, 1.0, size=200)
    mu = y + rng.normal(0.0, 0.2, size=200)
    sig = np.full(200, 0.25)
    c_g = float(np.mean(crps_gaussian_np(y, mu, sig)))
    samples = mu[:, None] + sig[:, None] * rng.normal(size=(200, 500))
    c_s = float(np.mean(crps_samples_np(y, samples)))
    assert abs(c_g - c_s) < 0.03

    base_sites = {"mae": {i: 0.5 + 0.05 * i for i in range(10)}, "crps": {i: 0.4 + 0.04 * i for i in range(10)}}
    prop_sites = {"mae": {i: 0.3 + 0.04 * i for i in range(10)}, "crps": {i: 0.25 + 0.03 * i for i in range(10)}}
    st = wilcoxon_holm_comparison(base_sites, prop_sites, n_bootstrap=500, seed=11)
    assert st["mae"]["p_holm"] < 0.05 and st["mae"]["median_rel_improvement"] > 0.0


def test_real_zenodo_database_harmonization() -> None:
    """Verify real Hashimoto et al. (2020) CsDB-ver1.1.xlsx harmonizes into valid SiteWindows."""
    xlsx = Path("/home/antigravity/csbelief_twin/data_raw/CsDB-ver1.1.xlsx")
    if not xlsx.exists():
        pytest.skip("Zenodo CsDB-ver1.1.xlsx not present locally.")
    windows, stats = load_fukushima_zenodo_db(xlsx, max_records=600, min_obs_per_site=2)
    assert stats["total_rows"] > 10000
    assert len(windows) > 0
    assert stats["parsed_obs"] > 50

    scaler = CovariateRobustScaler().fit(windows)
    batch = collate_site_windows(scaler.transform_windows(windows[:4]))
    cfg = CsBELIEFConfig(num_sites=max(len(windows) + 4, 64), bp_iterations=2)
    model = CsBELIEFTwin(cfg)
    out = model(batch, num_samples=16)
    loss = model.compute_loss(batch, out)["loss"]
    assert torch.isfinite(loss)
    assert float(out["e_bal"].mean().item()) < 1e-4
