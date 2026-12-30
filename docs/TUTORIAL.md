# CsBELIEF-Twin Hands-On Tutorial

Welcome to the illustrated technical tutorial for **CsBELIEF-Twin** (*A Decay-Aware Deep Factor-Graph Digital Twin with Neural Belief Propagation for Forest Radiocesium Cycling*).

This guide walks through the scientific concepts, architecture, installation, live inference using our pre-trained Zenodo checkpoint, 50-year open-loop forecasting, and physically closed Forest 4.0 counterfactual simulations.

---

## 1. Why a Physics-Coded Factor-Graph Digital Twin?

Forecasting radiocesium ($^{137}\text{Cs}$, $T_{1/2}=30.018\text{ yr}$; auxiliary $^{134}\text{Cs}$, $T_{1/2}=2.0644\text{ yr}$) in contaminated forests faces an asymmetric-knowledge challenge:

- **What is known exactly:** Radioactive decay ($A = \lambda N$) and ecosystem-scale mass closure across internal pools plus external inputs/exports.
- **What is sparse and uncertain:** Ecological redistribution across 13 coupled compartments—canopy interception, litter turnover, organic-horizon (O-layer) decomposition, frayed-edge-site (FES) clay fixation, $\text{K}^+/\text{NH}_4^+$ root competition, fungal retention, species-specific sapwood/heartwood transport, and dissolved/particulate stream export.

Field monitoring records rarely observe all compartments simultaneously. Monolithic sequence networks (GRU-D, Transformer, Mamba-2, Neural CDE, Latent ODE) must impute missing channels or absorb them into unconstrained hidden states, causing poor cross-compartment transfer (`MAE 2.165–2.225`) and severe mass-balance violations ($E_{\text{bal}} = 0.424\text{–}0.713$). Conversely, purely classical compartment models preserve closure but cannot adapt to site heterogeneity (`MAE 1.436–1.437`).

**CsBELIEF-Twin** treats absence of a measurement simply as absence of an observation factor, updating only connected mechanisms via **damped Neural Gaussian Belief Propagation** and projecting onto the exact conservation manifold.

![CsBELIEF-Twin Architecture](figures/fig1_architecture_overview.png)

### The Four Architectural Layers

1. **Atom-Space State & Exact Decay (`csbelief_twin/physics.py`):**
   - Tracks all 13 compartments in atoms per ground area (`canopy`, `litter`, `organic`, `exch`, `FES`, `soilwater`, `fungi`, `root`, `sapwood`, `heartwood`, `foliage`, `stream_d`, `stream_p`).
   - Enforces exact IAEA radioactive decay analytically between actual sampling dates (not nominal years), coupling $^{134}\text{Cs}$ to the shared $^{137}\text{Cs}$ ecological partition with its faster decay constant.
2. **Method-Aware Evidence Encoder (`csbelief_twin/encoder.py`):**
   - Embeds measurement support (`Bq m⁻²` areal inventory vs. `Bq kg⁻¹` tissue/fungal concentration vs. depth-profile targets), dry/fresh mass conventions, tree species, and forest type into 64-dim context vectors without forcing incompatible units together.
   - Preserves below-detection-limit assays (`<LOD`, `ND`) with left-censored Tobit likelihoods.
3. **Nine Semi-Mechanistic Factors + Bounded Neural Residuals (`csbelief_twin/factors.py`):**
   - Encodes physically structured process priors (including finite-capacity FES clay fixation $C_F$, $\text{K}^+/\text{NH}_4^+$ Michaelis–Menten competition, species-conditioned wood partitioning, and dissolved/particulate runoff) refined by small 2-layer 128-unit residual MLPs.
4. **Damped Neural Gaussian BP + Delta-Method Conservation Projection (`csbelief_twin/bp.py`):**
   - Runs $K_{\text{BP}} = 6$ damped unscented Gaussian message-passing iterations ($\rho = 0.35$; converging on `98.6%` of held-out Zenodo test steps).
   - Applies covariance-weighted affine projection $\Pi_{\text{cons}}$ using log-normal delta-method covariance $\Sigma_c = n_c^2 \sigma_{z,c}^2$ plus active-set non-negativity, guaranteeing machine-precision closure ($E_{\text{bal}} = 4.9 \times 10^{-8}$) and strictly zero negative pools.

---

## 2. Installation & Quick Verification

```bash
# 1. Create and activate a Python 3.10+ virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install CsBELIEF-Twin (with test tools)
pip install --upgrade pip
pip install -e ".[dev]"

# 3. Verify all 9 physical invariant & integration tests pass
pytest -v
```

Expected output: `9 passed` (verifying IAEA decay constants, exact mass closure $E_{\text{bal}} < 10^{-6}$, non-negativity, Tobit censoring, BP convergence, all 10 baselines, ablations, and counterfactuals).

---

## 3. Working with the Harmonized Fukushima Dataset

The bundled Zenodo dataset (`data_raw/CsDB-ver1.1.xlsx`, 16,480 records, 2011–2017; DOI `10.5281/zenodo.4268843`) is pre-harmonized in `outputs/zenodo_harmonized.pkl` and can be rebuilt from scratch at any time:

```python
from pathlib import Path
from csbelief_twin.data.harmonizer import load_zenodo_csdb
from csbelief_twin.data.splits import split_blocked_by_site, apply_masked_compartment_split
from csbelief_twin.data.schema import CovariateRobustScaler, collate_site_windows

# Parse directly from Excel (or load cached outputs/zenodo_harmonized.pkl)
windows, meta = load_zenodo_csdb(Path("data_raw/CsDB-ver1.1.xlsx"))
print(meta)
# {'total_rows': 16480, 'parsed_obs': 14459, 'tree_obs': 8176, 'soil_obs': 4646,
#  'mushroom_obs': 1637, 'soil_profiles': 1069, 'n_sites': 671}

# Filter to the 586 multi-compartment stands (>=2 compartments & >=4 obs)
mc_windows = [
    w for w in windows
    if len({r.compartment_idx for s in w.observations_by_step for r in s}) >= 2
    and sum(len(s) for s in w.observations_by_step) >= 4
]
print(f"Multi-compartment benchmark sites: {len(mc_windows)}")

# Strict site-blocked split + leak-free robust covariate scaling
train_ws, val_ws, test_raw = split_blocked_by_site(mc_windows, seed=11)
test_ws = apply_masked_compartment_split(test_raw, seed=11)
scaler = CovariateRobustScaler().fit(train_ws)
batch = collate_site_windows(scaler.transform_windows(test_ws[:16]))
```

---

## 4. Live Inference & Diagnostics with a Pre-Trained Twin

All five trained Zenodo checkpoints (`seed ∈ {11, 29, 47, 71, 101}`) are bundled under `outputs/manuscript/checkpoints/`. You can run calibrated posterior inference immediately without retraining:

```python
import torch
from csbelief_twin.config import CsBELIEFConfig
from csbelief_twin.model import CsBELIEFTwin
from csbelief_twin.evaluation.diagnostics import (
    compute_bp_diagnostics,
    compute_cross_isotope_consistency,
    posterior_pathway_attribution,
)

cfg = CsBELIEFConfig(num_sites=2048)
model = CsBELIEFTwin(cfg)
model.load_state_dict(
    torch.load("outputs/manuscript/checkpoints/csbelief_zenodo_seed11.pt", map_location="cpu")
)
model.eval()

with torch.no_grad():
    out = model(batch, num_samples=256, bp_iters=12, check_convergence=True, propagate_cs134=True)

print(f"Mean inventory closure error E_bal : {out['e_bal'].mean().item():.2e}")
print(f"BP convergence rate (batch)        : {100 * out['bp_converged'].float().mean().item():.1f}%")

iso = compute_cross_isotope_consistency(
    out["n_mean"], out["n_mean_134"], batch["times_yr"], batch["init_cs134_ratio"]
)
print(f"134Cs/137Cs log-ratio MAE          : {iso['cs134_cs137_log_ratio_mae']:.4f}")

# 2-hop evidence support graph for inferred ecological fluxes
obs_comps = sorted(set(batch["obs_comp"][batch["obs_mask"] > 0.5].tolist()))
pathways = posterior_pathway_attribution(out, observed_compartments=obs_comps)
for flux_name, info in pathways.items():
    print(f"  {flux_name:12s} | median={info['median']:7.2f} | 2-hop support={info['support']['within_2hop_evidence_count']} pools")
```

---

## 5. Understanding the Empirical Findings & Ablations

Across five fixed seeds on the 586 multi-compartment Zenodo sites, **CsBELIEF-Twin** uniquely occupies the bottom-left Pareto optimum of **probabilistic accuracy** (`CRPS = 0.884 ± 0.026`, `MAE = 1.197 ± 0.035`) and **machine-precision mass closure** (`E_bal = (4.9 ± 0.2) × 10⁻⁸`).

![Accuracy-Closure Pareto Space and Ablation Failure Geometry](figures/fig2_accuracy_closure_pareto.png)

Key architectural takeaways visible in the figure above:
- **Graph vs. Sequence Divide (Panel a):** Monolithic sequence models cluster at high error and severe mass-balance drift (`p_Holm < 10⁻¹⁴`). Removing exact decay or conservation projection pushes CsBELIEF-Twin 4.8–6.6 orders of magnitude rightward toward the unconstrained deep factor graph.
- **Mutual Necessity of Physics + Neural Residuals (Panel b):** Dropping physics priors (`All-Neural`) causes uncertainty explosion (`ΔMPIW +0.444`), whereas dropping neural residuals (`Physics Only`) causes rigid-bias failure (`ΔCRPS +0.135`, `ΔMAE +0.159`). Among individual processes, **FES clay fixation** is the dominant control (`ΔMAE +0.107`).

You can toggle any ablation programmatically via `AblationConfig`:

```python
from csbelief_twin.config import CsBELIEFConfig, AblationConfig
from csbelief_twin.model import CsBELIEFTwin

# Example: Physics-only twin (no neural residuals) or without FES clay fixation
cfg_no_fes = CsBELIEFConfig(ablation=AblationConfig(use_fes_factor=False))
model_no_fes = CsBELIEFTwin(cfg_no_fes)
```

---

## 6. 50-Year Open-Loop Rollouts & Epistemic Horizon

Running a 50-year open-loop forecast from held-out Zenodo stands takes < 1 second on CPU and strictly respects the analytic $^{137}\text{Cs}$ decay envelope $e^{-\lambda t}$ with zero negative pools:

```python
with torch.no_grad():
    roll = model.rollout(
        init_dep_bq_m2=batch["init_dep_bq_m2"],
        covariates_fixed=batch["covariates"][:, -1],
        site_idx=batch["site_idx"],
        species_idx=batch["species_idx"],
        forest_type_idx=batch["forest_type_idx"],
        horizon_years=50,
        dt_yr=1.0,
        num_samples=256,
    )

print("50-yr max E_bal :", float(roll["e_bal"].max().item()))
print("50-yr min atoms :", float(roll["n_samples"].min().item()))
```

![50-Year Open-Loop Rollout and Coverage Horizon](figures/fig3_50yr_rollout_trajectories.png)

While exact physics keeps `E_bal ≤ 5.8 × 10⁻⁸`, `0.000` negative pools, and bounded posterior CV (`0.53`) for all 50 years, open-loop 95% coverage narrows after ~15–20 years—defining a practical refresh cadence for Forest 4.0 field sampling.

---

## 7. Running Physically Closed Forest 4.0 Counterfactuals

Because every intervention re-runs inference through the conservation projection, counterfactual scenarios distinguish **immobilization** from **physical removal** without leaking mass:

```python
from csbelief_twin.evaluation.counterfactuals import run_all_counterfactuals
from csbelief_twin.evaluation.diagnostics import (
    evaluate_species_stem_falsification,
    diagnose_fes_uptake_confounding,
)

cf = run_all_counterfactuals(model, batch, num_samples=256)
print(f"50% O-layer removal -> wood 137Cs : {100*cf['surface_organic_removal']['relative_change_wood']:+.1f}%")
print(f"K+ enrichment (+2SD)-> root 137Cs : {100*cf['potassium_enrichment']['relative_change_root']:+.1f}%")
print(f"K+ enrichment (+2SD)-> wood 137Cs : {100*cf['potassium_enrichment']['relative_change_wood']:+.1f}%")

fals = evaluate_species_stem_falsification(model, batch, num_samples=256)
print(f"Cedar HW/SW = {fals['cedar_heartwood_to_sapwood']:.3f} vs. Broadleaf Oak = {fals['broadleaf_heartwood_to_sapwood']:.3f}")

conf = diagnose_fes_uptake_confounding(model, batch, num_mc=24)
print(f"Identifiable (no |r| > 0.9 pairs) : {conf['is_identifiable']}")
```

![Counterfactual Scenarios and Falsification Scoreboard](figures/fig4_counterfactuals_diagnostics.png)

---

## 8. Reproducing All Manuscript Tables & Figures

See [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md) for the complete stage-by-stage reproduction map, or run:

```bash
# Quick end-to-end demo (~20 s)
python3 scripts/run_experiments.py --dataset simulated --mode quick --output-dir outputs

# Regenerate all 4 tutorial visuals directly from logged JSON + seed-11 checkpoint
python3 scripts/generate_tutorial_figures.py

# Re-populate all 9 tables in the IEEE LaTeX manuscript from outputs/manuscript/*.json
python3 scripts/fill_manuscript_tables.py
```

For an interactive step-by-step experience, open [`notebooks/CsBELIEF_Twin_Tutorial.ipynb`](../notebooks/CsBELIEF_Twin_Tutorial.ipynb) in JupyterLab or VS Code.
