# CsBELIEF-Twin

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: Zenodo CC-BY-4.0](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.4268843-1565C0.svg)](https://doi.org/10.5281/zenodo.4268843)

Official implementation and complete replicability package for:

> **A Decay-Aware Deep Factor-Graph Digital Twin with Neural Belief Propagation for Forest Radiocesium Cycling**  
> Robertas Damasevicius & Rytis Maskeliunas  
> *Funded by the Horizon Europe Teaming for Excellence Centre of Excellence in Smart Forestry "Forest 4.0" (Grant No. 101059985)*

---

## Overview

**CsBELIEF-Twin** formulates multi-decade forest radiocesium ($^{137}\text{Cs}$ and auxiliary $^{134}\text{Cs}$) forecasting as **constrained probabilistic inference** on a physics-coded dynamic factor graph:

- **Exact physics in atom space:** Enforces analytic IAEA radioactive decay ($T_{1/2}^{137}=30.018\text{ yr}$, $T_{1/2}^{134}=2.0644\text{ yr}$) and ecosystem-scale mass closure via delta-method covariance-weighted conservation projection ($\Pi_{\text{cons}}$) with active-set non-negativity ($E_{\text{bal}} = 4.9 \times 10^{-8}$, strictly zero negative pools).
- **Nine semi-mechanistic ecological factors + neural residuals:** Models canopy partition, organic-horizon turnover, finite-capacity frayed-edge-site (FES) clay fixation, soil-water availability, $\text{K}^+/\text{NH}_4^+$ root competition, conservative fungal retention, species-specific sapwood/heartwood redistribution, litter recycling, and dissolved/particulate hydrological export.
- **Native handling of sparse, heterogeneous evidence:** Fuses tissue concentrations (`Bq kg⁻¹`), areal inventories (`Bq m⁻²`), depth-resolved soil profiles, and below-detection-limit assays (`<LOD`, Tobit censored likelihoods) via damped unscented Neural Gaussian Belief Propagation ($K_{\text{BP}}=6$, $\rho=0.35$, `98.6%` test convergence).

![CsBELIEF-Twin Architecture](docs/figures/fig1_architecture_overview.png)

---

## Key Empirical Highlights (Zenodo Fukushima Database, 5 Fixed Seeds)

Evaluated on **586 multi-compartment forest stands** (`9,801` harmonized observations, `1,069` derived soil profiles from the open 16,480-record Zenodo database `CsDB-ver1.1.xlsx`) under blocked-site masked-compartment evaluation across seeds `{11, 29, 47, 71, 101}`:

| Model Family | MAE $\downarrow$ | $R^2$ $\uparrow$ | CRPS $\downarrow$ | PICP$_{95}$ | Closure $E_{\text{bal}}$ $\downarrow$ |
|---|---:|---:|---:|---:|---:|
| Deterministic Trees (`RF` / `XGBoost`) | `1.069–1.103` | `0.794–0.802` | — | — | — |
| Sequence Models (`GRU-D`, `Transformer`, `Mamba-2`, `Neural CDE`, `Latent ODE`) | `2.165–2.225` | `0.288–0.315` | `1.456–1.520` | `0.963–0.968` | `0.424–0.713` |
| Compartment / Hier. Bayesian Compartment | `1.436–1.437` | `0.677` | `1.202` | `0.479` | `(7.1–7.2) × 10⁻⁸` |
| Unconstrained Deep Factor Graph | `1.233 ± 0.085` | `0.759 ± 0.040` | `0.908 ± 0.073` | `0.827 ± 0.036` | `0.177 ± 0.054` |
| **CsBELIEF-Twin (Ours)** | **`1.197 ± 0.035`** | **`0.773 ± 0.024`** | **`0.884 ± 0.026`** | **`0.800 ± 0.021`** | **`(4.9 ± 0.2) × 10⁻⁸`** |

- **Statistical significance (paired site-level Wilcoxon–Holm):** $p_{\text{Holm}} < 10^{-14}$ vs. all five sequence models (MAE & CRPS) and $p_{\text{Holm}} = 5.3 \times 10^{-26}$ on CRPS vs. hierarchical Bayesian compartments.
- **Ablation proof of hybrid inductive bias:** Stripping neural residuals degrades MAE by `+0.159`; removing physics priors degrades MAE by `+0.145` and widens 95% intervals by `+0.444`; omitting FES clay fixation is the strongest single-process penalty (`+0.107` MAE).
- **Compact footprint & 50-year stability:** `0.385M` parameters, `0.456 GB` peak RSS at batch size 64, `0.000` negative pools and $E_{\text{bal}} \le 5.8 \times 10^{-8}$ over 50-year open-loop rollouts.

![Accuracy-Closure Pareto Space and Ablation Failure Geometry](docs/figures/fig2_accuracy_closure_pareto.png)

---

## Repository Structure

```text
CsBELIEF-Twin/
├── csbelief_twin/               # Core Python package (physics, encoder, factors, BP, model, baselines, data, evaluation)
├── scripts/                     # Experiment runners, isolated RSS profiler, LaTeX table filler, figure generator
├── tests/                       # 9-test pytest suite verifying physical invariants, training, and counterfactuals
├── data_raw/                    # Open Zenodo Fukushima database (CsDB-ver1.1.xlsx, DOI 10.5281/zenodo.4268843)
├── outputs/
│   ├── zenodo_harmonized.pkl    # Cached harmonized site-window cohort (671 sites, 1,069 soil profiles)
│   └── manuscript/              # All 6 logged JSON result files + 5 trained Zenodo seed checkpoints (.pt)
├── manuscript/                  # Populated IEEE LaTeX manuscript, bibliography, and standalone TikZ synthesis figure
├── docs/
│   ├── TUTORIAL.md              # Step-by-step illustrated tutorial on the method & digital twin
│   └── figures/                 # 300-DPI PNG visuals generated from logged results and seed-11 checkpoint
├── notebooks/
│   └── CsBELIEF_Twin_Tutorial.ipynb  # Interactive Jupyter tutorial notebook
├── REPRODUCIBILITY.md           # Exact Table III–XI reproduction checklist
├── CITATION.cff                 # GitHub citation metadata
├── LICENSE                      # MIT License (+ CC-BY-4.0 dataset attribution)
└── pyproject.toml               # Python package specification
```

---

## Installation

```bash
# Clone the repository (or unzip CsBELIEF_Twin_Replicability_Package.zip)
cd CsBELIEF-Twin

# Create a virtual environment (Python 3.10–3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install package and dependencies
pip install --upgrade pip
pip install -e ".[dev]"

# Verify installation and physical invariants (9 tests, ~25 s on CPU)
pytest -v
```

---

## Running Experiments & Tutorial

### 1. Read the Illustrated Tutorial or Run the Notebook
- Markdown walkthrough with figures & code: **[`docs/TUTORIAL.md`](docs/TUTORIAL.md)**
- Interactive notebook: **[`notebooks/CsBELIEF_Twin_Tutorial.ipynb`](notebooks/CsBELIEF_Twin_Tutorial.ipynb)**

### 2. Quick End-to-End Smoke Benchmark (~20 seconds)
```bash
python3 scripts/run_experiments.py --dataset simulated --mode quick --output-dir outputs
```

### 3. Reproduce Manuscript Results (Tables III–XI)
All pre-computed JSON logs and 5-seed Zenodo checkpoints are already bundled under `outputs/manuscript/`. To re-run any stage from scratch (see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full details):

```bash
# Stage 1: Main 11-model comparison + diagnostics + checkpoints (Tables III & IV)
python3 scripts/run_manuscript_experiments.py --stage main --epochs-main 20 --workers 4

# Stage 2: Split-type generalization (Table V)
python3 scripts/run_manuscript_experiments.py --stage splits --epochs-aux 15 --workers 4

# Stage 3: Process reconstruction & auxiliary mechanistic benchmarks (Tables III, VI, IX, X)
python3 scripts/run_manuscript_experiments.py --stage process --epochs-aux 15 --workers 4

# Stage 4: 9-variant ablation study (Table VII)
python3 scripts/run_manuscript_experiments.py --stage ablations --epochs-aux 12 --workers 4

# Stage 5: 6 hyperparameter sensitivity sweeps x 3 seeds (Table VIII)
python3 scripts/run_manuscript_experiments.py --stage sensitivity --epochs-aux 10 --workers 4

# Stage 6: 50-yr rollouts, Zenodo dropout, counterfactuals, falsification & isolated RSS profiling (Tables IX-XI)
python3 scripts/run_manuscript_experiments.py --stage final
python3 scripts/profile_runtime_isolated.py

# Regenerate all 4 tutorial figures & populate LaTeX manuscript tables
python3 scripts/generate_tutorial_figures.py
python3 scripts/fill_manuscript_tables.py
```

---

## Visual Tour: 50-Year Rollouts & Forest 4.0 Counterfactuals

![50-Year Open-Loop Rollout](docs/figures/fig3_50yr_rollout_trajectories.png)

![Counterfactual Scenarios and Diagnostics](docs/figures/fig4_counterfactuals_diagnostics.png)

---

## Data Transparency & Licensing

- **Code:** Released under the [MIT License](LICENSE).
- **Primary Empirical Dataset (`data_raw/`):** Openly redistributed from Hashimoto *et al.* (2020), *Scientific Data* (Zenodo DOI [`10.5281/zenodo.4268843`](https://doi.org/10.5281/zenodo.4268843)) under **CC BY 4.0**.
- **Calibrated Mechanistic Process Benchmarks (`†`):** Secondary post-2017 longitudinal and process studies behind publisher paywalls or automated-access gates are **not** bundled; all `†`-marked endpoints in Tables III, V, VI, IX, and X are deterministically generated by `csbelief_twin/data/simulator.py` calibrated to published parameter regimes.

## Citation

If you use this code or replicability package, please use the GitHub **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or cite:

```bibtex
@inproceedings{damasevicius2026csbelief,
  title     = {A Decay-Aware Deep Factor-Graph Digital Twin with Neural Belief Propagation for Forest Radiocesium Cycling},
  author    = {Damasevicius, Robertas and Maskeliunas, Rytis},
  year      = {2026},
  note      = {Horizon Europe Forest 4.0 Centre of Excellence, Grant No. 101059985}
}
```
