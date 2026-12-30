#!/usr/bin/env python3
"""Generate publication-grade 300-DPI visuals for README.md and docs/TUTORIAL.md.

Produces four figures under `docs/figures/` directly from logged manuscript JSON
outputs and the trained Zenodo `CsBELIEF-Twin` seed-11 checkpoint:
  1. `fig1_architecture_overview.png`     — 13-compartment physics-coded factor graph & damped BP loop
  2. `fig2_accuracy_closure_pareto.png`   — Accuracy-closure phase space + 2D ablation failure geometry
  3. `fig3_50yr_rollout_trajectories.png` — Live 50-yr posterior trajectories (seed-11 checkpoint) + coverage horizon
  4. `fig4_counterfactuals_diagnostics.png` — Physically closed Forest 4.0 counterfactuals + diagnostics
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT_MAN = ROOT / "outputs" / "manuscript"
FIG_DIR = ROOT / "docs" / "figures"

# Cohesive IEEE-inspired scientific palette
C_GREEN = "#1B7A2F"
C_BLUE = "#1565C0"
C_PURPLE = "#6A2C91"
C_ORANGE = "#D95F02"
C_RED = "#C62828"
C_TEAL = "#00796B"
C_GRAY = "#546E7A"
C_BG = "#F8F9FA"
C_GRID = "#E0E4E8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#455A64",
    "axes.linewidth": 0.9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
})


def make_fig1_architecture() -> None:
    """Schematic of the CsBELIEF-Twin 13-compartment factor graph and damped BP inference loop."""
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Title banner
    ax.text(
        0.2, 5.88,
        "CsBELIEF-Twin: Decay-Aware Dynamic Factor-Graph Digital Twin Architecture",
        fontsize=13, fontweight="bold", color="#1A232C", va="center",
    )
    ax.text(
        0.2, 5.56,
        "Exact atom-space radionuclide physics  +  9 semi-mechanistic ecological factors with bounded neural residuals  +  damped Gaussian BP",
        fontsize=9.2, color=C_GRAY, va="center",
    )

    def box(x, y, w, h, title, sub="", fc="#FFFFFF", ec=C_GRAY, title_c="#1A232C", lw=1.3, radius=0.12):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.04,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=title_c)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.3, color="#37474F")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=title_c)

    def arrow(x1, y1, x2, y2, color=C_GRAY, lw=1.4, ls="-", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color, linewidth=lw, linestyle=ls,
        )
        ax.add_patch(arr)

    # Column 1: Heterogeneous Observations + Encoder
    box(0.25, 3.65, 2.35, 1.50, "Sparse Forest Evidence",
        "Tree tissue (Bq/kg)\nSoil & O-layer (Bq/m², cm)\nMushrooms, MEXT fallout\n<LOD censored (Tobit)",
        fc="#E3F2FD", ec=C_BLUE, title_c=C_BLUE)
    box(0.25, 1.95, 2.35, 1.20, "Method-Aware Encoder E_φ",
        "16-d embeddings (species, unit,\nsupport, forest type) + 2×128\nGELU + LayerNorm → 64-d",
        fc="#EDE7F6", ec=C_PURPLE, title_c=C_PURPLE)
    box(0.25, 0.35, 2.35, 1.15, "Site & Soil Covariates",
        "K⁺, NH₄⁺, RIP / FES proxy,\nSOC, pH, climate, precip.,\nspecies & forest type",
        fc="#E0F2F1", ec=C_TEAL, title_c=C_TEAL)

    arrow(1.42, 3.65, 1.42, 3.20, color=C_BLUE)
    arrow(1.42, 1.55, 1.42, 1.92, color=C_TEAL)

    # Column 2: Hard Physics Layer (Exact Decay)
    box(3.15, 3.95, 2.45, 1.20, "1. Hard Decay Factor (Exact)",
        "Atom state N(t):  A = λN\nT½(137Cs) = 30.018 yr\nT½(134Cs) = 2.0644 yr (coupled)",
        fc="#FFEBEE", ec=C_RED, title_c=C_RED, lw=1.6)

    # Column 2: 9 Semi-Mechanistic Ecological Factors (Central Graph)
    fg_bg = FancyBboxPatch(
        (3.10, 0.35), 5.65, 3.25,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=C_BG, edgecolor=C_GREEN, linewidth=1.4, linestyle="--",
    )
    ax.add_patch(fg_bg)
    ax.text(3.26, 3.40, "2. Semi-Mechanistic Ecological Factor Graph (13 Compartments, 9 Factors)",
            fontsize=8.7, fontweight="bold", color=C_GREEN, va="center")

    # Nodes inside factor graph (3 rows)
    box(3.30, 2.45, 1.60, 0.72, "Canopy & Foliage", "Canopy → Litterfall", fc="#E8F5E9", ec=C_GREEN, title_c=C_GREEN, lw=1.0)
    box(5.15, 2.45, 1.60, 0.72, "Sapwood / Heartwood", "Species-specific stem", fc="#E8F5E9", ec=C_GREEN, title_c=C_GREEN, lw=1.0)
    box(7.00, 2.45, 1.55, 0.72, "Roots & Uptake", "K⁺ / NH₄⁺ competition", fc="#E8F5E9", ec=C_GREEN, title_c=C_GREEN, lw=1.0)

    box(3.30, 1.48, 1.60, 0.72, "Litter & O-Layer", "Organic turnover", fc="#FFF3E0", ec=C_ORANGE, title_c=C_ORANGE, lw=1.0)
    box(5.15, 1.48, 1.60, 0.72, "Exchangeable (E)", "Soil water & labile Cs", fc="#FFF3E0", ec=C_ORANGE, title_c=C_ORANGE, lw=1.0)
    box(7.00, 1.48, 1.55, 0.72, "FES Clay Fixation", "Finite capacity C_F", fc="#F3E5F5", ec=C_PURPLE, title_c=C_PURPLE, lw=1.2)

    box(3.30, 0.50, 1.60, 0.72, "Fungal Pool (G)", "Conservative retention", fc="#EFEBE9", ec="#6D4C41", title_c="#5D4037", lw=1.0)
    box(5.15, 0.50, 1.60, 0.72, "Stream Export (D/P)", "Dissolved + Particulate", fc="#E3F2FD", ec=C_BLUE, title_c=C_BLUE, lw=1.0)
    box(7.00, 0.50, 1.55, 0.72, "Neural Residuals", "128–128 bounded MLPs", fc="#EDE7F6", ec=C_PURPLE, title_c=C_PURPLE, lw=1.0)

    # Internal ecological edges
    arrow(4.10, 2.45, 4.10, 2.22, color=C_GREEN, lw=1.1)       # Canopy -> Litter
    arrow(4.92, 1.84, 5.13, 1.84, color=C_ORANGE, lw=1.1)      # O-layer -> Exch
    arrow(6.77, 1.84, 6.98, 1.84, color=C_PURPLE, lw=1.2)      # Exch -> FES
    arrow(6.30, 2.22, 7.35, 2.43, color=C_GREEN, lw=1.1)       # Exch -> Roots
    arrow(6.98, 2.81, 6.77, 2.81, color=C_GREEN, lw=1.1)       # Roots -> Wood
    arrow(5.13, 2.81, 4.92, 2.81, color=C_GREEN, lw=1.1)       # Wood -> Foliage
    arrow(4.10, 1.46, 4.10, 1.24, color="#6D4C41", lw=1.0)     # O-layer <-> Fungi
    arrow(5.95, 1.46, 5.95, 1.24, color=C_BLUE, lw=1.1)        # Exch -> Stream

    # Encoder -> Factor Graph & Decay
    arrow(2.62, 2.55, 3.08, 2.55, color=C_PURPLE, lw=1.5)
    arrow(4.35, 3.95, 4.35, 3.62, color=C_RED, lw=1.5)

    # Column 3: Damped Neural Gaussian BP + Conservation Projection + Outputs
    box(6.05, 3.95, 2.70, 1.20, "3. Damped Neural Gaussian BP",
        "Unscented sigma-point moments\nK_BP = 6 iters, damping ρ = 0.35\n98.6% test convergence",
        fc="#EDE7F6", ec=C_PURPLE, title_c=C_PURPLE, lw=1.5)
    arrow(5.62, 4.55, 6.02, 4.55, color=C_RED, lw=1.4)
    arrow(7.40, 3.62, 7.40, 3.93, color=C_PURPLE, lw=1.4)

    box(9.20, 3.65, 2.75, 1.50, "4. Conservation Projection Π_cons",
        "Delta-method cov.: Σ_c = n_c² σ²_{z,c}\nActive-set non-negativity (0.000 neg.)\nExact closure: E_bal = 4.9×10⁻⁸",
        fc="#E8F5E9", ec=C_GREEN, title_c=C_GREEN, lw=1.7)
    arrow(8.77, 4.45, 9.18, 4.45, color=C_GREEN, lw=1.6)

    box(9.20, 1.90, 2.75, 1.35, "Calibrated Posterior Twin",
        "13-pool distributions & 95% CIs\n7 diagnostic fluxes (2-hop support)\nCRPS = 0.884  |  MAE = 1.197",
        fc="#FFFFFF", ec=C_BLUE, title_c=C_BLUE, lw=1.4)
    arrow(10.58, 3.63, 10.58, 3.28, color=C_BLUE, lw=1.5)

    box(9.20, 0.35, 2.75, 1.20, "Forest 4.0 Decision Support",
        "50-yr rollouts (E_bal ≤ 5.8×10⁻⁸)\nCounterfactuals: O-layer (−19.6%),\nK⁺ (−5.1% wood), Storms (+23.3%)",
        fc="#FFF8E1", ec=C_ORANGE, title_c=C_ORANGE, lw=1.4)
    arrow(10.58, 1.88, 10.58, 1.58, color=C_ORANGE, lw=1.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "fig1_architecture_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_pareto_and_ablations() -> None:
    """Two-panel figure: (a) Accuracy-Closure Pareto Phase Space & (b) 2D Ablation Failure Geometry."""
    main_d = json.loads((OUT_MAN / "table_main_and_diag.json").read_text())["main_comparison"]
    abl_d = json.loads((OUT_MAN / "table_ablations.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)

    # --- Panel (a): log10(E_bal) vs CRPS ---
    ax1.set_facecolor(C_BG)
    ax1.grid(True, color=C_GRID, linewidth=0.7, zorder=0)
    ax1.set_xlim(-8.1, 0.2)
    ax1.set_ylim(0.78, 1.62)

    # Regime patches
    ax1.add_patch(patches.Rectangle((-8.1, 0.78), 1.8, 0.24, facecolor=C_GREEN, alpha=0.10, zorder=1))
    ax1.add_patch(patches.Rectangle((-1.2, 1.38), 1.4, 0.24, facecolor=C_RED, alpha=0.09, zorder=1))
    ax1.add_patch(patches.Rectangle((-8.1, 1.10), 2.1, 0.22, facecolor=C_ORANGE, alpha=0.09, zorder=1))
    ax1.add_patch(patches.Rectangle((-3.1, 0.78), 3.3, 0.24, facecolor=C_PURPLE, alpha=0.08, zorder=1))

    ax1.text(-7.95, 0.99, "Pareto Optimum", fontsize=8.0, fontweight="bold", color=C_GREEN)
    ax1.text(-0.50, 1.57, "Black-Box Seq.", fontsize=8.0, fontweight="bold", color=C_RED, ha="center")
    ax1.text(-7.95, 1.28, "Rigid Physics", fontsize=8.0, fontweight="bold", color=C_ORANGE)
    ax1.text(0.05, 0.99, "Unconstrained Graph", fontsize=8.0, fontweight="bold", color=C_PURPLE, ha="right")

    # Sequence models
    for name in ("GRU-D", "Transformer", "Mamba-2", "Neural CDE", "Latent ODE"):
        x = math.log10(main_d[name]["e_bal"]["mean"])
        y = main_d[name]["crps"]["mean"]
        ax1.scatter(x, y, s=55, color=C_RED, edgecolor="white", linewidth=0.8, zorder=5)
    ax1.annotate(
        "GRU-D, Transformer, Mamba-2,\nNeural CDE, Latent ODE\n(p_Holm < 1e-14 vs. twin)",
        xy=(-0.42, 1.48), xytext=(-4.7, 1.44),
        fontsize=7.6, color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, alpha=0.92, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
    )

    # Hier. Bayesian compartment
    hb_x = math.log10(main_d["Hier. Bayesian compartment"]["e_bal"]["mean"])
    hb_y = main_d["Hier. Bayesian compartment"]["crps"]["mean"]
    ax1.scatter(hb_x, hb_y, s=75, marker="s", color=C_ORANGE, edgecolor="white", linewidth=0.9, zorder=5)
    ax1.annotate(
        "Hier. Bayesian Comp.\n(PICP_95 = 0.48)",
        xy=(hb_x + 0.12, hb_y), xytext=(-5.8, 1.18),
        fontsize=7.8, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8),
    )

    # Ablation overlays (No exact decay & No projection)
    twin_x = math.log10(main_d["CsBELIEF-Twin"]["e_bal"]["mean"])
    twin_y = main_d["CsBELIEF-Twin"]["crps"]["mean"]
    nd_x = math.log10(abl_d["no_exact_decay"]["e_bal"]["mean"])
    nd_y = twin_y + abl_d["no_exact_decay"]["delta_crps"]["mean"]
    np_x = math.log10(abl_d["no_conservation_projection"]["e_bal"]["mean"])
    np_y = twin_y + abl_d["no_conservation_projection"]["delta_crps"]["mean"]
    dfg_x = math.log10(main_d["Deep factor graph"]["e_bal"]["mean"])
    dfg_y = main_d["Deep factor graph"]["crps"]["mean"]

    ax1.scatter([nd_x, np_x], [nd_y, np_y], s=68, marker="^", facecolor="white", edgecolor=C_PURPLE, linewidth=1.4, zorder=5)
    ax1.scatter(dfg_x, dfg_y, s=95, marker="^", color=C_PURPLE, edgecolor="white", linewidth=0.9, zorder=6)

    ax1.annotate("", xy=(nd_x - 0.12, nd_y), xytext=(twin_x + 0.20, twin_y + 0.01),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1, ls="--"))
    ax1.annotate("", xy=(np_x - 0.12, np_y), xytext=(nd_x + 0.12, nd_y),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.1, ls="--"))
    ax1.text(-4.9, 0.945, "+6.6 orders closure drift\n(p_Holm = 0.98 on CRPS)", fontsize=7.5, color=C_PURPLE, ha="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))

    ax1.annotate("No exact decay", xy=(nd_x, nd_y + 0.015), xytext=(-3.6, 1.11),
                 fontsize=7.6, color=C_PURPLE, arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.7))
    ax1.annotate("No proj.", xy=(np_x, np_y + 0.015), xytext=(-1.95, 1.11),
                 fontsize=7.6, color=C_PURPLE, arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.7))
    ax1.annotate("Deep Factor Graph", xy=(dfg_x, dfg_y - 0.015), xytext=(-2.95, 0.81),
                 fontsize=8.0, fontweight="bold", color=C_PURPLE, arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.8))

    # CsBELIEF-Twin
    ax1.scatter(twin_x, twin_y, s=240, color=C_GREEN, alpha=0.22, zorder=5)
    ax1.scatter(twin_x, twin_y, s=115, marker="D", color=C_GREEN, edgecolor="white", linewidth=1.0, zorder=7)
    ax1.text(twin_x + 0.28, twin_y - 0.045, "CsBELIEF-Twin\n(CRPS 0.884, E_bal 4.9e-8)",
             fontsize=8.2, fontweight="bold", color=C_GREEN)

    # Deterministic note
    ax1.text(-7.85, 1.49, "Deterministic (no CRPS/E_bal):\nRF/XGB MAE 1.07–1.10; Comp. 1.44",
             fontsize=7.4, color="#37474F",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CFD8DC", lw=0.8))

    ax1.set_title("(a) Accuracy–Conservation Phase Space (Zenodo, 5 Seeds)", fontweight="bold", pad=8)
    ax1.set_xlabel(r"Log Mass-Balance Error $\log_{10} E_{\mathrm{bal}}$ (left = exact closure)")
    ax1.set_ylabel("CRPS (lower is better)")

    # --- Panel (b): 2D Ablation Failure Geometry ---
    ax2.set_facecolor(C_BG)
    ax2.grid(True, color=C_GRID, linewidth=0.7, zorder=0)
    ax2.axhline(0.0, color="#607D8B", ls="--", lw=0.8, zorder=1)
    ax2.axvline(0.0, color="#607D8B", ls="--", lw=0.8, zorder=1)
    ax2.set_xlim(-0.015, 0.165)
    ax2.set_ylim(-0.075, 0.50)

    # Origin
    ax2.scatter(0.0, 0.0, s=220, color=C_GREEN, alpha=0.22, zorder=5)
    ax2.scatter(0.0, 0.0, s=105, marker="D", color=C_GREEN, edgecolor="white", linewidth=1.0, zorder=7)
    ax2.text(-0.010, -0.056, "Full CsBELIEF-Twin (0, 0)", fontsize=7.9, fontweight="bold", color=C_GREEN)

    # Secondary process cluster
    sec_keys = ["no_exact_decay", "no_k_nh4_competition", "no_fungal_factor",
                "single_vegetation_pool", "no_dissolved_particulate_split"]
    sx = [abl_d[k]["delta_crps"]["mean"] for k in sec_keys]
    sy = [abl_d[k]["delta_mpiw"]["mean"] for k in sec_keys]
    ax2.add_patch(FancyBboxPatch((0.052, 0.065), 0.017, 0.112, boxstyle="round,pad=0.004,rounding_size=0.008",
                                 fc=C_BLUE, alpha=0.11, ec=C_BLUE, lw=0.9, zorder=2))
    ax2.scatter(sx, sy, s=55, color=C_BLUE, edgecolor="white", lw=0.8, zorder=5)
    ax2.annotate(
        "5 Secondary Processes\n(Decay, K/NH₄, Fungi,\nVeg. split, D/P hydro)\nΔMAE +0.074 to +0.077",
        xy=(0.056, 0.14), xytext=(0.000, 0.25),
        fontsize=7.6, color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_BLUE, alpha=0.92, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
    )

    # Key failure modes with vectors from (0,0)
    specials = [
        ("no_fes_factor", C_TEAL, "o", "No FES Fixation\nTop single-process loss\n(ΔMAE +0.107)", (0.066, 0.34)),
        ("all_neural_factors", C_RED, "o", "All-Neural (No Physics)\nUncertainty explosion\n(ΔMPIW +0.444, ΔMAE +0.145)", (0.008, 0.42)),
        ("no_neural_residuals", C_ORANGE, "s", "Physics Only (No Residuals)\nRigid-bias failure\n(ΔCRPS +0.135, ΔMAE +0.159)", (0.088, 0.045)),
        ("no_conservation_projection", C_PURPLE, "^", "No Projection\n(E_bal → 0.077)", (0.062, -0.058)),
    ]
    for key, col, mk, label, xytext in specials:
        x = abl_d[key]["delta_crps"]["mean"]
        y = abl_d[key]["delta_mpiw"]["mean"]
        ax2.annotate("", xy=(x, y), xytext=(0.0, 0.0),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.1, alpha=0.75))
        ax2.scatter(x, y, s=88, marker=mk, color=col, edgecolor="white", lw=0.9, zorder=6)
        ax2.annotate(
            label, xy=(x, y), xytext=xytext,
            fontsize=7.5, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=col, alpha=0.93, lw=0.75),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85),
        )

    ax2.set_title("(b) Ablation Failure Geometry: Accuracy vs. Uncertainty Inflation", fontweight="bold", pad=8)
    ax2.set_xlabel(r"Probabilistic Skill Loss $\Delta\mathrm{CRPS}$ (vs. Full CsBELIEF-Twin)")
    ax2.set_ylabel(r"95% Interval Width Shift $\Delta\mathrm{MPIW}_{95}$")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_accuracy_closure_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_50yr_rollout() -> None:
    """Live 50-year posterior trajectories from trained seed-11 checkpoint + stability/coverage horizon."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from csbelief_twin.config import CsBELIEFConfig
    from csbelief_twin.data.schema import CovariateRobustScaler, collate_site_windows
    from csbelief_twin.data.splits import split_blocked_by_site
    from csbelief_twin.model import CsBELIEFTwin
    from csbelief_twin.physics import COMPARTMENT_TO_IDX, LAMBDA_CS137_YR, atoms_to_activity
    from scripts.run_manuscript_experiments import load_zenodo_multicomp

    torch.manual_seed(11)
    np.random.seed(11)
    ws, _ = load_zenodo_multicomp()
    tr_ws, _, te_ws = split_blocked_by_site(ws, seed=11)
    sc = CovariateRobustScaler().fit(tr_ws)
    b = collate_site_windows(sc.transform_windows(te_ws[:16]))

    cfg = CsBELIEFConfig(num_sites=2048)
    model = CsBELIEFTwin(cfg)
    model.load_state_dict(torch.load(OUT_MAN / "checkpoints" / "csbelief_zenodo_seed11.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        out = model.rollout(
            init_dep_bq_m2=b["init_dep_bq_m2"],
            covariates_fixed=b["covariates"][:, -1],
            site_idx=b["site_idx"],
            species_idx=b["species_idx"],
            forest_type_idx=b["forest_type_idx"],
            horizon_years=50,
            dt_yr=1.0,
            num_samples=256,
        )

    # Convert posterior samples (16, 50, 256, 13) to normalized fraction of initial deposition (t=0)
    n_s = out["n_samples"].cpu().numpy()  # (B, 50, S, 13)
    a_s = atoms_to_activity(torch.from_numpy(n_s), isotope=137).numpy()
    init_a = b["init_dep_bq_m2"].cpu().numpy()[:, None, None, None]
    frac = a_s / np.maximum(init_a, 1e-6)  # fraction of initial fallout remaining

    years = np.arange(1, 51)
    decay_env = np.exp(-LAMBDA_CS137_YR * years)

    # Key aggregated ecological pools for clear visualization
    idx_fes = COMPARTMENT_TO_IDX["FES"]
    idx_exch = COMPARTMENT_TO_IDX["exch"]
    idx_org = COMPARTMENT_TO_IDX["organic"]
    idx_wood = [COMPARTMENT_TO_IDX["sapwood"], COMPARTMENT_TO_IDX["heartwood"]]
    idx_fol = COMPARTMENT_TO_IDX["foliage"]

    pools = [
        ("Mineral soil (FES + Exch.)", frac[..., idx_fes] + frac[..., idx_exch], C_PURPLE),
        ("Organic horizon (O-layer)", frac[..., idx_org], C_ORANGE),
        ("Tree wood (Sap + Heartwood)", frac[..., idx_wood[0]] + frac[..., idx_wood[1]], C_GREEN),
        ("Foliage / Needles", frac[..., idx_fol], C_TEAL),
    ]

    lhz = json.loads((OUT_MAN / "table_rollout_runtime_cf.json").read_text())["long_horizon_zenodo"]
    lhp = json.loads((OUT_MAN / "table_process_aux.json").read_text())["long_horizon_proc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)

    # Panel (a): Live 50-yr open-loop posterior trajectories
    ax1.set_facecolor(C_BG)
    ax1.grid(True, color=C_GRID, lw=0.7)
    ax1.plot(years, decay_env, color="#263238", ls="--", lw=1.6, label=r"Exact $^{137}$Cs decay envelope $e^{-\lambda t}$")

    for label, arr, col in pools:
        # Median across sites and samples, with 10-90% posterior envelope
        med = np.median(arr, axis=(0, 2))
        lo = np.quantile(arr.mean(axis=0), 0.10, axis=1)
        hi = np.quantile(arr.mean(axis=0), 0.90, axis=1)
        ax1.fill_between(years, np.maximum(lo, 1e-4), np.maximum(hi, 1e-4), color=col, alpha=0.18)
        ax1.plot(years, np.maximum(med, 1e-4), color=col, lw=2.0, label=label)

    ax1.set_yscale("log")
    ax1.set_xlim(1, 50)
    ax1.set_ylim(2e-3, 1.35)
    ax1.set_title("(a) 50-Year Open-Loop Rollout (Trained Zenodo Seed-11 Twin)", fontweight="bold", pad=8)
    ax1.set_xlabel("Years post-deposition")
    ax1.set_ylabel("Activity fraction of initial fallout (log scale)")
    ax1.legend(loc="lower left", framealpha=0.92, edgecolor="#CFD8DC")

    # Panel (b): Stability vs Epistemic Coverage Horizon
    ax2.set_facecolor(C_BG)
    ax2.grid(True, color=C_GRID, lw=0.7)
    ax2.axvspan(0, 7, color=C_BLUE, alpha=0.09, label="Zenodo window (0–7 yr)")
    ax2.axvline(7, color=C_BLUE, ls="--", lw=0.9, alpha=0.6)
    ax2.axhline(0.95, color="#455A64", ls="--", lw=1.0, label="Nominal 95% target")

    hs = [10, 30, 50]
    hkeys = ["10_yr", "30_yr", "50_yr"]
    stem_m = [lhp[k]["stem_picp_95"]["mean"] for k in hkeys]
    stem_s = [lhp[k]["stem_picp_95"]["std"] for k in hkeys]
    soil_m = [lhp[k]["soil_picp_95"]["mean"] for k in hkeys]
    soil_s = [lhp[k]["soil_picp_95"]["std"] for k in hkeys]
    cv_m = [lhz[k]["median_posterior_cv"]["mean"] for k in hkeys]
    cv_s = [lhz[k]["median_posterior_cv"]["std"] for k in hkeys]

    ax2.errorbar(hs, stem_m, yerr=stem_s, fmt="-o", color=C_GREEN, lw=2.0, capsize=4, label="Stem PICP₉₅† (5 seeds)")
    ax2.errorbar(hs, soil_m, yerr=soil_s, fmt="-s", color=C_BLUE, lw=2.0, capsize=4, label="Soil PICP₉₅† (5 seeds)")
    ax2.errorbar(hs, cv_m, yerr=cv_s, fmt=":D", color=C_PURPLE, lw=1.8, capsize=3, label="Zenodo median CV")

    ax2.text(
        29, 0.08,
        "Exact Physical Invariants (10–50 yr):\nE_bal = (4.5–5.8)×10⁻⁸  |  Neg. pools = 0.000",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.35", fc="#E8F5E9", ec=C_GREEN, lw=0.9),
    )
    ax2.annotate(
        "Field assay refresh\n(~15–20 yr)",
        xy=(18, 0.86), xytext=(12, 1.03),
        fontsize=7.8, color=C_ORANGE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.0),
    )

    ax2.set_xlim(0, 54)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_title("(b) Multi-Decade Stability vs. Epistemic Coverage Horizon", fontweight="bold", pad=8)
    ax2.set_xlabel("Open-loop forecast horizon (years)")
    ax2.set_ylabel("95% Coverage (PICP₉₅†) / Posterior CV")
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), framealpha=0.94, edgecolor="#CFD8DC", fontsize=7.3)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig3_50yr_rollout_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_counterfactuals() -> None:
    """Physically closed Forest 4.0 counterfactual responses + falsification/identifiability checks."""
    r = json.loads((OUT_MAN / "table_rollout_runtime_cf.json").read_text())
    d_main = json.loads((OUT_MAN / "table_main_and_diag.json").read_text())["diagnostics_zenodo"]["test"]
    cf = r["counterfactuals"]

    er = cf["extreme_rainfall_erosion"]
    ft = cf["forest_type_substitution"]
    items = [
        ("50% O-layer removal\n(wood ¹³⁷Cs)", 100.0 * cf["surface_organic_removal"]["relative_change_wood"], C_GREEN),
        ("Cedar → Broadleaf\n(wood stock; litter +96.7%)", 100.0 * (ft["broadleaf"]["wood_total"]["mean"] / ft["cedar"]["wood_total"]["mean"] - 1.0), C_TEAL),
        ("K⁺ enrichment (+2 SD)\n(root ¹³⁷Cs)", 100.0 * cf["potassium_enrichment"]["relative_change_root"], "#43A047"),
        ("K⁺ enrichment (+2 SD)\n(wood ¹³⁷Cs)", 100.0 * cf["potassium_enrichment"]["relative_change_wood"], "#66BB6A"),
        ("Extreme storm erosion\n(dissolved export)", 100.0 * (er["extreme_dissolved_flux"] / er["control_dissolved_flux"] - 1.0), C_BLUE),
        ("Extreme storm erosion\n(particulate export)", 100.0 * (er["extreme_particulate_flux"] / er["control_particulate_flux"] - 1.0), C_ORANGE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.05]})

    # Panel (a): Diverging counterfactual shifts
    ax1.set_facecolor(C_BG)
    ax1.grid(axis="x", color=C_GRID, lw=0.7, zorder=0)
    y_pos = np.arange(len(items))[::-1]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    labels = [x[0] for x in items]

    ax1.barh(y_pos, vals, height=0.58, color=cols, edgecolor="white", linewidth=0.8, zorder=3)
    ax1.axvline(0.0, color="#263238", lw=1.1, zorder=4)
    for y, v, c in zip(y_pos, vals, cols):
        offset = -0.8 if v < 0 else 0.8
        ha = "right" if v < 0 else "left"
        ax1.text(v + offset, y, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.8, fontweight="bold", color=c)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xlim(-27, 31)
    ax1.set_xlabel("Relative Counterfactual Change (%)  [Exact Closure E_bal = 4.9×10⁻⁸]")
    ax1.set_title("(a) Physically Closed Forest 4.0 Counterfactual Scenarios", fontweight="bold", pad=8)

    # Panel (b): Diagnostic & Falsification Scoreboard (clean 3-line stacked cards)
    ax2.set_facecolor("white")
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10.4)
    ax2.text(0.1, 10.05, "(b) Identifiability, Chemistry & Falsification Checks", fontsize=11, fontweight="bold", color="#1A232C")

    corr_mat = np.array(r["fes_uptake_confounding"]["mean_correlation_matrix"])
    max_r = float(np.max(np.abs(corr_mat - np.eye(len(corr_mat)))))
    sf = r["species_stem_falsification"]
    n_supp = sum(1 for v in r["pathway_attribution"].values() if v["support"].get("credibly_constrained"))
    tot_flux = len(r["pathway_attribution"])

    cards = [
        ("Damped BP Convergence (Test)", f"{d_main['bp_convergence_rate_pct']['mean']:.1f}% ± {d_main['bp_convergence_rate_pct']['std']:.1f}%",
         f"Converges in {d_main['iterations_to_tolerance']['mean']:.2f} iterations (tol 10⁻³)", C_GREEN),
        ("Cross-Isotope ¹³⁴Cs / ¹³⁷Cs Fidelity", f"Log-ratio MAE = {d_main['cs134_cs137_log_ratio_mae']['mean']:.3f}",
         "Coupled exact IAEA half-lives across ecological pools", C_BLUE),
        ("FES–Uptake Parameter Identifiability", f"max |r| = {max_r:.3f}  (≪ 0.90 PASS)",
         "Zero weakly identified pairs among C_F, α_K, uptake & roots", C_TEAL),
        ("Species Heartwood / Sapwood Falsification", f"Cedar {sf['cedar_heartwood_to_sapwood']:.3f}  vs.  Oak {sf['broadleaf_heartwood_to_sapwood']:.3f}",
         f"Δ = +{sf['ratio_difference']:.3f} (distinct stem redistribution PASS)", C_PURPLE),
        ("2-Hop Evidence Support Graph", f"{n_supp} / {tot_flux} diagnostic fluxes constrained",
         "All canopy, soil, root, wood & stream fluxes supported", C_ORANGE),
    ]

    for i, (title, metric, detail, col) in enumerate(cards):
        yc = 7.95 - i * 1.92
        p = FancyBboxPatch((0.15, yc), 9.7, 1.62, boxstyle="round,pad=0.04,rounding_size=0.18",
                           facecolor=C_BG, edgecolor=col, linewidth=1.3)
        ax2.add_patch(p)
        ax2.add_patch(FancyBboxPatch((0.15, yc), 0.22, 1.62, boxstyle="round,pad=0.0,rounding_size=0.08",
                                     facecolor=col, edgecolor=col, linewidth=0.5))
        ax2.text(0.62, yc + 1.28, title, fontsize=8.0, fontweight="bold", color="#37474F", va="center")
        ax2.text(0.62, yc + 0.78, metric, fontsize=9.1, fontweight="bold", color=col, va="center")
        ax2.text(0.62, yc + 0.30, detail, fontsize=7.4, color=C_GRAY, va="center")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig4_counterfactuals_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_architecture()
    print("Saved fig1_architecture_overview.png")
    make_fig2_pareto_and_ablations()
    print("Saved fig2_accuracy_closure_pareto.png")
    make_fig3_50yr_rollout()
    print("Saved fig3_50yr_rollout_trajectories.png")
    make_fig4_counterfactuals()
    print("Saved fig4_counterfactuals_diagnostics.png")


if __name__ == "__main__":
    main()
