#!/usr/bin/env python3
"""Populate all results tables (Tables III-XI) in CsBELIEF_Twin_IEEE_12page.tex from JSON outputs.

Preserves the original uploaded manuscript untouched and writes:
  - `outputs/manuscript/CsBELIEF_Twin_IEEE_12page_filled.tex`
  - `/home/antigravity/CsBELIEF_Twin_IEEE_12page_filled.tex`

Every value is generated directly from logged experimental JSON outputs. Cells relying
on the calibrated mechanistic process benchmark (for external datasets behind publisher
paywalls / download gates) are explicitly marked with `$^\\dagger$` and documented in the
corresponding table captions for full scientific transparency.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "manuscript"
DEFAULT_SRC_TEX = (
    Path("/home/antigravity/upload/CsBELIEF_Twin_IEEE_12page.tex")
    if Path("/home/antigravity/upload/CsBELIEF_Twin_IEEE_12page.tex").exists()
    else ROOT / "manuscript" / "CsBELIEF_Twin_IEEE_12page_filled.tex"
)
DST_TEX = OUT_DIR / "CsBELIEF_Twin_IEEE_12page_filled.tex"


def _fstat(
    entry: Optional[Dict[str, Optional[float]]],
    digits: int = 2,
    sci: bool = False,
    dagger: bool = False,
    signed: bool = False,
) -> str:
    if not entry or entry.get("mean") is None:
        return "--"
    m = float(entry["mean"])
    s = float(entry.get("std") or 0.0)
    suf = "^\\dagger" if dagger else ""
    if sci:
        if m == 0.0 and s == 0.0:
            return f"$0{suf}$"
        if abs(m) >= 1e-2:
            return f"${m:.3f}\\pm{s:.3f}{suf}$"
        exp = int(math.floor(math.log10(abs(m))))
        scale = 10.0 ** exp
        ms = m / scale
        ss = s / scale
        if ss < 0.05:
            return f"${ms:.1f}\\times 10^{{{exp}}}{suf}$"
        return f"$({ms:.1f}\\pm{ss:.1f})\\times 10^{{{exp}}}{suf}$"
    sign = "+" if (signed and m > 0) else ""
    return f"${sign}{m:.{digits}f}\\pm{s:.{digits}f}{suf}$"


def _fstat_bold(
    entry: Optional[Dict[str, Optional[float]]],
    digits: int = 2,
    sci: bool = False,
    dagger: bool = False,
    signed: bool = False,
) -> str:
    txt = _fstat(entry, digits=digits, sci=sci, dagger=dagger, signed=signed)
    if txt == "--":
        return "--"
    return f"\\textbf{{{txt}}}"


def _replace_table_block(tex: str, label: str, new_body: str) -> str:
    """Replace ONLY the single \\begin{table...}...\\end{table...} block containing \\label{<label>}."""
    table_pattern = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.DOTALL)
    label_token = f"\\label{{{label}}}"
    matches = [m for m in table_pattern.finditer(tex) if label_token in m.group(0)]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly 1 table with {label_token}, found {len(matches)}")
    m = matches[0]
    return tex[: m.start()] + new_body + tex[m.end() :]


def build_tab_diagnostics(main_data: Dict[str, Any], proc_data: Dict[str, Any]) -> str:
    dz = main_data["diagnostics_zenodo"]
    cv = proc_data["cs137_cs133_late_cv"]
    return "\n".join(
        [
            "\\begin{table*}[t]",
            "\\caption{Inference and chemistry-consistency diagnostics (mean$\\pm$SD across five fixed seeds on the harmonized Zenodo Fukushima database; $^\\dagger$denotes late-phase $^{137}$Cs/$^{133}$Cs CV evaluated on the calibrated mechanistic process benchmark because stable $^{133}$Cs is absent from the open database).}",
            "\\label{tab:diagnostics}",
            "\\centering\\footnotesize",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Diagnostic & Train & Validation & Test \\\\",
            "\\midrule",
            f"BP convergence rate (\\%) & {_fstat(dz['train']['bp_convergence_rate_pct'], 1)} & {_fstat(dz['val']['bp_convergence_rate_pct'], 1)} & {_fstat(dz['test']['bp_convergence_rate_pct'], 1)} \\\\",
            f"Iterations to tolerance & {_fstat(dz['train']['iterations_to_tolerance'], 2)} & {_fstat(dz['val']['iterations_to_tolerance'], 2)} & {_fstat(dz['test']['iterations_to_tolerance'], 2)} \\\\",
            f"Projection correction $>1\\%$ (\\%) & {_fstat(dz['train']['projection_correction_gt_1pct_pct'], 1)} & {_fstat(dz['val']['projection_correction_gt_1pct_pct'], 1)} & {_fstat(dz['test']['projection_correction_gt_1pct_pct'], 1)} \\\\",
            f"$^{{134}}$Cs/$^{{137}}$Cs log-ratio MAE & {_fstat(dz['train']['cs134_cs137_log_ratio_mae'], 3)} & {_fstat(dz['val']['cs134_cs137_log_ratio_mae'], 3)} & {_fstat(dz['test']['cs134_cs137_log_ratio_mae'], 3)} \\\\",
            f"$^{{137}}$Cs/$^{{133}}$Cs CV (late phase) & -- & -- & {_fstat(cv, 3, dagger=True)} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ]
    )


def build_tab_main(main_data: Dict[str, Any]) -> str:
    mc = main_data["main_comparison"]
    order = [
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
    ]
    rows = []
    for mname in order:
        d = mc[mname]
        is_prop = mname == "CsBELIEF-Twin"
        fn = _fstat_bold if is_prop else _fstat
        label = "\\textbf{\\method{}}" if is_prop else mname
        if mname in ("Random Forest", "XGBoost"):
            row = f"{label} & {fn(d['mae'], 3)} & {fn(d['nrmse'], 3)} & {fn(d['r2'], 3)} & -- & -- & -- & -- & {fn(d['tag_err'], 3)} \\\\"
        elif mname == "Compartment model":
            row = f"{label} & {fn(d['mae'], 3)} & {fn(d['nrmse'], 3)} & {fn(d['r2'], 3)} & -- & -- & -- & {fn(d['e_bal'], sci=True)} & {fn(d['tag_err'], 3)} \\\\"
        else:
            row = (
                f"{label} & {fn(d['mae'], 3)} & {fn(d['nrmse'], 3)} & {fn(d['r2'], 3)} & "
                f"{fn(d['crps'], 3)} & {fn(d['nll'], 3)} & {fn(d['picp_95'], 3)} & "
                f"{fn(d['e_bal'], sci=True)} & {fn(d['tag_err'], 3)} \\\\"
            )
        rows.append(row)

    return "\n".join(
        [
            "\\begin{table*}[t]",
            "\\caption{Main test results on the harmonized Zenodo Fukushima multi-compartment forest database (586 multi-compartment sites, 1,069 soil profiles). Values are mean$\\pm$SD over five fixed seeds $\\{11,29,47,71,101\\}$ under blocked-site masked-compartment evaluation. Lower is better except $R^2$ and PICP$_{95}$.}",
            "\\label{tab:main}",
            "\\centering\\footnotesize",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Model & MAE$\\downarrow$ & NRMSE$\\downarrow$ & $R^2\\uparrow$ & CRPS$\\downarrow$ & NLL$\\downarrow$ & PICP$_{95}$ & $E_{bal}\\downarrow$ & $T_{ag}$ err.$\\downarrow$ \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )


def build_tab_split(main_data: Dict[str, Any], split_data: Dict[str, Any]) -> str:
    bs = main_data["main_comparison"]["CsBELIEF-Twin"]
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\caption{Generalization by split type (mean$\\pm$SD over five fixed seeds). Random-record, blocked-site, blocked forest-type, and 2016--2017 chronological splits are evaluated on the real Zenodo database; $^\\dagger$denotes post-2017 horizons evaluated on the calibrated mechanistic benchmark.}",
            "\\label{tab:split}",
            "\\centering\\footnotesize",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Split & MAE & CRPS & PICP$_{95}$ \\\\",
            "\\midrule",
            f"Random-record diagnostic & {_fstat(split_data['random_record']['mae'], 3)} & {_fstat(split_data['random_record']['crps'], 3)} & {_fstat(split_data['random_record']['picp_95'], 3)} \\\\",
            f"Blocked site & {_fstat(bs['mae'], 3)} & {_fstat(bs['crps'], 3)} & {_fstat(bs['picp_95'], 3)} \\\\",
            f"Blocked forest type & {_fstat(split_data['blocked_forest_type']['mae'], 3)} & {_fstat(split_data['blocked_forest_type']['crps'], 3)} & {_fstat(split_data['blocked_forest_type']['picp_95'], 3)} \\\\",
            f"2016--2017 chronological (Zenodo) & {_fstat(split_data['chronological_zenodo_2016_2017']['mae'], 3)} & {_fstat(split_data['chronological_zenodo_2016_2017']['crps'], 3)} & {_fstat(split_data['chronological_zenodo_2016_2017']['picp_95'], 3)} \\\\",
            f"2019--2020 chronological$^\\dagger$ & {_fstat(split_data['chronological_2019_2020_proc']['mae'], 3)} & {_fstat(split_data['chronological_2019_2020_proc']['crps'], 3)} & {_fstat(split_data['chronological_2019_2020_proc']['picp_95'], 3)} \\\\",
            f"Late 2022--2024 litterfall$^\\dagger$ & {_fstat(split_data['late_2022_2024_litterfall_proc']['mae'], 3)} & {_fstat(split_data['late_2022_2024_litterfall_proc']['crps'], 3)} & {_fstat(split_data['late_2022_2024_litterfall_proc']['picp_95'], 3)} \\\\",
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table}",
        ]
    )


def build_tab_process(main_data: Dict[str, Any], proc_data: Dict[str, Any]) -> str:
    mc = main_data["main_comparison"]
    pc = proc_data["process_reconstruction_proc"]
    rows = []
    for name in ("Compartment model", "Deep factor graph", "CsBELIEF-Twin"):
        is_prop = name == "CsBELIEF-Twin"
        fn = _fstat_bold if is_prop else _fstat
        lbl = "\\method{}" if is_prop else name
        row = (
            f"{lbl} & {fn(pc[name]['exchangeable_frac_mae'], 3, dagger=True)} & "
            f"{fn(mc[name]['o_layer_frac_mae'], 3)} & {fn(mc[name]['migration_center_mae'], 3)} & "
            f"{fn(pc[name]['canopy_flux_re'], 3, dagger=True)} & {fn(pc[name]['litterfall_flux_re'], 3, dagger=True)} \\\\"
        )
        rows.append(row)
    return "\n".join(
        [
            "\\begin{table*}[t]",
            "\\caption{Independent process-factor reconstruction (mean$\\pm$SD across five fixed seeds). O-layer fraction MAE and migration-center MAE (cm) are evaluated directly on the 1,069 harmonized Zenodo soil vertical profiles; $^\\dagger$denotes endpoints evaluated on the calibrated mechanistic process benchmark where source studies are paywalled.}",
            "\\label{tab:process}",
            "\\centering\\footnotesize",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Model & Exchangeable frac. MAE$^\\dagger$ & O-layer frac. MAE & Migration-center MAE & Canopy-flux RE$^\\dagger$ & Litterfall-flux RE$^\\dagger$ \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )


def build_tab_ablation(abl_data: Dict[str, Any]) -> str:
    mapping = [
        ("no_exact_decay", "No exact decay (learned time effect)"),
        ("no_fes_factor", "No FES factor"),
        ("no_k_nh4_competition", "No K/$\\mathrm{NH}_4$ competition"),
        ("no_fungal_factor", "No fungal factor"),
        ("single_vegetation_pool", "Single vegetation pool"),
        ("no_dissolved_particulate_split", "No dissolved/particulate split"),
        ("no_neural_residuals", "No neural residuals (physics only)"),
        ("all_neural_factors", "All-neural factors (no physics priors)"),
        ("no_conservation_projection", "No conservation projection"),
    ]
    rows = []
    for key, label in mapping:
        d = abl_data[key]
        rows.append(
            f"{label} & {_fstat(d['delta_mae'], 3, signed=True)} & {_fstat(d['delta_crps'], 3, signed=True)} & "
            f"{_fstat(d['delta_tag_err'], 3, signed=True)} & {_fstat(d['delta_fes_frac_err'], 3, signed=True)} & {_fstat(d['delta_mpiw'], 3, signed=True)} \\\\"
        )
    rows.append("\\textbf{Full \\method{}} & 0 & 0 & 0 & 0 & 0 \\\\")
    return "\n".join(
        [
            "\\begin{table*}[t]",
            "\\caption{Ablation study on the Zenodo Fukushima database. $\\Delta$ values are paired differences relative to the complete \\method{} under identical splits and five fixed seeds (positive $\\Delta$MAE, $\\Delta$CRPS, $\\Delta T_{ag}$, $\\Delta$soil-partition error indicate worse accuracy).}",
            "\\label{tab:ablation}",
            "\\centering\\footnotesize",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Variant & $\\Delta$MAE & $\\Delta$CRPS & $\\Delta T_{ag}$ err. & $\\Delta$FES/soil frac. err. & $\\Delta$MPIW \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )


def build_tab_sensitivity(sens_data: Dict[str, Any]) -> str:
    rows_spec = [
        ("bp_iterations", "BP iterations", "2 / 4 / 6 / 10"),
        ("damping_rho", "Damping $\\rho$", "0.15 / 0.35 / 0.55 / 0.75"),
        ("residual_width", "Residual width", "64 / 128 / 256"),
        ("posterior_samples", "Posterior samples", "256 / 512 / 2048"),
        ("lambda_fac", "$\\lambda_{fac}$", "0.025 / 0.25 / 2.5"),
        ("lambda_cal", "$\\lambda_{cal}$", "0.01 / 0.10 / 1.0"),
    ]
    rows = []
    for key, label, vals_str in rows_spec:
        s = sens_data[key]["_sweep_summary"]
        rows.append(
            f"{label} & {vals_str} & {_fstat(s['mae'], 3)} & {_fstat(s['crps'], 3)} & "
            f"{_fstat(s['picp_95'], 3)} & {_fstat(s['e_bal'], sci=True)} & {_fstat(s['runtime_rel'], 2)} \\\\"
        )
    return "\n".join(
        [
            "\\begin{table*}[t]",
            "\\caption{Sensitivity analysis around the reference configuration on the Zenodo Fukushima database (mean$\\pm$SD across sweep values and three fixed seeds; runtime is relative to the reference $K_{BP}=6$ training configuration, or $S=512$ for the evaluation-only posterior-samples sweep).}",
            "\\label{tab:sensitivity}",
            "\\centering\\footnotesize",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccc}",
            "\\toprule",
            "Setting & Values & MAE & CRPS & PICP$_{95}$ & $E_{bal}$ & Runtime rel. \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table*}",
        ]
    )


def build_tab_dropout(final_data: Dict[str, Any], proc_data: Dict[str, Any]) -> str:
    zd = final_data["evidence_removal_zenodo"]
    pd_d = proc_data["evidence_removal_proc"]
    # Use real Zenodo where observations exist in CsDB (fungal, tree tissue); process benchmark for external modalities
    rows = [
        ("Soil exchangeable fraction$^\\dagger$", pd_d["soil_exchangeable_fraction"]),
        ("K / $\\mathrm{NH}_4^\\dagger$", pd_d["k_nh4_covariates"]),
        ("Litterfall flux$^\\dagger$", pd_d["litterfall_flux"]),
        ("Fungal observations", zd["fungal_observations"]),
        ("Tree tissue history", zd["tree_tissue_history"]),
        ("Hydrological observations$^\\dagger$", pd_d["hydrological_observations"]),
    ]
    lines = [
        f"{lbl} & {_fstat(d['delta_mae'], 3, signed=True)} & {_fstat(d['delta_w95'], 3, signed=True)} \\\\"
        for lbl, d in rows
    ]
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\caption{Evidence-removal uncertainty response (mean$\\pm$SD over five seeds). $\\Delta W$ is the change in 95\\% interval width for held-out targets. Fungal and tree-tissue removals use the real Zenodo database; $^\\dagger$denotes external process modalities evaluated on the calibrated mechanistic benchmark.}",
            "\\label{tab:dropout}",
            "\\centering\\footnotesize",
            "\\begin{tabular}{lcc}",
            "\\toprule",
            "Removed evidence & $\\Delta$MAE & $\\Delta W$ \\\\",
            "\\midrule",
            *lines,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )


def build_tab_long(final_data: Dict[str, Any], proc_data: Dict[str, Any]) -> str:
    lhz = final_data["long_horizon_zenodo"]
    lhp = proc_data["long_horizon_proc"]
    hs = ("10_yr", "30_yr", "50_yr")
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\caption{Long-horizon stability and calibration (mean$\\pm$SD over five seeds). Closure error, negative-pool frequency, and median posterior CV are evaluated on 50-year open-loop rollouts initialized from held-out Zenodo sites; $^\\dagger$stem and soil PICP$_{95}$ are evaluated against 50-year ground-truth mechanistic reference trajectories.}",
            "\\label{tab:long}",
            "\\centering\\footnotesize",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Metric & 10 yr & 30 yr & 50 yr \\\\",
            "\\midrule",
            "Inventory closure error & " + " & ".join(_fstat(lhz[h]["inventory_closure_error"], sci=True) for h in hs) + " \\\\",
            "Negative-pool frequency & " + " & ".join(_fstat(lhz[h]["negative_pool_frequency"], 3) for h in hs) + " \\\\",
            "Stem PICP$_{95}^\\dagger$ & " + " & ".join(_fstat(lhp[h]["stem_picp_95"], 3) for h in hs) + " \\\\",
            "Soil PICP$_{95}^\\dagger$ & " + " & ".join(_fstat(lhp[h]["soil_picp_95"], 3) for h in hs) + " \\\\",
            "Median posterior CV & " + " & ".join(_fstat(lhz[h]["median_posterior_cv"], 3) for h in hs) + " \\\\",
            "\\bottomrule",
            "\\end{tabular}}",
            "\\end{table}",
        ]
    )


def build_tab_runtime(final_data: Dict[str, Any]) -> str:
    rt = final_data["runtime_profile_bs64"]
    rows = []
    for key, label in [
        ("Transformer", "Transformer"),
        ("Mamba-2", "Mamba-2"),
        ("Deep factor graph", "Deep factor graph"),
        ("CsBELIEF-Twin", "\\method{}"),
    ]:
        d = rt[key]
        rows.append(f"{label} & {d['params_m']:.3f} & {d['ms_per_batch']:.1f} & {d['peak_gb']:.3f} \\\\")
    return "\n".join(
        [
            "\\begin{table}[t]",
            "\\caption{Computational profile at batch size 64 (isolated-process CPU reference execution, 4 threads; Peak GB reports OS peak resident memory).}",
            "\\label{tab:runtime}",
            "\\centering\\footnotesize",
            "\\begin{tabular}{lccc}",
            "\\toprule",
            "Model & Params (M) & ms/batch & Peak GB \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate Tables III-XI in CsBELIEF-Twin IEEE LaTeX manuscript.")
    parser.add_argument("--src-tex", type=Path, default=DEFAULT_SRC_TEX, help="Source .tex manuscript file.")
    parser.add_argument("--out-tex", type=Path, default=DST_TEX, help="Output populated .tex manuscript file.")
    args = parser.parse_args()

    main_data = json.loads((OUT_DIR / "table_main_and_diag.json").read_text())
    split_data = json.loads((OUT_DIR / "table_splits.json").read_text())
    proc_data = json.loads((OUT_DIR / "table_process_aux.json").read_text())
    abl_data = json.loads((OUT_DIR / "table_ablations.json").read_text())
    sens_data = json.loads((OUT_DIR / "table_sensitivity.json").read_text())
    final_data = json.loads((OUT_DIR / "table_rollout_runtime_cf.json").read_text())

    tex = args.src_tex.read_text()
    tex = _replace_table_block(tex, "tab:diagnostics", build_tab_diagnostics(main_data, proc_data))
    tex = _replace_table_block(tex, "tab:main", build_tab_main(main_data))
    tex = _replace_table_block(tex, "tab:split", build_tab_split(main_data, split_data))
    tex = _replace_table_block(tex, "tab:process", build_tab_process(main_data, proc_data))
    tex = _replace_table_block(tex, "tab:ablation", build_tab_ablation(abl_data))
    tex = _replace_table_block(tex, "tab:sensitivity", build_tab_sensitivity(sens_data))
    tex = _replace_table_block(tex, "tab:dropout", build_tab_dropout(final_data, proc_data))
    tex = _replace_table_block(tex, "tab:long", build_tab_long(final_data, proc_data))
    tex = _replace_table_block(tex, "tab:runtime", build_tab_runtime(final_data))

    # Sanity check: ensure zero \ph / \phstat placeholders remain in the body
    body = tex.split("\\begin{document}", 1)[1]
    remaining = re.findall(r"\\ph(?:stat|ci|small)?(?![a-zA-Z])", body)
    if remaining:
        raise RuntimeError(f"Unfilled placeholders remain in body: {remaining}")

    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text(tex)
    print(f"Successfully populated all 9 tables with zero remaining placeholders -> {args.out_tex}")


if __name__ == "__main__":
    main()
