#!/usr/bin/env python3
"""Export CsBELIEF-Twin JSON experiment reports into LaTeX tables matching Tables III-X."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def _fmt(val: Optional[float], std: Optional[float] = None, digits: int = 3, sci: bool = False) -> str:
    if val is None:
        return "--"
    if sci:
        if std is not None and std > 0:
            return f"{val:.2e} $\\pm$ {std:.2e}"
        return f"{val:.2e}"
    if std is not None:
        return f"{val:.{digits}f} $\\pm$ {std:.{digits}f}"
    return f"{val:.{digits}f}"


def format_diagnostics_table(diag: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table III (tab:diagnostics)",
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Diagnostic & Test \\\\",
        "\\midrule",
        f"BP convergence rate (\\%) & {_fmt(diag.get('bp_convergence_rate_pct'), digits=1)} \\\\",
        f"Iterations to tolerance & {_fmt(diag.get('iterations_to_tolerance'), digits=2)} \\\\",
        f"Projection correction $>1\\%$ (\\%) & {_fmt(diag.get('projection_correction_gt_1pct_pct'), digits=1)} \\\\",
        f"$^{{134}}$Cs/$^{{137}}$Cs log-ratio MAE & {_fmt(diag.get('cs134_cs137_log_ratio_mae'), digits=4)} \\\\",
        f"$^{{137}}$Cs/$^{{133}}$Cs CV (late phase) & {_fmt(diag.get('cs137_cs133_late_cv'), digits=3)} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
    ]
    return "\n".join(lines)


def format_main_table(main_res: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table IV (tab:main)",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "Model & MAE$\\downarrow$ & NRMSE$\\downarrow$ & $R^2\\uparrow$ & CRPS$\\downarrow$ & NLL$\\downarrow$ & PICP$_{95}$ & $E_{bal}\\downarrow$ & $T_{ag}$ err.$\\downarrow$ \\\\",
        "\\midrule",
    ]
    for model_name, m in main_res.items():
        row = [
            f"\\textbf{{{model_name}}}" if model_name == "CsBELIEF-Twin" else model_name,
            _fmt(m["mae"]["mean"], m["mae"]["std"]),
            _fmt(m["nrmse"]["mean"], m["nrmse"]["std"]),
            _fmt(m["r2"]["mean"], m["r2"]["std"]),
            _fmt(m["crps"]["mean"], m["crps"]["std"]),
            _fmt(m["nll"]["mean"], m["nll"]["std"]),
            _fmt(m["picp_95"]["mean"], m["picp_95"]["std"]),
            _fmt(m["e_bal"]["mean"], None, sci=True),
            _fmt(m["tag_err"]["mean"], m["tag_err"]["std"]),
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def format_process_table(main_res: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table Vb (tab:process)",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Model & Exchangeable frac. MAE & O-layer frac. MAE & Migration-center MAE & Canopy-flux RE & Litterfall-flux RE \\\\",
        "\\midrule",
    ]
    for name in ("Compartment model", "Deep factor graph", "CsBELIEF-Twin"):
        if name not in main_res:
            continue
        m = main_res[name]
        row = [
            f"\\textbf{{{name}}}" if name == "CsBELIEF-Twin" else name,
            _fmt(m["exchangeable_frac_mae"]["mean"], m["exchangeable_frac_mae"]["std"]),
            _fmt(m["o_layer_frac_mae"]["mean"], m["o_layer_frac_mae"]["std"]),
            _fmt(m["migration_center_mae"]["mean"], m["migration_center_mae"]["std"]),
            _fmt(m["canopy_flux_re"]["mean"], m["canopy_flux_re"]["std"]),
            _fmt(m["litterfall_flux_re"]["mean"], m["litterfall_flux_re"]["std"]),
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def format_ablation_table(abl_res: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table VI (tab:ablation)",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Variant & $\\Delta$MAE & $\\Delta$CRPS & $\\Delta T_{ag}$ err. & $\\Delta$MPIW & $E_{bal}$ \\\\",
        "\\midrule",
    ]
    for name, m in abl_res.items():
        row = [
            name.replace("_", " "),
            _fmt(m.get("delta_mae")),
            _fmt(m.get("delta_crps")),
            _fmt(m.get("delta_tag_err")),
            _fmt(m.get("delta_mpiw")),
            _fmt(m.get("e_bal"), sci=True),
        ]
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\textbf{Full CsBELIEF-Twin} & 0 & 0 & 0 & 0 & -- \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def format_evidence_removal_table(ev: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table VIII (tab:dropout)",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Removed evidence & $\\Delta$MAE & $\\Delta W$ \\\\",
        "\\midrule",
    ]
    for name, m in ev.items():
        lines.append(f"{name.replace('_', ' ')} & {_fmt(m.get('delta_mae'))} & {_fmt(m.get('delta_w95'))} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def format_long_horizon_table(lh: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table IX (tab:long)",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Metric & 10 yr & 30 yr & 50 yr \\\\",
        "\\midrule",
    ]
    keys = [
        ("Inventory closure error", "inventory_closure_error", True),
        ("Negative-pool frequency", "negative_pool_frequency", False),
        ("Stem PICP$_{95}$", "stem_picp_95", False),
        ("Soil PICP$_{95}$", "soil_picp_95", False),
        ("Median posterior CV", "median_posterior_cv", False),
    ]
    for label, k, sci in keys:
        vals = [_fmt(lh.get(h, {}).get(k), sci=sci) for h in ("10_yr", "30_yr", "50_yr")]
        lines.append(f"{label} & " + " & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def format_runtime_table(rt: Dict[str, Any]) -> str:
    lines = [
        "% Auto-generated Table X (tab:runtime)",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Model & Params (M) & ms/batch & Peak GB \\\\",
        "\\midrule",
    ]
    for name, m in rt.items():
        lines.append(
            f"{name} & {_fmt(m.get('params_m'), digits=3)} & {_fmt(m.get('ms_per_batch'), digits=1)} & {_fmt(m.get('peak_gb'), digits=4)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export experiment JSON to LaTeX tables.")
    parser.add_argument("results_json", type=str)
    parser.add_argument("--out-tex", type=str, default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.results_json).read_text())
    blocks = [
        format_diagnostics_table(data["diagnostics"]),
        "",
        format_main_table(data["main_comparison"]),
        "",
        format_process_table(data["main_comparison"]),
        "",
        format_ablation_table(data["ablation_study"]),
        "",
        format_evidence_removal_table(data["evidence_removal_calibration"]),
        "",
        format_long_horizon_table(data["long_horizon_stability"]),
        "",
        format_runtime_table(data["runtime_profile"]),
    ]
    tex = "\n".join(blocks)
    if args.out_tex:
        Path(args.out_tex).write_text(tex)
        print(f"Wrote LaTeX tables to {args.out_tex}")
    else:
        print(tex)


if __name__ == "__main__":
    main()
