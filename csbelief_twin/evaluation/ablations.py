"""Ablation study (Table VI) and sensitivity analysis (Table VII) configuration builders."""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

from ..config import AblationConfig, CsBELIEFConfig


def build_ablation_configs(base_config: CsBELIEFConfig) -> Dict[str, CsBELIEFConfig]:
    """Return all 9 ablation variants plus Full CsBELIEF-Twin from Table VI (tab:ablation)."""
    variants: Dict[str, AblationConfig] = {
        "no_exact_decay": AblationConfig(use_exact_decay=False),
        "no_fes_factor": AblationConfig(use_fes_factor=False),
        "no_k_nh4_competition": AblationConfig(use_k_competition=False),
        "no_fungal_factor": AblationConfig(use_fungal_factor=False),
        "single_vegetation_pool": AblationConfig(single_vegetation_pool=True),
        "no_dissolved_particulate_split": AblationConfig(split_hydrological_export=False),
        "no_neural_residuals": AblationConfig(use_neural_residuals=False),
        "all_neural_factors": AblationConfig(all_neural_factors=True),
        "no_conservation_projection": AblationConfig(use_conservation_projection=False),
        "full_csbelief_twin": AblationConfig(),
    }
    configs: Dict[str, CsBELIEFConfig] = {}
    for name, abl in variants.items():
        cfg = copy.deepcopy(base_config)
        cfg.ablation = abl
        configs[name] = cfg
    return configs


def build_sensitivity_grid(base_config: CsBELIEFConfig) -> Dict[str, List[Tuple[str, CsBELIEFConfig]]]:
    """Return the exact hyperparameter sensitivity grid from Table VII (tab:sensitivity)."""
    grid: Dict[str, List[Tuple[str, CsBELIEFConfig]]] = {
        "bp_iterations": [],
        "damping_rho": [],
        "residual_width": [],
        "posterior_samples": [],
        "lambda_fac": [],
        "lambda_cal": [],
    }

    for k in (2, 4, 6, 10):
        c = copy.deepcopy(base_config)
        c.bp_iterations = k
        grid["bp_iterations"].append((str(k), c))

    for rho in (0.15, 0.35, 0.55, 0.75):
        c = copy.deepcopy(base_config)
        c.bp_damping = rho
        grid["damping_rho"].append((f"{rho:.2f}", c))

    for w in (64, 128, 256):
        c = copy.deepcopy(base_config)
        c.residual_hidden_dim = w
        grid["residual_width"].append((str(w), c))

    for s in (256, 512, 2048):
        c = copy.deepcopy(base_config)
        c.training.test_posterior_samples = s
        grid["posterior_samples"].append((str(s), c))

    for lf in (0.025, 0.25, 2.5):
        c = copy.deepcopy(base_config)
        c.training.lambda_fac = lf
        grid["lambda_fac"].append((str(lf), c))

    for lc in (0.01, 0.10, 1.0):
        c = copy.deepcopy(base_config)
        c.training.lambda_cal = lc
        grid["lambda_cal"].append((str(lc), c))

    return grid
