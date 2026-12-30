"""Configuration dataclasses matching the CsBELIEF-Twin reference protocol (Table II & Sec. VII)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AblationConfig:
    """Boolean toggles for all 9 ablation variants in Table VI (tab:ablation)."""

    use_exact_decay: bool = True
    use_fes_factor: bool = True
    use_k_competition: bool = True
    use_fungal_factor: bool = True
    single_vegetation_pool: bool = False
    split_hydrological_export: bool = True
    use_neural_residuals: bool = True
    all_neural_factors: bool = False
    use_conservation_projection: bool = True


@dataclass
class TrainingConfig:
    """Reference optimization and evaluation protocol (Section VII, Table II)."""

    optimizer: str = "adamw"
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    max_epochs: int = 300
    early_stopping_patience: int = 35
    batch_size: int = 64
    grad_clip_norm: float = 1.0
    lambda_fac: float = 0.25
    lambda_cal: float = 0.10
    lambda_res: float = 1e-4
    seeds: Tuple[int, ...] = (11, 29, 47, 71, 101)
    val_posterior_samples: int = 512
    test_posterior_samples: int = 2048
    train_posterior_samples: int = 64


@dataclass
class CsBELIEFConfig:
    """Complete architectural configuration for CsBELIEF-Twin."""

    # Dimensionality settings (Table II)
    evidence_hidden_dim: int = 128
    embedding_dim: int = 64
    categorical_embed_dim: int = 16
    residual_hidden_dim: int = 128
    dropout: float = 0.05

    # Belief propagation settings (Table II & Section VII)
    bp_iterations: int = 6
    eval_max_bp_iterations: int = 12
    bp_convergence_tol: float = 1e-3
    bp_damping: float = 0.35

    # Numerical stability
    log_eps: float = 1e-12
    min_precision: float = 1e-4
    max_precision: float = 1e4
    sigma_point_alpha: float = 0.5
    sigma_point_beta: float = 2.0
    sigma_point_kappa: float = 0.0

    # Vocabulary sizes for categorical context embeddings
    num_sites: int = 256
    num_species: int = 32
    num_forest_types: int = 8
    num_compartments: int = 13
    num_measurement_types: int = 10
    num_unit_types: int = 8
    num_fungal_guilds: int = 6
    num_covariates: int = 16

    # Auxiliary isotope support
    enable_cs134: bool = True

    # Ablations and training
    ablation: AblationConfig = field(default_factory=AblationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
