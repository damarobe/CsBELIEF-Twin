"""Exact radionuclide physics, compartment definitions, and conservation projection.

Implements:
- Eq. (1), (4), (6): Exact isotope decay for 137Cs (T_1/2 = 30.018 yr, IAEA-493)
  and auxiliary 134Cs (T_1/2 = 2.0644 yr, IAEA-482) in atom space.
- Eq. (3): Principal 13-compartment forest radiocesium state space.
- Eq. (7), (8): Ecosystem inventory closure and covariance-weighted affine
  manifold projection Pi_cons with minimal active-set non-negativity restoration.
- Eq. (18): Numerical inventory closure residual E_bal.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch

# IAEA reference half-lives (Sec. I, III; iaea493, iaea482)
HALF_LIFE_CS137_YR: float = 30.018
HALF_LIFE_CS134_YR: float = 2.0644
SECONDS_PER_YEAR: float = 365.2425 * 24.0 * 3600.0

LAMBDA_CS137_YR: float = math.log(2.0) / HALF_LIFE_CS137_YR
LAMBDA_CS134_YR: float = math.log(2.0) / HALF_LIFE_CS134_YR
LAMBDA_CS137_SEC: float = LAMBDA_CS137_YR / SECONDS_PER_YEAR
LAMBDA_CS134_SEC: float = LAMBDA_CS134_YR / SECONDS_PER_YEAR

# Normalization scale: 1 normalized atom-unit = 1e12 atoms/m^2 (~ 0.73 Bq/m^2 for 137Cs)
# Modeling in normalized atom units keeps floating-point exponents well-conditioned
# while preserving exact linearity A = lambda * N_atoms.
ATOM_SCALE: float = 1e12

# Eq. (3): Principal 137Cs compartments
INTERNAL_COMPARTMENTS: Tuple[str, ...] = (
    "canopy",
    "litter",
    "organic",
    "exch",
    "FES",
    "soilwater",
    "root",
    "sapwood",
    "heartwood",
    "foliage",
    "fungi",
)

EXPORT_COMPARTMENTS: Tuple[str, ...] = (
    "stream_d",
    "stream_p",
)

COMPARTMENTS: Tuple[str, ...] = INTERNAL_COMPARTMENTS + EXPORT_COMPARTMENTS
COMPARTMENT_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(COMPARTMENTS)}
NUM_INTERNAL: int = len(INTERNAL_COMPARTMENTS)
NUM_COMPARTMENTS: int = len(COMPARTMENTS)

# Subset indices for mechanistic and evaluation groupings
SOIL_POOL_INDICES: Tuple[int, ...] = (
    COMPARTMENT_TO_IDX["organic"],
    COMPARTMENT_TO_IDX["exch"],
    COMPARTMENT_TO_IDX["FES"],
    COMPARTMENT_TO_IDX["soilwater"],
)
MINERAL_SOIL_INDICES: Tuple[int, ...] = (
    COMPARTMENT_TO_IDX["exch"],
    COMPARTMENT_TO_IDX["FES"],
    COMPARTMENT_TO_IDX["soilwater"],
)
TREE_ABOVEGROUND_INDICES: Tuple[int, ...] = (
    COMPARTMENT_TO_IDX["sapwood"],
    COMPARTMENT_TO_IDX["heartwood"],
    COMPARTMENT_TO_IDX["foliage"],
)
TREE_ALL_INDICES: Tuple[int, ...] = (
    COMPARTMENT_TO_IDX["root"],
    COMPARTMENT_TO_IDX["sapwood"],
    COMPARTMENT_TO_IDX["heartwood"],
    COMPARTMENT_TO_IDX["foliage"],
)
CANOPY_ALL_INDICES: Tuple[int, ...] = (
    COMPARTMENT_TO_IDX["canopy"],
    COMPARTMENT_TO_IDX["foliage"],
)


def decay_constant_yr(isotope: int = 137) -> float:
    """Return decay constant lambda (yr^-1) for isotope 137 or 134."""
    if isotope == 137:
        return LAMBDA_CS137_YR
    if isotope == 134:
        return LAMBDA_CS134_YR
    raise ValueError(f"Unsupported cesium isotope: {isotope}. Expected 137 or 134.")


def decay_constant_sec(isotope: int = 137) -> float:
    """Return decay constant lambda (s^-1) for isotope 137 or 134."""
    if isotope == 137:
        return LAMBDA_CS137_SEC
    if isotope == 134:
        return LAMBDA_CS134_SEC
    raise ValueError(f"Unsupported cesium isotope: {isotope}. Expected 137 or 134.")


def atoms_to_activity(
    atoms_norm: torch.Tensor,
    isotope: int = 137,
    atom_scale: float = ATOM_SCALE,
) -> torch.Tensor:
    """Convert normalized atom count N / atom_scale to activity A = lambda * N (Bq)."""
    lam_sec = decay_constant_sec(isotope)
    return atoms_norm * (lam_sec * atom_scale)


def activity_to_atoms(
    activity_bq: torch.Tensor,
    isotope: int = 137,
    atom_scale: float = ATOM_SCALE,
) -> torch.Tensor:
    """Convert activity A (Bq) to normalized atom count N / atom_scale = A / (lambda * atom_scale)."""
    lam_sec = decay_constant_sec(isotope)
    return activity_bq / (lam_sec * atom_scale)


def apply_exact_decay(
    atoms: torch.Tensor,
    dt_yr: torch.Tensor | float,
    isotope: int = 137,
) -> torch.Tensor:
    """Hard decay factor in atom space (Eq. 4 & Eq. 6): N_tilde = N * exp(-lambda * dt).

    Zero learnable parameters. Exact to floating-point precision.
    """
    lam = decay_constant_yr(isotope)
    if not torch.is_tensor(dt_yr):
        factor = math.exp(-lam * float(dt_yr))
        return atoms * factor
    dt = dt_yr.to(dtype=atoms.dtype, device=atoms.device)
    while dt.ndim < atoms.ndim:
        dt = dt.unsqueeze(-1)
    return atoms * torch.exp(-lam * dt)


def apply_exact_decay_log_beliefs(
    mu_z: torch.Tensor,
    prec_z: torch.Tensor,
    dt_yr: torch.Tensor | float,
    isotope: int = 137,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Analytic Gaussian message propagation of exact decay in log-inventory space.

    For z = log(N + eps), when N >> eps, z_tilde = z - lambda * dt, leaving
    variance (and precision) unchanged. Near zero (N ~ eps), we apply the exact
    mean transform and first-order Jacobian variance scaling so N=0 stays at log(eps).
    """
    lam = decay_constant_yr(isotope)
    if not torch.is_tensor(dt_yr):
        decay_factor = torch.tensor(math.exp(-lam * float(dt_yr)), dtype=mu_z.dtype, device=mu_z.device)
    else:
        dt = dt_yr.to(dtype=mu_z.dtype, device=mu_z.device)
        while dt.ndim < mu_z.ndim:
            dt = dt.unsqueeze(-1)
        decay_factor = torch.exp(-lam * dt)

    n_est = torch.clamp(torch.exp(mu_z) - eps, min=0.0)
    n_decayed = n_est * decay_factor
    mu_tilde = torch.log(n_decayed + eps)

    # dz_tilde / dz = (exp(z) * exp(-lam*dt)) / (n_decayed + eps)
    # Clamped in (0, 1] for numerical stability.
    jac = torch.clamp((torch.exp(mu_z) * decay_factor) / (n_decayed + eps), min=1e-3, max=1.0)
    prec_tilde = prec_z / (jac * jac)
    return mu_tilde, prec_tilde


def project_conservation_manifold(
    samples: torch.Tensor,
    target_total: torch.Tensor,
    covariance: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
    max_active_set_iters: int = 15,
) -> torch.Tensor:
    """Project posterior atom samples onto the affine conservation manifold (Eq. 8).

    Constraint: a^T n = b, with a = 1 (all ones over internal ecosystem pools),
    b = sum_c N_tilde_{c,t} + I_t - O_t >= 0, and n >= 0.

    Uses covariance-weighted projection:
        Pi_cons(n) = n - Sigma a (a^T Sigma a)^{-1} (a^T n - b)
    followed by minimal active-set projection when any component becomes negative,
    preserving exact mass conservation and non-negativity.

    Args:
        samples: Tensor of shape (..., S, C) or (..., C) representing non-negative atom samples.
        target_total: Tensor broadcastable to samples[..., 0] giving b >= 0.
        covariance: Optional covariance tensor of shape (..., C, C) or diagonal variances (..., C).
                    If None, uses empirical diagonal variance across samples (or identity).
        eps: Numerical stabilizer.
        max_active_set_iters: Maximum active-set iterations for non-negativity restoration.

    Returns:
        Projected samples with identical shape as `samples`, satisfying sum_c n_c == b and n_c >= 0.
    """
    orig_dtype = samples.dtype
    n = samples.to(torch.float64)
    b = torch.clamp(target_total.to(torch.float64), min=0.0)
    if b.ndim < n.ndim:
        b = b.unsqueeze(-1)  # (..., 1)

    c_dim = n.shape[-1]

    # Build positive-definite weights w = Sigma @ 1 (or diagonal variances)
    if covariance is None:
        if n.ndim >= 2 and n.shape[-2] > 1:
            # Diagonal variance across the sample axis (-2), broadcast across samples
            var = n.var(dim=-2, unbiased=False, keepdim=True) + eps
            weights = var.expand_as(n)
        else:
            weights = torch.ones_like(n)
    elif covariance.ndim == n.ndim + 1 or (covariance.ndim >= 2 and covariance.shape[-2:] == (c_dim, c_dim)):
        # Full covariance matrix Sigma: w = Sigma @ 1
        cov64 = covariance.to(torch.float64)
        ones = torch.ones(c_dim, dtype=torch.float64, device=n.device)
        # Align batch dimensions
        while cov64.ndim < n.ndim + 1:
            cov64 = cov64.unsqueeze(-3)
        w = torch.matmul(cov64, ones)  # (..., C)
        # Ensure positive projection weights (fallback to diagonal if off-diag makes w <= 0)
        diag = torch.diagonal(cov64, dim1=-2, dim2=-1)
        weights = torch.where(w > eps, w, torch.clamp(diag, min=eps))
        weights = weights.expand_as(n)
    elif covariance.shape == n.shape:
        weights = torch.clamp(covariance.to(torch.float64), min=eps)
    else:
        # Diagonal variances provided
        var64 = torch.clamp(covariance.to(torch.float64), min=eps)
        while var64.ndim < n.ndim:
            var64 = var64.unsqueeze(-2)
        weights = var64.expand_as(n)

    # Initial unconstrained covariance-weighted affine projection (Eq. 8)
    denom = weights.sum(dim=-1, keepdim=True).clamp(min=eps)
    residual = n.sum(dim=-1, keepdim=True) - b
    proj = n - weights * (residual / denom)

    # Minimal active-set restoration for non-negativity (n_c >= 0, sum_c n_c = b)
    if (proj < 0.0).any():
        active = torch.ones_like(proj, dtype=torch.bool)
        for _ in range(max_active_set_iters):
            neg_mask = proj < 0.0
            if not neg_mask.any():
                break
            active = active & (~neg_mask)
            proj = torch.where(active, proj, torch.zeros_like(proj))

            # If all components were clamped on a row (e.g., b == 0), distribute uniformly
            no_active = ~active.any(dim=-1, keepdim=True)
            eff_weights = torch.where(active, weights, torch.zeros_like(weights))
            eff_weights = torch.where(no_active, torch.ones_like(weights), eff_weights)

            eff_denom = eff_weights.sum(dim=-1, keepdim=True).clamp(min=eps)
            rem_residual = proj.sum(dim=-1, keepdim=True) - b
            proj = proj - eff_weights * (rem_residual / eff_denom)

        # Final safeguard for floating-point negative zeros
        proj = torch.clamp(proj, min=0.0)
        s = proj.sum(dim=-1, keepdim=True)
        # Rescale only where sum > 0 to eliminate tiny truncation residuals
        scale = torch.where(s > eps, b / s.clamp(min=eps), torch.ones_like(s))
        proj = torch.where(
            s > eps,
            proj * scale,
            torch.full_like(proj, 1.0 / c_dim) * b,
        )

    return proj.to(orig_dtype)


def compute_inventory_closure_error(
    n_t: torch.Tensor,
    n_t1: torch.Tensor,
    dt_yr: torch.Tensor | float,
    inputs: torch.Tensor,
    exports: torch.Tensor,
    isotope: int = 137,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute numerical inventory closure residual E_bal (Eq. 18).

    E_bal = |N_{t+1} - exp(-lambda * dt) * N_t - I_t + O_t| / (exp(-lambda * dt) * N_t + I_t + eps)
    where N_t and N_{t+1} are total internal ecosystem inventories (summed over internal pools).
    """
    decayed_total = apply_exact_decay(n_t, dt_yr, isotope=isotope)
    num = torch.abs(n_t1 - decayed_total - inputs + exports)
    den = decayed_total + inputs + eps
    return num / den
