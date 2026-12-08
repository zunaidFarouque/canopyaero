"""Macdonald et al. (1998) morphometric roughness solver."""

from __future__ import annotations

import warnings

import numpy as np

from canopyaero.io_validate.exceptions import DomainBoundWarning
from canopyaero.roughness.constants import (
    MACDONALD_STAGGERED,
    MacdonaldConstants,
    ScalarOrArray,
    align_and_broadcast,
    restore_scalar_float,
)


def solve_macdonald(
    lambda_p: ScalarOrArray,
    lambda_f: ScalarOrArray,
    h_mean: ScalarOrArray,
    *,
    alpha: float = MACDONALD_STAGGERED.alpha,
    beta: float = MACDONALD_STAGGERED.beta,
    cd_b: float = MACDONALD_STAGGERED.cd_b,
    kappa: float = MACDONALD_STAGGERED.kappa,
    constants: MacdonaldConstants | None = None,
) -> tuple[ScalarOrArray, ScalarOrArray]:
    """Compute Macdonald et al. (1998) displacement height (zd) and roughness (z0)."""
    if constants is not None:
        alpha = constants.alpha
        beta = constants.beta
        cd_b = constants.cd_b
        kappa = constants.kappa
    if alpha <= 0.0 or beta <= 0.0 or cd_b <= 0.0 or kappa <= 0.0:
        raise ValueError(
            "Macdonald parameters alpha, beta, cd_b, and kappa must be positive."
        )

    is_scalar, (lp_raw, lf_raw, h_raw), nan_mask = align_and_broadcast(
        lambda_p, lambda_f, h_mean
    )

    bound_hit = (~nan_mask) & ((lp_raw <= 0.0) | (lp_raw >= 1.0) | (lf_raw >= 1.0))
    if np.any(bound_hit):
        warnings.warn(
            "Macdonald solver evaluated at or beyond domain bounds "
            "(lambda_p in {0, 1} or lambda_f >= 1).",
            DomainBoundWarning,
            stacklevel=2,
        )

    lp = np.clip(lp_raw, 0.0, 1.0)
    lf = np.maximum(lf_raw, 0.0)
    h = np.maximum(h_raw, 0.0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        zd_over_h = 1.0 + np.power(alpha, -lp) * (lp - 1.0)
        zd_over_h = np.clip(zd_over_h, 0.0, 1.0)
        one_minus_zd = np.maximum(1.0 - zd_over_h, 0.0)

        denom = 0.5 * beta * (cd_b / (kappa**2)) * one_minus_zd * lf
        exponent = np.where(denom > 0.0, -1.0 / np.sqrt(denom), -np.inf)
        z0_over_h = np.where(denom > 0.0, one_minus_zd * np.exp(exponent), 0.0)

    zd = zd_over_h * h
    z0 = z0_over_h * h

    zero_zd_mask = (h <= 0.0) | (lp <= 0.0)
    zero_z0_mask = zero_zd_mask | (lp >= 1.0) | (lf <= 0.0)
    zd = np.where(zero_zd_mask, 0.0, zd)
    z0 = np.where(zero_z0_mask, 0.0, z0)

    zd = np.where(nan_mask, np.nan, zd)
    z0 = np.where(nan_mask, np.nan, z0)
    return restore_scalar_float(zd, is_scalar), restore_scalar_float(z0, is_scalar)
