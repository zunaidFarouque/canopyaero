"""Raupach (1994) morphometric roughness solver."""

from __future__ import annotations

import warnings

import numpy as np

from canopyaero.io_validate.exceptions import DomainBoundWarning
from canopyaero.roughness.constants import (
    RAUPACH_1994,
    RaupachConstants,
    ScalarOrArray,
    align_and_broadcast,
    restore_scalar_float,
)


def solve_raupach(
    lambda_f: ScalarOrArray,
    h_mean: ScalarOrArray,
    *,
    cd1: float = RAUPACH_1994.cd1,
    cs: float = RAUPACH_1994.cs,
    cr: float = RAUPACH_1994.cr,
    ustar_max: float = RAUPACH_1994.ustar_max,
    psi_h: float = RAUPACH_1994.psi_h,
    kappa: float = RAUPACH_1994.kappa,
    constants: RaupachConstants | None = None,
) -> tuple[ScalarOrArray, ScalarOrArray]:
    """Compute Raupach (1994) displacement height (zd) and roughness length (z0)."""
    if constants is not None:
        cd1, cs, cr = constants.cd1, constants.cs, constants.cr
        ustar_max, psi_h, kappa = (
            constants.ustar_max,
            constants.psi_h,
            constants.kappa,
        )
    if cd1 <= 0.0 or cs < 0.0 or cr <= 0.0 or ustar_max <= 0.0 or kappa <= 0.0:
        raise ValueError("Raupach physical constants must be positive (cs >= 0).")

    is_scalar, (lf_raw, h_raw), nan_mask = align_and_broadcast(lambda_f, h_mean)

    if np.any((~nan_mask) & ((lf_raw <= 0.0) | (lf_raw >= 1.0))):
        warnings.warn(
            "Raupach solver evaluated at or beyond domain bounds "
            "(lambda_f <= 0 or lambda_f >= 1).",
            DomainBoundWarning,
            stacklevel=2,
        )

    lf = np.maximum(lf_raw, 0.0)
    h = np.maximum(h_raw, 0.0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        gamma = np.sqrt(2.0 * cd1 * lf)
        zd_over_h = np.where(gamma > 1e-12, 1.0 - (-np.expm1(-gamma)) / gamma, 0.0)
        zd_over_h = np.clip(zd_over_h, 0.0, 1.0)

        ustar_over_uh = np.minimum(np.sqrt(cs + cr * lf), ustar_max)
        z0_over_h = np.where(
            ustar_over_uh > 0.0,
            (1.0 - zd_over_h) * np.exp(-(kappa / ustar_over_uh) + psi_h),
            0.0,
        )

    zd = zd_over_h * h
    z0 = z0_over_h * h

    zero_mask = (h <= 0.0) | (lf <= 0.0)
    zd = np.where(zero_mask, 0.0, zd)
    z0 = np.where(zero_mask, 0.0, z0)

    zd = np.where(nan_mask, np.nan, zd)
    z0 = np.where(nan_mask, np.nan, z0)
    return restore_scalar_float(zd, is_scalar), restore_scalar_float(z0, is_scalar)
