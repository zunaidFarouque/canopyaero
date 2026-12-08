"""Millward-Hopkins et al. (2011) heterogeneous-height roughness solver."""

from __future__ import annotations

import warnings

import numpy as np

from canopyaero.io_validate.exceptions import DomainBoundWarning
from canopyaero.roughness.constants import (
    MILLWARD_HOPKINS_2011,
    MillwardHopkinsConstants,
    ScalarOrArray,
    align_and_broadcast,
    restore_scalar_float,
)


def solve_millward_hopkins(
    lambda_p: ScalarOrArray,
    lambda_f: ScalarOrArray,
    h_av: ScalarOrArray,
    h_std: ScalarOrArray = 0.0,
    *,
    cd_b: float = MILLWARD_HOPKINS_2011.cd_b,
    kappa: float = MILLWARD_HOPKINS_2011.kappa,
    constants: MillwardHopkinsConstants = MILLWARD_HOPKINS_2011,
) -> tuple[ScalarOrArray, ScalarOrArray]:
    """Compute Millward-Hopkins et al. (2011) zd and z0 with verified 0.19 splice."""
    if cd_b <= 0.0 or kappa <= 0.0:
        raise ValueError("Parameters cd_b and kappa must be strictly positive.")

    is_scalar, (lp_raw, lf_raw, hav_raw, hstd_raw), nan_mask = align_and_broadcast(
        lambda_p, lambda_f, h_av, h_std
    )

    if np.any((~nan_mask) & ((lp_raw <= 0.0) | (lp_raw >= 1.0) | (lf_raw >= 1.0))):
        warnings.warn(
            "Millward-Hopkins solver evaluated at or beyond domain bounds "
            "(lambda_p in {0, 1} or lambda_f >= 1).",
            DomainBoundWarning,
            stacklevel=2,
        )

    lp = np.clip(lp_raw, 0.0, 1.0)
    lf = np.maximum(lf_raw, 0.0)
    hav = np.maximum(hav_raw, 0.0)
    hstd = np.maximum(hstd_raw, 0.0)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        c_exp = constants.exp_coeff
        e_term = -np.expm1(-c_exp * lp)

        zdu_ge = (c_exp * lp - e_term) / (c_exp * lp * e_term)
        lp3 = lp**3
        zdu_lt = (
            constants.num_c1 * lp + (constants.num_c3 * lp3 + constants.num_ce) * e_term
        ) / (
            (constants.den_c0 + constants.den_c1 * lp + constants.den_c3 * lp3) * e_term
        )

        zdu_over_h = np.where(lp >= constants.lp_threshold, zdu_ge, zdu_lt)
        zdu_over_h = np.where(lp > 0.0, np.clip(zdu_over_h, 0.0, 1.0), 0.0)

        one_minus_zdu = np.maximum(1.0 - zdu_over_h, 0.0)
        denom = 0.5 * cd_b * (kappa**-2) * lf * one_minus_zdu
        exponent = np.where(denom > 0.0, -1.0 / np.sqrt(denom), -np.inf)
        z0u_over_h = np.where(denom > 0.0, one_minus_zdu * np.exp(exponent), 0.0)

        sigma_ratio = np.where(hav > 0.0, hstd / hav, 0.0)
        has_het = (sigma_ratio > 0.0) & (lp > 0.0)
        zd_het_delta = np.where(
            has_het,
            (constants.zd_log_slope * np.log(lp) + constants.zd_log_intercept)
            * sigma_ratio,
            0.0,
        )
        z0_het_delta = np.where(
            (sigma_ratio > 0.0) & (lf > 0.0),
            np.expm1(constants.z0_exp_coeff * lf)
            * np.power(sigma_ratio, np.exp(constants.z0_pow_exp_coeff * lf)),
            0.0,
        )

        zd = np.maximum(zdu_over_h + zd_het_delta, 0.0) * hav
        z0 = np.maximum(z0u_over_h + z0_het_delta, 0.0) * hav

    zero_zd_mask = (hav <= 0.0) | (lp <= 0.0)
    zero_z0_mask = zero_zd_mask | (lp >= 1.0) | (lf <= 0.0)
    zd = np.where(zero_zd_mask, 0.0, zd)
    z0 = np.where(zero_z0_mask, 0.0, z0)

    zd = np.where(nan_mask, np.nan, zd)
    z0 = np.where(nan_mask, np.nan, z0)
    return restore_scalar_float(zd, is_scalar), restore_scalar_float(z0, is_scalar)
