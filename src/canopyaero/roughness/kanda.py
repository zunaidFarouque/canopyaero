"""Kanda et al. (2013) height-variability morphometric roughness solver."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from canopyaero.io_validate.exceptions import (
    DomainBoundWarning,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
)
from canopyaero.roughness.constants import (
    KANDA_2013,
    KANDA_EMPIRICAL_LP_CEILING,
    MACDONALD_STAGGERED,
    SPIKE_INFLATION_WARN_THRESHOLD_PCT,
    BoolOrArray,
    FloatArray,
    KandaConstants,
    ScalarOrArray,
    align_and_broadcast,
    restore_scalar_bool,
    restore_scalar_float,
)
from canopyaero.roughness.macdonald import solve_macdonald


@dataclass(frozen=True, slots=True)
class KandaDiagnostics:
    """Diagnostic flags produced by Kanda et al. (2013)."""

    kanda_clamped: BoolOrArray
    domain_bound_flagged: BoolOrArray
    rsl_ratio_flagged: BoolOrArray
    spike_inflation_pct: ScalarOrArray


def solve_kanda(
    lambda_p: ScalarOrArray,
    lambda_f: ScalarOrArray,
    h_av: ScalarOrArray,
    h_std: ScalarOrArray,
    h_max: ScalarOrArray,
    *,
    h_max_raw: ScalarOrArray | None = None,
    alpha: float = MACDONALD_STAGGERED.alpha,
    beta: float = MACDONALD_STAGGERED.beta,
    cd_b: float = MACDONALD_STAGGERED.cd_b,
    kappa: float = MACDONALD_STAGGERED.kappa,
    constants: KandaConstants = KANDA_2013,
) -> tuple[ScalarOrArray, ScalarOrArray, KandaDiagnostics]:
    """Compute Kanda et al. (2013) zd, z0, and QA flags."""
    hmax_unclipped: FloatArray | None
    if h_max_raw is None:
        is_scalar, (lp_raw, lf_raw, hav_raw, hstd_raw, hmax_raw_in), nan_mask = (
            align_and_broadcast(lambda_p, lambda_f, h_av, h_std, h_max)
        )
        hmax_unclipped = None
    else:
        (
            is_scalar,
            (lp_raw, lf_raw, hav_raw, hstd_raw, hmax_raw_in, hmax_unclipped),
            nan_mask,
        ) = align_and_broadcast(lambda_p, lambda_f, h_av, h_std, h_max, h_max_raw)

    lp = np.clip(lp_raw, 0.0, 1.0)
    lf = np.maximum(lf_raw, 0.0)
    hav = np.maximum(hav_raw, 0.0)
    hstd = np.maximum(hstd_raw, 0.0)
    hmax = np.maximum(hmax_raw_in, 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainBoundWarning)
        _, z0_mac_raw = solve_macdonald(
            lp, lf, hav, alpha=alpha, beta=beta, cd_b=cd_b, kappa=kappa
        )
    z0_mac = np.asarray(z0_mac_raw, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        valid_h = (hav > 0.0) & (hmax > 0.0) & (lp > 0.0)
        x_unclamped = np.where(hmax > 0.0, (hstd + hav) / hmax, 0.0)
        x_clamped = np.clip(x_unclamped, 0.0, 1.0)

        zd_hmax_raw = (
            constants.c0 * (x_clamped**2)
            + (constants.a0 * np.power(lp, constants.b0) - constants.c0) * x_clamped
        )
        zd_hmax_clamped = np.clip(zd_hmax_raw, 0.0, 1.0)
        zd = np.where(valid_h, zd_hmax_clamped * hmax, 0.0)

        y_val = np.where(hav > 0.0, lp * hstd / hav, 0.0)
        mod_factor = constants.b1 * (y_val**2) + constants.c1 * y_val + constants.a1
        z0_unclamped = np.where(
            valid_h & (lp < 1.0) & (lf > 0.0), mod_factor * z0_mac, 0.0
        )
        z0_hmax_exceeded = valid_h & (z0_unclamped > hmax)
        z0 = np.where(z0_hmax_exceeded, hmax, np.maximum(z0_unclamped, 0.0))

    x_exceeded = (~nan_mask) & valid_h & (x_unclamped > 1.0)
    zd_exceeded = (~nan_mask) & valid_h & (zd_hmax_raw > 1.0)
    z0_exceeded = (~nan_mask) & z0_hmax_exceeded
    clamped_mask = x_exceeded | zd_exceeded | z0_exceeded
    rsl_ratio_mask = zd_exceeded | z0_exceeded

    lp_ceiling_hit = (~nan_mask) & (lp_raw > KANDA_EMPIRICAL_LP_CEILING)
    bound_mask = (
        lp_ceiling_hit
        | clamped_mask
        | ((~nan_mask) & ((lp_raw <= 0.0) | (lp_raw >= 1.0) | (lf_raw >= 1.0)))
    )

    if np.any(bound_mask):
        warnings.warn(
            "Kanda solver hit empirical ceiling (lambda_p > 0.60), boundary guard, "
            "or clamping (X/zd/z0 > Hmax).",
            DomainBoundWarning,
            stacklevel=2,
        )
    if np.any(rsl_ratio_mask):
        warnings.warn(
            "Kanda raw zd/Hmax or z0/Hmax exceeded 1.0 "
            "(Roughness Sublayer breakdown regime).",
            RoughnessSublayerWarning,
            stacklevel=2,
        )

    spike_pct = np.zeros_like(zd, dtype=np.float64)
    if hmax_unclipped is not None:
        hmax_u = np.maximum(hmax_unclipped, 0.0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            x_u = np.clip(np.where(hmax_u > 0.0, (hstd + hav) / hmax_u, 0.0), 0.0, 1.0)
            zd_u_ratio = np.clip(
                constants.c0 * (x_u**2)
                + (constants.a0 * np.power(lp, constants.b0) - constants.c0) * x_u,
                0.0,
                1.0,
            )
            zd_u = np.where(valid_h & (hmax_u > 0.0), zd_u_ratio * hmax_u, 0.0)
            spike_pct = np.where(zd > 0.0, ((zd_u - zd) / zd) * 100.0, 0.0)
        if np.any((~nan_mask) & (spike_pct > SPIKE_INFLATION_WARN_THRESHOLD_PCT)):
            max_shift = float(np.nanmax(spike_pct))
            warnings.warn(
                f"Unclipped h_max_raw inflated Kanda zd by {max_shift:.2f}% "
                f"(> {SPIKE_INFLATION_WARN_THRESHOLD_PCT}%).",
                SpikeInflationWarning,
                stacklevel=2,
            )

    zd = np.where(nan_mask, np.nan, zd)
    z0 = np.where(nan_mask, np.nan, z0)
    spike_pct = np.where(nan_mask, np.nan, spike_pct)

    diag = KandaDiagnostics(
        kanda_clamped=restore_scalar_bool(clamped_mask, is_scalar),
        domain_bound_flagged=restore_scalar_bool(bound_mask, is_scalar),
        rsl_ratio_flagged=restore_scalar_bool(rsl_ratio_mask, is_scalar),
        spike_inflation_pct=restore_scalar_float(spike_pct, is_scalar),
    )
    return (
        restore_scalar_float(zd, is_scalar),
        restore_scalar_float(z0, is_scalar),
        diag,
    )
