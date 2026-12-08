"""Kent et al. (2017a, 2017b) joint solid-building and porous-vegetation solver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from canopyaero.roughness.constants import (
    DRAG_CURVES_KENT_2017B,
    KANDA_2013,
    MACDONALD_STAGGERED,
    BoolOrArray,
    FloatArray,
    KandaConstants,
    ScalarOrArray,
    align_and_broadcast,
    align_bool_masks,
    restore_scalar_bool,
    restore_scalar_float,
)
from canopyaero.roughness.drag_curves import (
    DragCurveName,
    PorosityType,
    aggregate_multiclass_vegetation,
)
from canopyaero.roughness.kanda import solve_kanda
from canopyaero.roughness.macdonald import solve_macdonald

KentBaseMethod = Literal["kanda", "macdonald"]


@dataclass(frozen=True, slots=True)
class KentCouplingResult:
    """Outputs and effective morphometric intermediates for Kent et al. (2017b)."""

    zd: ScalarOrArray
    z0: ScalarOrArray
    lambda_p_eff: ScalarOrArray
    lambda_f_eff: ScalarOrArray
    cd_veg: ScalarOrArray
    porosity_eff: ScalarOrArray
    h_mean_eff: ScalarOrArray
    kanda_clamped: BoolOrArray
    domain_bound_flagged: BoolOrArray
    rsl_ratio_flagged: BoolOrArray
    spike_inflation_pct: ScalarOrArray


def combine_height_moments(
    lambda_p_bldg: ScalarOrArray,
    lambda_p_veg_eff: ScalarOrArray,
    h_bldg: ScalarOrArray,
    h_veg: ScalarOrArray,
    h_std_bldg: ScalarOrArray = 0.0,
    h_std_veg: ScalarOrArray = 0.0,
    h_max_bldg: ScalarOrArray | None = None,
    h_max_veg: ScalarOrArray | None = None,
) -> tuple[ScalarOrArray, ScalarOrArray, ScalarOrArray]:
    """Combine building and vegetation height moments by plan-area weights."""
    hb_max_in = h_bldg if h_max_bldg is None else h_max_bldg
    hv_max_in = h_veg if h_max_veg is None else h_max_veg
    is_scalar, (lp_b, lp_ve, hb, hv, sb, sv, hmb, hmv), nan_mask = align_and_broadcast(
        lambda_p_bldg,
        lambda_p_veg_eff,
        h_bldg,
        h_veg,
        h_std_bldg,
        h_std_veg,
        hb_max_in,
        hv_max_in,
    )
    wb_raw = np.maximum(lp_b, 0.0)
    wv_raw = np.maximum(lp_ve, 0.0)
    w_tot = wb_raw + wv_raw

    with np.errstate(divide="ignore", invalid="ignore"):
        wb = np.where(w_tot > 0.0, wb_raw / w_tot, 0.0)
        wv = np.where(w_tot > 0.0, wv_raw / w_tot, 0.0)
        h_eff = wb * hb + wv * hv
        var_eff = wb * (sb**2 + (hb - h_eff) ** 2) + wv * (sv**2 + (hv - h_eff) ** 2)
        h_std_eff = np.sqrt(np.maximum(var_eff, 0.0))
        h_max_eff = np.where(
            wv_raw > 0.0,
            np.where(wb_raw > 0.0, np.maximum(hmb, hmv), hmv),
            np.where(wb_raw > 0.0, hmb, 0.0),
        )

    return (
        restore_scalar_float(np.where(nan_mask, np.nan, h_eff), is_scalar),
        restore_scalar_float(np.where(nan_mask, np.nan, h_std_eff), is_scalar),
        restore_scalar_float(np.where(nan_mask, np.nan, h_max_eff), is_scalar),
    )


def solve_kent(
    lambda_p_bldg: ScalarOrArray,
    lambda_p_veg: ScalarOrArray | Mapping[str, ScalarOrArray],
    lambda_f_bldg: ScalarOrArray,
    lambda_f_veg: ScalarOrArray | Mapping[str, ScalarOrArray],
    h_mean: ScalarOrArray,
    *,
    h_veg: ScalarOrArray | None = None,
    h_std: ScalarOrArray = 0.0,
    h_std_veg: ScalarOrArray | None = None,
    h_max: ScalarOrArray | None = None,
    h_max_veg: ScalarOrArray | None = None,
    h_max_raw: ScalarOrArray | None = None,
    porosity: float | FloatArray | Mapping[str, float] = 0.40,
    porosity_type: PorosityType = "p3d",
    p2d_exponent: float = DRAG_CURVES_KENT_2017B.p2d_gamma_guan2003,
    kent_base: KentBaseMethod = "kanda",
    drag_curve: DragCurveName = "guan2003",
    alpha: float = MACDONALD_STAGGERED.alpha,
    beta: float = MACDONALD_STAGGERED.beta,
    cd_b: float = MACDONALD_STAGGERED.cd_b,
    kappa: float = MACDONALD_STAGGERED.kappa,
    beta_applies_to_veg: bool = False,
    cd_veg_override: ScalarOrArray | None = None,
    kanda_constants: KandaConstants = KANDA_2013,
) -> KentCouplingResult:
    """Solve Kent et al. (2017b) joint solid-building + porous-vegetation roughness."""
    if kent_base not in ("kanda", "macdonald"):
        raise ValueError(
            f"Unknown kent_base '{kent_base}'. Expected 'kanda' or 'macdonald'."
        )

    veg = aggregate_multiclass_vegetation(
        lambda_p_veg=lambda_p_veg,
        lambda_f_veg=lambda_f_veg,
        porosity=porosity,
        porosity_type=porosity_type,
        p2d_exponent=p2d_exponent,
        drag_curve=drag_curve,
        cd_b=cd_b,
        beta=beta,
        beta_applies_to_veg=beta_applies_to_veg,
        cd_veg_override=cd_veg_override,
    )

    is_scalar, (lp_b, lp_ve, lf_b, lf_ve), nan_mask = align_and_broadcast(
        lambda_p_bldg, veg.lambda_p_veg_eff, lambda_f_bldg, veg.lambda_f_veg_eff
    )
    lp_eff_raw = np.maximum(lp_b, 0.0) + np.maximum(lp_ve, 0.0)
    lp_eff_arr = np.where(nan_mask, np.nan, np.clip(lp_eff_raw, 0.0, 1.0))
    lf_eff_arr = np.where(
        nan_mask, np.nan, np.maximum(lf_b, 0.0) + np.maximum(lf_ve, 0.0)
    )

    lp_eff: ScalarOrArray = restore_scalar_float(lp_eff_arr, is_scalar)
    lf_eff: ScalarOrArray = restore_scalar_float(lf_eff_arr, is_scalar)

    if h_veg is not None:
        h_eff, h_std_eff, h_max_eff = combine_height_moments(
            lambda_p_bldg=lambda_p_bldg,
            lambda_p_veg_eff=veg.lambda_p_veg_eff,
            h_bldg=h_mean,
            h_veg=h_veg,
            h_std_bldg=h_std,
            h_std_veg=0.0 if h_std_veg is None else h_std_veg,
            h_max_bldg=h_max,
            h_max_veg=h_max_veg,
        )
    else:
        h_eff = h_mean
        h_std_eff = h_std
        h_max_eff = h_mean if h_max is None else h_max

    lp_overflow = (~nan_mask) & (lp_eff_raw > 1.0)

    if kent_base == "macdonald":
        zd, z0 = solve_macdonald(
            lp_eff, lf_eff, h_eff, alpha=alpha, beta=beta, cd_b=cd_b, kappa=kappa
        )
        out_is_scalar = not isinstance(zd, np.ndarray)
        out_shape: tuple[int, ...] = zd.shape if isinstance(zd, np.ndarray) else ()
        mac_bound = (~nan_mask) & (
            (lp_eff_raw <= 0.0) | (lp_eff_raw >= 1.0) | (lf_eff_arr >= 1.0)
        )
        combined_bound = align_bool_masks(
            veg.domain_bound_flagged,
            lp_overflow,
            mac_bound,
            target_shape=out_shape,
        )
        return KentCouplingResult(
            zd=zd,
            z0=z0,
            lambda_p_eff=lp_eff,
            lambda_f_eff=lf_eff,
            cd_veg=veg.cd_veg_eff,
            porosity_eff=veg.porosity_eff,
            h_mean_eff=h_eff,
            kanda_clamped=restore_scalar_bool(
                np.zeros(out_shape, dtype=np.bool_), out_is_scalar
            ),
            domain_bound_flagged=restore_scalar_bool(combined_bound, out_is_scalar),
            rsl_ratio_flagged=restore_scalar_bool(
                np.zeros(out_shape, dtype=np.bool_), out_is_scalar
            ),
            spike_inflation_pct=restore_scalar_float(
                np.zeros(out_shape, dtype=np.float64), out_is_scalar
            ),
        )

    zd, z0, kdiag = solve_kanda(
        lp_eff,
        lf_eff,
        h_eff,
        h_std_eff,
        h_max_eff,
        h_max_raw=h_max_raw,
        alpha=alpha,
        beta=beta,
        cd_b=cd_b,
        kappa=kappa,
        constants=kanda_constants,
    )
    out_is_scalar = not isinstance(zd, np.ndarray)
    out_shape = zd.shape if isinstance(zd, np.ndarray) else ()
    combined_bound = align_bool_masks(
        veg.domain_bound_flagged,
        lp_overflow,
        kdiag.domain_bound_flagged,
        target_shape=out_shape,
    )
    return KentCouplingResult(
        zd=zd,
        z0=z0,
        lambda_p_eff=lp_eff,
        lambda_f_eff=lf_eff,
        cd_veg=veg.cd_veg_eff,
        porosity_eff=veg.porosity_eff,
        h_mean_eff=h_eff,
        kanda_clamped=kdiag.kanda_clamped,
        domain_bound_flagged=restore_scalar_bool(combined_bound, out_is_scalar),
        rsl_ratio_flagged=kdiag.rsl_ratio_flagged,
        spike_inflation_pct=kdiag.spike_inflation_pct,
    )
