"""Module 2: Pure NumPy/SciPy aerodynamic roughness solvers and diagnostics."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from canopyaero.io_validate.exceptions import RoughnessSublayerWarning
from canopyaero.roughness.constants import (
    DRAG_CURVES_KENT_2017B,
    KANDA_2013,
    MACDONALD_SQUARE,
    MACDONALD_STAGGERED,
    MILLWARD_HOPKINS_2011,
    RAUPACH_1994,
    RSL_HEIGHT_MULTIPLIER,
    BoolOrArray,
    DragCurveConstants,
    FloatArray,
    KandaConstants,
    MacdonaldConstants,
    MillwardHopkinsConstants,
    RaupachConstants,
    ScalarOrArray,
    align_and_broadcast,
    align_bool_masks,
    restore_scalar_bool,
    restore_scalar_float,
)
from canopyaero.roughness.drag_curves import (
    DragCurveName,
    PorosityType,
    VegetationDragSummary,
    aggregate_multiclass_vegetation,
    compute_cdv,
    convert_p2d_to_p3d,
)
from canopyaero.roughness.kanda import KandaDiagnostics, solve_kanda
from canopyaero.roughness.kent import (
    KentBaseMethod,
    KentCouplingResult,
    combine_height_moments,
    solve_kent,
)
from canopyaero.roughness.macdonald import solve_macdonald
from canopyaero.roughness.millward_hopkins import solve_millward_hopkins
from canopyaero.roughness.raupach import solve_raupach

RoughnessMethod = Literal["kent", "kanda", "macdonald", "raupach", "millward_hopkins"]


@dataclass(frozen=True, slots=True)
class RoughnessResult:
    """Unified aerodynamic roughness output and QA diagnostic container."""

    zd: ScalarOrArray
    z0: ScalarOrArray
    rsl_warning: BoolOrArray
    kanda_clamped: BoolOrArray
    domain_bound_flagged: BoolOrArray
    zero_element_flag: BoolOrArray
    spike_inflation_pct: ScalarOrArray
    lambda_p_eff: ScalarOrArray | None = None
    lambda_f_eff: ScalarOrArray | None = None
    cd_veg: ScalarOrArray | None = None
    porosity_eff: ScalarOrArray | None = None
    h_mean_eff: ScalarOrArray | None = None


def solve_roughness(
    lambda_p: ScalarOrArray,
    lambda_f: ScalarOrArray,
    h_mean: ScalarOrArray,
    *,
    method: RoughnessMethod = "kent",
    h_std: ScalarOrArray = 0.0,
    h_max: ScalarOrArray | None = None,
    h_max_raw: ScalarOrArray | None = None,
    lambda_p_veg: ScalarOrArray | Mapping[str, ScalarOrArray] = 0.0,
    lambda_f_veg: ScalarOrArray | Mapping[str, ScalarOrArray] = 0.0,
    h_veg: ScalarOrArray | None = None,
    h_std_veg: ScalarOrArray | None = None,
    h_max_veg: ScalarOrArray | None = None,
    kent_base: KentBaseMethod = "kanda",
    drag_curve: DragCurveName = "guan2003",
    porosity: float | FloatArray | Mapping[str, float] = 0.40,
    porosity_type: PorosityType = "p3d",
    p2d_exponent: float = DRAG_CURVES_KENT_2017B.p2d_gamma_guan2003,
    alpha: float = MACDONALD_STAGGERED.alpha,
    beta: float = MACDONALD_STAGGERED.beta,
    cd_b: float = MACDONALD_STAGGERED.cd_b,
    kappa: float = MACDONALD_STAGGERED.kappa,
    reference_height: ScalarOrArray | None = None,
) -> RoughnessResult:
    """Unified dispatcher for all five Module 2 morphometric roughness solvers."""
    if method not in ("kent", "kanda", "macdonald", "raupach", "millward_hopkins"):
        raise ValueError(f"Unknown roughness method '{method}'.")

    zd: ScalarOrArray
    z0: ScalarOrArray
    kanda_clamped: BoolOrArray
    domain_flagged: BoolOrArray
    rsl_ratio_flag: BoolOrArray
    spike_pct: ScalarOrArray
    lp_diag: ScalarOrArray
    lf_diag: ScalarOrArray
    h_diag: ScalarOrArray
    lp_eff: ScalarOrArray | None = None
    lf_eff: ScalarOrArray | None = None
    cd_veg_out: ScalarOrArray | None = None
    p3d_out: ScalarOrArray | None = None
    h_eff_out: ScalarOrArray | None = None

    if method == "kent":
        kres = solve_kent(
            lambda_p_bldg=lambda_p,
            lambda_p_veg=lambda_p_veg,
            lambda_f_bldg=lambda_f,
            lambda_f_veg=lambda_f_veg,
            h_mean=h_mean,
            h_veg=h_veg,
            h_std=h_std,
            h_std_veg=h_std_veg,
            h_max=h_max,
            h_max_veg=h_max_veg,
            h_max_raw=h_max_raw,
            porosity=porosity,
            porosity_type=porosity_type,
            p2d_exponent=p2d_exponent,
            kent_base=kent_base,
            drag_curve=drag_curve,
            alpha=alpha,
            beta=beta,
            cd_b=cd_b,
            kappa=kappa,
        )
        zd, z0 = kres.zd, kres.z0
        lp_eff, lf_eff = kres.lambda_p_eff, kres.lambda_f_eff
        cd_veg_out, p3d_out, h_eff_out = (
            kres.cd_veg,
            kres.porosity_eff,
            kres.h_mean_eff,
        )
        kanda_clamped = kres.kanda_clamped
        domain_flagged = kres.domain_bound_flagged
        rsl_ratio_flag = kres.rsl_ratio_flagged
        spike_pct = kres.spike_inflation_pct
        lp_diag, lf_diag, h_diag = (
            kres.lambda_p_eff,
            kres.lambda_f_eff,
            kres.h_mean_eff,
        )
    elif method == "kanda":
        hmax_val = h_mean if h_max is None else h_max
        zd, z0, kdiag = solve_kanda(
            lambda_p,
            lambda_f,
            h_mean,
            h_std,
            hmax_val,
            h_max_raw=h_max_raw,
            alpha=alpha,
            beta=beta,
            cd_b=cd_b,
            kappa=kappa,
        )
        kanda_clamped = kdiag.kanda_clamped
        domain_flagged = kdiag.domain_bound_flagged
        rsl_ratio_flag = kdiag.rsl_ratio_flagged
        spike_pct = kdiag.spike_inflation_pct
        lp_diag, lf_diag, h_diag = lambda_p, lambda_f, h_mean
    elif method == "macdonald":
        zd, z0 = solve_macdonald(
            lambda_p,
            lambda_f,
            h_mean,
            alpha=alpha,
            beta=beta,
            cd_b=cd_b,
            kappa=kappa,
        )
        lp_diag, lf_diag, h_diag = lambda_p, lambda_f, h_mean
        is_sc, (lp_b, lf_b, _), nm = align_and_broadcast(lp_diag, lf_diag, h_diag)
        kanda_clamped = restore_scalar_bool(np.zeros(lp_b.shape, dtype=np.bool_), is_sc)
        domain_flagged = restore_scalar_bool(
            (~nm) & ((lp_b <= 0.0) | (lp_b >= 1.0) | (lf_b >= 1.0)), is_sc
        )
        rsl_ratio_flag = np.zeros(lp_b.shape, dtype=np.bool_)
        spike_pct = restore_scalar_float(np.where(nm, np.nan, 0.0), is_sc)
    elif method == "raupach":
        zd, z0 = solve_raupach(lambda_f, h_mean, kappa=kappa)
        lp_diag, lf_diag, h_diag = lambda_p, lambda_f, h_mean
        is_sc, (_, lf_b, _), nm = align_and_broadcast(lp_diag, lf_diag, h_diag)
        kanda_clamped = restore_scalar_bool(np.zeros(lf_b.shape, dtype=np.bool_), is_sc)
        domain_flagged = restore_scalar_bool(
            (~nm) & ((lf_b <= 0.0) | (lf_b >= 1.0)), is_sc
        )
        rsl_ratio_flag = np.zeros(lf_b.shape, dtype=np.bool_)
        spike_pct = restore_scalar_float(np.where(nm, np.nan, 0.0), is_sc)
    else:  # millward_hopkins
        zd, z0 = solve_millward_hopkins(
            lambda_p, lambda_f, h_mean, h_std, cd_b=cd_b, kappa=kappa
        )
        lp_diag, lf_diag, h_diag = lambda_p, lambda_f, h_mean
        is_sc, (lp_b, lf_b, _), nm = align_and_broadcast(lp_diag, lf_diag, h_diag)
        kanda_clamped = restore_scalar_bool(np.zeros(lp_b.shape, dtype=np.bool_), is_sc)
        domain_flagged = restore_scalar_bool(
            (~nm) & ((lp_b <= 0.0) | (lp_b >= 1.0) | (lf_b >= 1.0)), is_sc
        )
        rsl_ratio_flag = np.zeros(lp_b.shape, dtype=np.bool_)
        spike_pct = restore_scalar_float(np.where(nm, np.nan, 0.0), is_sc)

    is_scalar, (zd_a, lp_a, lf_a, h_a), nan_mask = align_and_broadcast(
        zd, lp_diag, lf_diag, h_diag
    )
    if method == "raupach":
        zero_elem_arr = (~nan_mask) & ((h_a <= 0.0) | (lf_a <= 0.0))
    else:
        zero_elem_arr = (~nan_mask) & ((h_a <= 0.0) | (lp_a <= 0.0))

    ultra_low_fai = (~nan_mask) & (h_a > 0.0) & (lf_a < 0.05) & (lp_a > 0.15)
    rsl_ref = np.zeros(zd_a.shape, dtype=np.bool_)
    if reference_height is not None:
        _, (zref_a, h_ref_a, zd_ref_a), ref_nan = align_and_broadcast(
            reference_height, h_a, zd_a
        )
        rsl_ref = (~ref_nan) & (
            (zref_a <= RSL_HEIGHT_MULTIPLIER * h_ref_a) | (zref_a <= zd_ref_a)
        )

    rsl_combined = align_bool_masks(
        rsl_ratio_flag,
        ultra_low_fai,
        rsl_ref,
        target_shape=zd_a.shape,
    )
    if np.any(rsl_ref | ultra_low_fai):
        warnings.warn(
            "Roughness Sublayer (RSL) condition triggered "
            "(reference_height <= 2.5*H or <= zd, "
            "or ultra-low lambda_f < 0.05 with lambda_p > 0.15).",
            RoughnessSublayerWarning,
            stacklevel=2,
        )

    return RoughnessResult(
        zd=zd,
        z0=z0,
        rsl_warning=restore_scalar_bool(rsl_combined, is_scalar),
        kanda_clamped=kanda_clamped,
        domain_bound_flagged=domain_flagged,
        zero_element_flag=restore_scalar_bool(zero_elem_arr, is_scalar),
        spike_inflation_pct=spike_pct,
        lambda_p_eff=lp_eff,
        lambda_f_eff=lf_eff,
        cd_veg=cd_veg_out,
        porosity_eff=p3d_out,
        h_mean_eff=h_eff_out,
    )


__all__ = [
    "DRAG_CURVES_KENT_2017B",
    "KANDA_2013",
    "MACDONALD_SQUARE",
    "MACDONALD_STAGGERED",
    "MILLWARD_HOPKINS_2011",
    "RAUPACH_1994",
    "DragCurveConstants",
    "KandaConstants",
    "KandaDiagnostics",
    "KentCouplingResult",
    "MacdonaldConstants",
    "MillwardHopkinsConstants",
    "RaupachConstants",
    "RoughnessResult",
    "VegetationDragSummary",
    "aggregate_multiclass_vegetation",
    "combine_height_moments",
    "compute_cdv",
    "convert_p2d_to_p3d",
    "solve_kanda",
    "solve_kent",
    "solve_macdonald",
    "solve_millward_hopkins",
    "solve_raupach",
    "solve_roughness",
]
