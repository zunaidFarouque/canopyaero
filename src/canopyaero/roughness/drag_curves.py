"""Porous vegetation drag formulations and multi-class porosity mapping."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from canopyaero.io_validate.exceptions import DomainBoundWarning
from canopyaero.roughness.constants import (
    DRAG_CURVES_KENT_2017B,
    BoolOrArray,
    DragCurveConstants,
    FloatArray,
    ScalarOrArray,
    align_and_broadcast,
    restore_scalar_bool,
    restore_scalar_float,
)

DragCurveName = Literal["guan2000", "guan2003"]
PorosityType = Literal["p3d", "p2d"]


@dataclass(frozen=True, slots=True)
class VegetationDragSummary:
    """Aggregated effective porous-vegetation terms for Kent et al. (2017b)."""

    lambda_p_veg_eff: ScalarOrArray
    lambda_f_veg_eff: ScalarOrArray
    porosity_eff: ScalarOrArray
    cd_veg_eff: ScalarOrArray
    domain_bound_flagged: BoolOrArray


def convert_p2d_to_p3d(
    p2d: ScalarOrArray,
    gamma: float = DRAG_CURVES_KENT_2017B.p2d_gamma_guan2003,
) -> ScalarOrArray:
    """Convert 2D optical porosity to 3D aerodynamic porosity: P3D = P2D^gamma.

    Default gamma=0.40 follows Guan et al. (2003); alternative gamma=0.36 follows
    Grant & Nickling (1998). Clamps finite P2D to [0, 1] and preserves NaN.
    """
    if gamma <= 0.0:
        raise ValueError(
            f"Porosity conversion exponent gamma must be positive; got {gamma}."
        )
    is_scalar, (arr,), nan_mask = align_and_broadcast(p2d)
    if np.any((~nan_mask) & ((arr < 0.0) | (arr > 1.0))):
        warnings.warn(
            "Input P2D porosity outside [0, 1] was clamped prior to P2D->P3D.",
            DomainBoundWarning,
            stacklevel=2,
        )
    clipped = np.clip(arr, 0.0, 1.0)
    with np.errstate(invalid="ignore"):
        out = np.power(clipped, gamma)
    out = np.where(nan_mask, np.nan, out)
    return restore_scalar_float(out, is_scalar)


def compute_cdv(
    p3d: ScalarOrArray,
    drag_curve: DragCurveName = "guan2003",
    constants: DragCurveConstants = DRAG_CURVES_KENT_2017B,
) -> ScalarOrArray:
    """Compute porous vegetation drag coefficient C_Dv(P3D)."""
    if drag_curve not in ("guan2000", "guan2003"):
        raise ValueError(
            f"Unknown drag_curve '{drag_curve}'. Expected 'guan2000' or 'guan2003'."
        )

    is_scalar, (arr,), nan_mask = align_and_broadcast(p3d)
    out_of_range = (~nan_mask) & ((arr < 0.0) | (arr > 1.0))
    if np.any(out_of_range):
        warnings.warn(
            "Input P3D porosity outside [0, 1] was clamped.",
            DomainBoundWarning,
            stacklevel=2,
        )
    p = np.clip(arr, 0.0, 1.0)

    if drag_curve == "guan2003":
        with np.errstate(invalid="ignore"):
            cdv = constants.guan2003_scale * (
                1.0 - np.power(p, constants.guan2003_exponent)
            )
    else:
        if np.any((~nan_mask) & (p > constants.guan2000_valid_max_p3d)):
            warnings.warn(
                f"drag_curve='guan2000' evaluated at P3D > "
                f"{constants.guan2000_valid_max_p3d}, outside [0, 0.85].",
                DomainBoundWarning,
                stacklevel=2,
            )
        cdv = (
            constants.guan2000_c2 * (p**2)
            + constants.guan2000_c1 * p
            + constants.guan2000_c0
        )

    cdv = np.where(nan_mask, np.nan, np.maximum(cdv, 0.0))
    return restore_scalar_float(cdv, is_scalar)


def aggregate_multiclass_vegetation(
    lambda_p_veg: ScalarOrArray | Mapping[str, ScalarOrArray],
    lambda_f_veg: ScalarOrArray | Mapping[str, ScalarOrArray],
    porosity: float | FloatArray | Mapping[str, float],
    *,
    porosity_type: PorosityType = "p3d",
    p2d_exponent: float = DRAG_CURVES_KENT_2017B.p2d_gamma_guan2003,
    drag_curve: DragCurveName = "guan2003",
    cd_b: float = DRAG_CURVES_KENT_2017B.cd_b_default,
    beta: float = 1.0,
    beta_applies_to_veg: bool = False,
    cd_veg_override: ScalarOrArray | None = None,
) -> VegetationDragSummary:
    """Resolve scalar or multi-class vegetation porosity and drag contributions."""
    denom_cd = cd_b if beta_applies_to_veg else (beta * cd_b)
    if denom_cd <= 0.0:
        raise ValueError(
            f"Effective building drag denominator must be positive; got {denom_cd}."
        )

    if isinstance(porosity, Mapping):
        if not isinstance(lambda_p_veg, Mapping) or not isinstance(
            lambda_f_veg, Mapping
        ):
            raise TypeError(
                "When porosity is a class mapping dict[str, float], lambda_p_veg and "
                "lambda_f_veg must also be class mappings with matching keys."
            )
        classes = sorted(set(lambda_p_veg.keys()) | set(lambda_f_veg.keys()))
        missing = [c for c in classes if c not in porosity]
        if missing:
            raise KeyError(f"Porosity mapping missing vegetation classes: {missing}.")
        lp_list: list[ScalarOrArray] = [lambda_p_veg.get(c, 0.0) for c in classes]
        lf_list: list[ScalarOrArray] = [lambda_f_veg.get(c, 0.0) for c in classes]
        is_scalar, aligned_all, nan_mask = align_and_broadcast(*lp_list, *lf_list)
        n = len(classes)
        lp_arrs = aligned_all[:n]
        lf_arrs = aligned_all[n:]
        shape = lp_arrs[0].shape

        lp_veg_tot = np.zeros(shape, dtype=np.float64)
        lp_veg_eff = np.zeros(shape, dtype=np.float64)
        lf_veg_tot = np.zeros(shape, dtype=np.float64)
        lf_veg_eff = np.zeros(shape, dtype=np.float64)
        p3d_weighted = np.zeros(shape, dtype=np.float64)
        cdv_weighted = np.zeros(shape, dtype=np.float64)
        flagged = np.zeros(shape, dtype=np.bool_)

        for cls, lp_k, lf_k in zip(classes, lp_arrs, lf_arrs, strict=True):
            p_raw = float(porosity[cls])
            p3d_k = (
                float(np.asarray(convert_p2d_to_p3d(p_raw, gamma=p2d_exponent)).item())
                if porosity_type == "p2d"
                else p_raw
            )
            p3d_k_clamped = float(np.clip(p3d_k, 0.0, 1.0))
            if (
                drag_curve == "guan2000"
                and p3d_k_clamped > DRAG_CURVES_KENT_2017B.guan2000_valid_max_p3d
            ):
                flagged = np.logical_or(
                    flagged, (~nan_mask) & ((lp_k > 0.0) | (lf_k > 0.0))
                )
            cdv_k = float(
                np.asarray(compute_cdv(p3d_k_clamped, drag_curve=drag_curve)).item()
            )
            lp_k_pos = np.maximum(lp_k, 0.0)
            lf_k_pos = np.maximum(lf_k, 0.0)
            lp_veg_tot += lp_k_pos
            lp_veg_eff += (1.0 - p3d_k_clamped) * lp_k_pos
            lf_veg_tot += lf_k_pos
            lf_veg_eff += (cdv_k / denom_cd) * lf_k_pos
            p3d_weighted += p3d_k_clamped * lp_k_pos
            cdv_weighted += cdv_k * lf_k_pos

        with np.errstate(divide="ignore", invalid="ignore"):
            p3d_eff = np.where(lp_veg_tot > 0.0, p3d_weighted / lp_veg_tot, 0.0)
            cdv_eff = np.where(lf_veg_tot > 0.0, cdv_weighted / lf_veg_tot, 0.0)

        return VegetationDragSummary(
            lambda_p_veg_eff=restore_scalar_float(
                np.where(nan_mask, np.nan, lp_veg_eff), is_scalar
            ),
            lambda_f_veg_eff=restore_scalar_float(
                np.where(nan_mask, np.nan, lf_veg_eff), is_scalar
            ),
            porosity_eff=restore_scalar_float(
                np.where(nan_mask, np.nan, p3d_eff), is_scalar
            ),
            cd_veg_eff=restore_scalar_float(
                np.where(nan_mask, np.nan, cdv_eff), is_scalar
            ),
            domain_bound_flagged=restore_scalar_bool(flagged, is_scalar),
        )

    if isinstance(lambda_p_veg, Mapping) or isinstance(lambda_f_veg, Mapping):
        raise TypeError(
            "Class-mapped lambda_p_veg / lambda_f_veg requires a dict porosity mapping."
        )

    p3d_val: ScalarOrArray = (
        convert_p2d_to_p3d(porosity, gamma=p2d_exponent)
        if porosity_type == "p2d"
        else porosity
    )
    cdv_val: ScalarOrArray = (
        cd_veg_override
        if cd_veg_override is not None
        else compute_cdv(p3d_val, drag_curve=drag_curve)
    )

    is_scalar, (lp_v, lf_v, p3d_arr, cdv_arr), nan_mask = align_and_broadcast(
        lambda_p_veg, lambda_f_veg, p3d_val, cdv_val
    )
    p3d_c = np.clip(p3d_arr, 0.0, 1.0)
    lp_v_eff = (1.0 - p3d_c) * np.maximum(lp_v, 0.0)
    lf_v_eff = (np.maximum(cdv_arr, 0.0) / denom_cd) * np.maximum(lf_v, 0.0)
    flagged_arr = (~nan_mask) & (
        (p3d_arr < 0.0)
        | (p3d_arr > 1.0)
        | (
            (drag_curve == "guan2000")
            & (p3d_c > DRAG_CURVES_KENT_2017B.guan2000_valid_max_p3d)
        )
    )

    return VegetationDragSummary(
        lambda_p_veg_eff=restore_scalar_float(
            np.where(nan_mask, np.nan, lp_v_eff), is_scalar
        ),
        lambda_f_veg_eff=restore_scalar_float(
            np.where(nan_mask, np.nan, lf_v_eff), is_scalar
        ),
        porosity_eff=restore_scalar_float(np.where(nan_mask, np.nan, p3d_c), is_scalar),
        cd_veg_eff=restore_scalar_float(
            np.where(nan_mask, np.nan, np.maximum(cdv_arr, 0.0)), is_scalar
        ),
        domain_bound_flagged=restore_scalar_bool(flagged_arr, is_scalar),
    )
