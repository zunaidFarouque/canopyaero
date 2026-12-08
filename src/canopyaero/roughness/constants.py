"""Authoritative frozen physical constants, solver presets, and alignment helpers.

All constants are verified directly against primary peer-reviewed boundary-layer
meteorology literature (zero UMEP code reference).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]
ScalarOrArray: TypeAlias = float | FloatArray
BoolOrArray: TypeAlias = bool | BoolArray

VON_KARMAN_KAPPA: Final[float] = 0.40
DEFAULT_CD_BUILDING: Final[float] = 1.2
KANDA_EMPIRICAL_LP_CEILING: Final[float] = 0.60
GUAN2000_MAX_VALID_P3D: Final[float] = 0.85
SPIKE_INFLATION_WARN_THRESHOLD_PCT: Final[float] = 5.0
RSL_HEIGHT_MULTIPLIER: Final[float] = 2.5


@dataclass(frozen=True, slots=True)
class MacdonaldConstants:
    """Frozen parameters for Macdonald et al. (1998), Atmos. Environ. 32:1857-1864."""

    alpha: float = 4.43
    beta: float = 1.0
    cd_b: float = 1.2
    kappa: float = 0.40


MACDONALD_STAGGERED: Final[MacdonaldConstants] = MacdonaldConstants(
    alpha=4.43, beta=1.0, cd_b=1.2, kappa=0.40
)
MACDONALD_SQUARE: Final[MacdonaldConstants] = MacdonaldConstants(
    alpha=3.59, beta=0.55, cd_b=1.2, kappa=0.40
)


@dataclass(frozen=True, slots=True)
class RaupachConstants:
    """Frozen parameters for Raupach (1994), Bound.-Layer Meteorol. 71:211-216."""

    cd1: float = 7.5
    cs: float = 0.003
    cr: float = 0.3
    ustar_max: float = 0.3
    psi_h: float = 0.193  # ln(cw) - 1 + 1/cw for cw = 2.0 (0.193147...)
    cw: float = 2.0
    kappa: float = 0.40


RAUPACH_1994: Final[RaupachConstants] = RaupachConstants()


@dataclass(frozen=True, slots=True)
class MillwardHopkinsConstants:
    """Frozen parameters for Millward-Hopkins et al. (2011), BLM 141:443-465."""

    lp_threshold: float = 0.19
    exp_coeff: float = 19.2
    num_c1: float = 117.0
    num_c3: float = 187.2
    num_ce: float = -6.1
    den_c0: float = 1.0
    den_c1: float = 114.0
    den_c3: float = 187.0
    zd_log_slope: float = 0.2375
    zd_log_intercept: float = 1.1738
    z0_exp_coeff: float = 0.8867
    z0_pow_exp_coeff: float = 2.3271
    cd_b: float = 1.2
    kappa: float = 0.40


MILLWARD_HOPKINS_2011: Final[MillwardHopkinsConstants] = MillwardHopkinsConstants()


@dataclass(frozen=True, slots=True)
class KandaConstants:
    """Authoritative Kanda et al. (2013) BLM 148:357-377 constants.

    Corrects the printed sign-drop errata on c0 and c1 in Kent et al. (2017b).
    """

    a0: float = 1.29
    b0: float = 0.36
    c0: float = -0.17
    a1: float = 0.71
    b1: float = 20.21
    c1: float = -0.77


KANDA_2013: Final[KandaConstants] = KandaConstants()


@dataclass(frozen=True, slots=True)
class DragCurveConstants:
    """Frozen porous vegetation drag & porosity conversion parameters (Kent 2017b)."""

    p2d_gamma_guan2003: float = 0.40
    p2d_gamma_grant_nickling1998: float = 0.36
    guan2003_scale: float = 1.08
    guan2003_exponent: float = 1.8
    guan2000_c2: float = -1.251
    guan2000_c1: float = 0.489
    guan2000_c0: float = 0.803
    guan2000_valid_max_p3d: float = 0.85
    cd_b_default: float = 1.2


DRAG_CURVES_KENT_2017B: Final[DragCurveConstants] = DragCurveConstants()


def align_and_broadcast(
    *inputs: ScalarOrArray,
) -> tuple[bool, tuple[FloatArray, ...], BoolArray]:
    """Promote 1D (region,) to (region, 1) against 2D (region, azimuth)."""
    raw_arrays: list[FloatArray] = [np.asarray(x, dtype=np.float64) for x in inputs]
    ndims = [arr.ndim for arr in raw_arrays]
    max_ndim = max(ndims)
    if max_ndim > 2:
        raise ValueError(
            f"Roughness solvers accept at most 2D arrays; got ndim={max_ndim}."
        )

    is_scalar = all(d == 0 for d in ndims)
    if max_ndim == 2:
        shapes_2d = {arr.shape for arr in raw_arrays if arr.ndim == 2}
        row_counts = {s[0] for s in shapes_2d if s[0] != 1}
        if len(row_counts) > 1:
            raise ValueError(
                f"Incompatible 2D region axis sizes: {sorted(row_counts)}."
            )
        target_rows = next(iter(row_counts)) if row_counts else 1
        aligned: list[FloatArray] = []
        for arr in raw_arrays:
            if arr.ndim == 1:
                if arr.shape[0] == target_rows or arr.shape[0] == 1:
                    aligned.append(arr[:, np.newaxis])
                else:
                    raise ValueError(
                        f"Cannot align 1D array of shape {arr.shape} "
                        f"with 2D region axis {target_rows}."
                    )
            else:
                aligned.append(arr)
        bcast = tuple(
            np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(*aligned)
        )
    else:
        bcast = tuple(
            np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(*raw_arrays)
        )

    nan_mask: BoolArray = np.zeros(bcast[0].shape, dtype=np.bool_)
    for arr in bcast:
        nan_mask = np.logical_or(nan_mask, np.isnan(arr))
    return is_scalar, bcast, nan_mask


def align_bool_masks(
    *masks: BoolOrArray,
    target_shape: tuple[int, ...],
) -> BoolArray:
    """Safely OR-combine scalar, 1D (R,), and 2D (R, A) boolean masks."""
    out: BoolArray = np.zeros(target_shape, dtype=np.bool_)
    for mask in masks:
        arr = np.asarray(mask, dtype=np.bool_)
        if len(target_shape) == 2 and arr.ndim == 1:
            arr = arr[:, np.newaxis]
        out |= np.broadcast_to(arr, target_shape)
    return out


def restore_scalar_float(val: FloatArray, is_scalar: bool) -> ScalarOrArray:
    """Return Python float when all inputs were scalar, else float64 ndarray."""
    return float(val.item()) if is_scalar else val


def restore_scalar_bool(val: BoolArray, is_scalar: bool) -> BoolOrArray:
    """Return Python bool when all inputs were scalar, else bool ndarray."""
    return bool(val.item()) if is_scalar else val
