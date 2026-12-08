"""Nodata-safe normalized Gaussian-smoothed windward gradient projection."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter

from canopyaero.geometry.overlap import OverlapArrays
from canopyaero.geometry.ray_sweep import DirectionalAccumulator


def normalized_gaussian_smooth(
    heights: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    sigma: float = 1.0,
    *,
    weight_eps: float = 1e-6,
) -> npt.NDArray[np.float64]:
    """Smooth 2D height grid via normalized convolution without NaN bleeding."""
    v_f = valid_mask.astype(np.float64)
    h_fill = np.where(valid_mask, heights.astype(np.float64), 0.0)
    num = gaussian_filter(h_fill, sigma=sigma, mode="nearest", truncate=4.0)
    den = gaussian_filter(v_f, sigma=sigma, mode="nearest", truncate=4.0)
    safe_den = np.where(den > weight_eps, den, 1.0)
    return np.where(den > weight_eps, num / safe_den, np.nan)


def _windward_slope_core(
    heights: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    row_slice: slice,
    col_slice: slice,
    dx: float,
    dy: float,
    sin_th: npt.NDArray[np.float64],
    cos_th: npt.NDArray[np.float64],
    sigma: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute core spatial derivatives (dh_dx, dh_dy) from smoothed heights."""
    _ = (sin_th, cos_th)
    h_smooth = normalized_gaussian_smooth(heights, valid_mask, sigma=sigma)
    g_row, g_col = np.gradient(h_smooth)
    dh_dx = np.asarray(g_col, dtype=np.float64)[row_slice, col_slice] / dx
    dh_dy = -np.asarray(g_row, dtype=np.float64)[row_slice, col_slice] / dy
    return dh_dx, dh_dy


def _sum_windward_from_grad(
    dh_dx: npt.NDArray[np.float64],
    dh_dy: npt.NDArray[np.float64],
    core_mask: npt.NDArray[np.bool_],
    core_weights: npt.NDArray[np.float64],
    dx: float,
    dy: float,
    sin_th: npt.NDArray[np.float64],
    cos_th: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Sum positive windward slope * weights * pixel_area per azimuth."""
    n_az = sin_th.shape[0]
    af_tile = np.zeros(n_az, dtype=np.float64)
    pixel_area = dx * dy
    finite_grad = core_mask & np.isfinite(dh_dx) & np.isfinite(dh_dy)
    if not np.any(finite_grad):
        return af_tile
    gx = dh_dx[finite_grad]
    gy = dh_dy[finite_grad]
    cw = core_weights[finite_grad]
    for ia in range(n_az):
        proj = -(gx * sin_th[ia] + gy * cos_th[ia])
        af_tile[ia] = float(np.sum(np.where(proj > 0.0, proj * cw, 0.0))) * pixel_area
    return af_tile


def accumulate_gradient_tile(
    overlap: OverlapArrays,
    valid_mask: npt.NDArray[np.bool_],
    mask: npt.NDArray[np.bool_],
    weights: npt.NDArray[np.float32] | None,
    row_slice: slice,
    col_slice: slice,
    dx: float,
    dy: float,
    accumulator: DirectionalAccumulator,
    region_idx: int,
    *,
    gradient_sigma: float = 1.0,
) -> None:
    """Accumulate integrated windward gradient frontal area for one TileWindow."""
    ny, nx = overlap.h_bldg_top.shape
    if ny < 2 or nx < 2:
        return

    core_mask = mask[row_slice, col_slice]
    if not np.any(core_mask):
        return

    core_weights = (
        np.ones(core_mask.shape, dtype=np.float64)
        if weights is None
        else weights[row_slice, col_slice].astype(np.float64)
    )
    th = np.deg2rad(accumulator.azimuths)
    sin_th = np.sin(th)
    cos_th = np.cos(th)

    if np.any(overlap.bldg_plan_mask):
        gx_b, gy_b = _windward_slope_core(
            overlap.h_bldg_top,
            valid_mask,
            row_slice,
            col_slice,
            dx,
            dy,
            sin_th,
            cos_th,
            gradient_sigma,
        )
        accumulator.af_bldg[region_idx] += _sum_windward_from_grad(
            gx_b, gy_b, core_mask, core_weights, dx, dy, sin_th, cos_th
        )

    if np.any(overlap.veg_raw_mask):
        if overlap.has_overhang:
            gx_e, gy_e = _windward_slope_core(
                overlap.h_envelope,
                valid_mask,
                row_slice,
                col_slice,
                dx,
                dy,
                sin_th,
                cos_th,
                gradient_sigma,
            )
            h_veg_ex = (overlap.h_envelope - overlap.h_bldg_top).astype(np.float32)
            gx_v, gy_v = _windward_slope_core(
                h_veg_ex,
                valid_mask,
                row_slice,
                col_slice,
                dx,
                dy,
                sin_th,
                cos_th,
                gradient_sigma,
            )
            n_az = sin_th.shape[0]
            pixel_area = dx * dy
            finite_both = (
                core_mask
                & np.isfinite(gx_e)
                & np.isfinite(gy_e)
                & np.isfinite(gx_v)
                & np.isfinite(gy_v)
            )
            if np.any(finite_both):
                gxe, gye = gx_e[finite_both], gy_e[finite_both]
                gxv, gyv = gx_v[finite_both], gy_v[finite_both]
                cw = core_weights[finite_both]
                for ia in range(n_az):
                    pe = np.maximum(0.0, -(gxe * sin_th[ia] + gye * cos_th[ia]))
                    pv = np.maximum(0.0, -(gxv * sin_th[ia] + gyv * cos_th[ia]))
                    p_veg = np.minimum(pv, pe)
                    accumulator.af_veg[region_idx, ia] += (
                        float(np.sum(p_veg * cw)) * pixel_area
                    )
        else:
            gx_v, gy_v = _windward_slope_core(
                overlap.h_veg_top,
                valid_mask,
                row_slice,
                col_slice,
                dx,
                dy,
                sin_th,
                cos_th,
                gradient_sigma,
            )
            accumulator.af_veg[region_idx] += _sum_windward_from_grad(
                gx_v, gy_v, core_mask, core_weights, dx, dy, sin_th, cos_th
            )
    _ = math.pi
