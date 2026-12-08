"""Out-of-core rasterio Window halo-buffered float32 tile streaming and masking."""

from __future__ import annotations

import math
import warnings
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import rasterio
from affine import Affine
from rasterio.enums import MaskFlags
from rasterio.features import geometry_mask
from rasterio.windows import Window
from shapely.geometry import box

from canopyaero.io_validate.crs_datum import (
    ValidatedGrid,
    build_valid_mask,
    validate_height_datum,
)
from canopyaero.io_validate.exceptions import (
    CanopyAeroError,
    CanopyAeroWarning,
    HeightDatumError,
)
from canopyaero.io_validate.inputs import NormalizedZones, RasterHandle, RegionID

DEFAULT_TILE_SIZE: int = 2048
DEFAULT_HALO_PIXELS: int = 16
GDAL_CACHEMAX_MIB: int = 256
GDAL_CACHEMAX_BYTES: int = GDAL_CACHEMAX_MIB * 1024 * 1024  # 268_435_456 bytes
BOUNDS_SNAP_EPS: float = 1e-9


@dataclass(frozen=True)
class HaloSpec:
    """Exact halo buffer padding widths (in pixels) around a north-up tile core."""

    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


@dataclass(frozen=True)
class TileWindow:
    """Self-contained north-up float32 tile payload yielded to canopyaero.geometry."""

    region_id: RegionID
    core_window: Window
    read_window: Window
    window_transform: Affine
    halo: HaloSpec
    row_slice: slice
    col_slice: slice
    dsm: npt.NDArray[np.float32]
    cdsm: npt.NDArray[np.float32] | None
    dem: npt.NDArray[np.float32] | None
    weights: npt.NDArray[np.float32] | None
    zone_mask: npt.NDArray[np.bool_]
    valid_mask: npt.NDArray[np.bool_]
    mask: npt.NDArray[np.bool_]


def compute_halo_pixels(
    raster_method: Literal["ray_bilinear", "gradient_smooth"] = "ray_bilinear",
    *,
    ray_step_factor: float = 1.5,
    gradient_sigma: float = 1.0,
    min_halo: int = 4,
) -> int:
    """Compute minimum stencil halo buffer width in pixels for zero seam artifacts."""
    if raster_method == "ray_bilinear":
        return max(min_halo, math.ceil(ray_step_factor) + 2)
    if raster_method == "gradient_smooth":
        return max(min_halo, math.ceil(4.0 * gradient_sigma) + 1)
    raise CanopyAeroError(f"Unsupported raster_method {raster_method!r}.")


def bounds_to_clamped_window(
    bounds: tuple[float, float, float, float],
    transform: Affine,
    raster_shape: tuple[int, int],
) -> Window | None:
    """Map spatial ``(left, bottom, right, top)`` bounds to a clamped integer Window."""
    left, bottom, right, top = bounds
    height, width = raster_shape
    a, _, c, _, e, f = transform[:6]

    c_start_f = (left - c) / a
    c_stop_f = (right - c) / a
    if e < 0.0:
        r_start_f = (top - f) / e
        r_stop_f = (bottom - f) / e
    else:
        r_start_f = (bottom - f) / e
        r_stop_f = (top - f) / e

    c_start = max(0, math.floor(c_start_f + BOUNDS_SNAP_EPS))
    c_stop = min(width, math.ceil(c_stop_f - BOUNDS_SNAP_EPS))
    r_start = max(0, math.floor(r_start_f + BOUNDS_SNAP_EPS))
    r_stop = min(height, math.ceil(r_stop_f - BOUNDS_SNAP_EPS))

    if c_stop <= c_start or r_stop <= r_start:
        return None
    return Window(c_start, r_start, c_stop - c_start, r_stop - r_start)


def compute_halo_spec(
    core_window: Window,
    raster_shape: tuple[int, int],
    halo_pixels: int,
    *,
    is_south_up: bool = False,
) -> tuple[Window, HaloSpec, slice, slice]:
    """Compute clamped halo read window, HaloSpec, and exact interior core slices."""
    if halo_pixels < 0:
        raise CanopyAeroError(f"halo_pixels must be >= 0; got {halo_pixels}.")

    vals = (
        core_window.col_off,
        core_window.row_off,
        core_window.width,
        core_window.height,
    )
    if any(not isinstance(v, int | np.integer) for v in vals):
        raise CanopyAeroError(
            f"core_window offsets and dimensions must be integers; got {core_window}."
        )
    c = int(core_window.col_off)
    r = int(core_window.row_off)
    w = int(core_window.width)
    h = int(core_window.height)
    height, width = raster_shape

    if w <= 0 or h <= 0:
        raise CanopyAeroError(
            f"core_window dimensions must be positive; got width={w}, height={h}."
        )
    if c < 0 or r < 0 or c + w > width or r + h > height:
        raise CanopyAeroError(
            f"core_window {core_window} lies outside raster_shape {raster_shape}."
        )

    c0 = max(0, c - halo_pixels)
    r0 = max(0, r - halo_pixels)
    c1 = min(width, c + w + halo_pixels)
    r1 = min(height, r + h + halo_pixels)

    read_window = Window(c0, r0, c1 - c0, r1 - r0)
    pad_left = c - c0
    pad_right = c1 - (c + w)
    pad_top_raw = r - r0
    pad_bottom_raw = r1 - (r + h)

    if is_south_up:
        pad_top, pad_bottom = pad_bottom_raw, pad_top_raw
    else:
        pad_top, pad_bottom = pad_top_raw, pad_bottom_raw

    halo = HaloSpec(
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )
    row_slice = slice(pad_top, pad_top + h)
    col_slice = slice(pad_left, pad_left + w)
    return read_window, halo, row_slice, col_slice


def _read_window_sanitized(
    handle: RasterHandle,
    read_window: Window,
    *,
    is_south_up: bool,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Read a tile window, sanitize nodata, and flip vertically if south-up."""
    r0 = int(read_window.row_off)
    c0 = int(read_window.col_off)
    rh = int(read_window.height)
    cw = int(read_window.width)

    gdal_mask: npt.NDArray[np.uint8] | None = None
    if handle.is_in_memory:
        assert handle.array is not None
        raw = handle.array[r0 : r0 + rh, c0 : c0 + cw]
    else:
        assert handle.reader is not None
        raw = handle.reader.read(handle.band, window=read_window)
        flags = set(handle.reader.mask_flag_enums[handle.band - 1])
        if MaskFlags.all_valid not in flags:
            gdal_mask = handle.reader.read_masks(handle.band, window=read_window)

    data_f32, valid = build_valid_mask(raw, handle.nodata, gdal_mask=gdal_mask)
    if is_south_up:
        data_f32 = np.ascontiguousarray(data_f32[::-1, :])
        valid = np.ascontiguousarray(valid[::-1, :])
    return data_f32, valid


def _window_to_spatial_box(win: Window, transform: Affine) -> Any:
    """Compute exact spatial bounding box of a raw pixel Window."""
    c0 = int(win.col_off)
    r0 = int(win.row_off)
    c1 = c0 + int(win.width)
    r1 = r0 + int(win.height)
    a, _, c, _, e, f = transform[:6]
    x0 = c + c0 * a
    x1 = c + c1 * a
    y0 = f + r0 * e
    y1 = f + r1 * e
    return box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _compute_north_up_window_transform(
    read_window: Window,
    transform: Affine,
    *,
    is_south_up: bool,
) -> Affine:
    """Compute north-up Affine geotransform for a yielded read_window array."""
    c_off = int(read_window.col_off)
    r_off = int(read_window.row_off)
    rh = int(read_window.height)
    a, _, c, _, e, f = transform[:6]
    if is_south_up:
        return Affine(a, 0.0, c + c_off * a, 0.0, -e, f + (r_off + rh) * e)
    return Affine(a, 0.0, c + c_off * a, 0.0, e, f + r_off * e)


def generate_tile_stream(
    dsm: RasterHandle,
    grid: ValidatedGrid,
    *,
    cdsm: RasterHandle | None = None,
    dem: RasterHandle | None = None,
    weights: RasterHandle | None = None,
    zones: NormalizedZones | None = None,
    height_mode: Literal["agl", "asl"] = "agl",
    tile_size: int = DEFAULT_TILE_SIZE,
    halo_pixels: int = DEFAULT_HALO_PIXELS,
    all_touched: bool = False,
    strict_agl_check: bool = True,
    gdal_cachemax_mb: int = GDAL_CACHEMAX_MIB,
) -> Generator[TileWindow, None, None]:
    """Stream out-of-core north-up float32 tiles under a capped GDAL block cache."""
    if tile_size < 1:
        raise CanopyAeroError(f"tile_size must be >= 1; got {tile_size}.")
    if halo_pixels < 0:
        raise CanopyAeroError(f"halo_pixels must be >= 0; got {halo_pixels}.")
    if gdal_cachemax_mb < 1:
        raise CanopyAeroError(f"gdal_cachemax_mb must be >= 1; got {gdal_cachemax_mb}.")
    if height_mode == "asl" and dem is None:
        raise HeightDatumError("dem handle is mandatory when height_mode='asl'.")
    if height_mode == "agl" and dem is not None:
        warnings.warn(
            "DEM supplied with height_mode='agl' will be ignored and not read.",
            CanopyAeroWarning,
            stacklevel=2,
        )

    height, width = grid.shape
    domain_box = box(*grid.bounds)

    if zones is None:
        zone_items: list[tuple[RegionID, Any, bool]] = [(0, domain_box, True)]
    else:
        zone_items = [
            (rid, geom, zones.is_whole_domain)
            for rid, geom in zip(zones.region_ids, zones.geometries, strict=True)
        ]

    cache_bytes = gdal_cachemax_mb * 1024 * 1024
    with rasterio.Env(GDAL_CACHEMAX=cache_bytes):
        for region_id, geom, is_whole in zone_items:
            if is_whole:
                region_win: Window | None = Window(0, 0, width, height)
            else:
                if not geom.intersects(domain_box):
                    continue
                region_win = bounds_to_clamped_window(
                    geom.bounds, grid.transform, grid.shape
                )
            if region_win is None:
                continue

            rc_start = int(region_win.col_off)
            rr_start = int(region_win.row_off)
            rc_stop = rc_start + int(region_win.width)
            rr_stop = rr_start + int(region_win.height)

            for r0 in range(rr_start, rr_stop, tile_size):
                ch = min(tile_size, rr_stop - r0)
                for c0 in range(rc_start, rc_stop, tile_size):
                    cw = min(tile_size, rc_stop - c0)
                    core_window = Window(c0, r0, cw, ch)

                    if not is_whole:
                        core_box = _window_to_spatial_box(core_window, grid.transform)
                        if not geom.intersects(core_box):
                            continue

                    read_window, halo, row_slice, col_slice = compute_halo_spec(
                        core_window,
                        grid.shape,
                        halo_pixels,
                        is_south_up=grid.is_south_up,
                    )
                    window_transform = _compute_north_up_window_transform(
                        read_window,
                        grid.transform,
                        is_south_up=grid.is_south_up,
                    )

                    if is_whole:
                        zone_mask: npt.NDArray[np.bool_] = np.ones(
                            (int(read_window.height), int(read_window.width)),
                            dtype=bool,
                        )
                    else:
                        zone_mask = np.asarray(
                            geometry_mask(
                                [geom],
                                out_shape=(
                                    int(read_window.height),
                                    int(read_window.width),
                                ),
                                transform=window_transform,
                                all_touched=all_touched,
                                invert=True,
                            ),
                            dtype=bool,
                        )
                        if not zone_mask[row_slice, col_slice].any():
                            del zone_mask
                            continue

                    dsm_raw, dsm_valid = _read_window_sanitized(
                        dsm, read_window, is_south_up=grid.is_south_up
                    )
                    cdsm_raw: npt.NDArray[np.float32] | None = None
                    cdsm_valid: npt.NDArray[np.bool_] | None = None
                    if cdsm is not None:
                        cdsm_raw, cdsm_valid = _read_window_sanitized(
                            cdsm, read_window, is_south_up=grid.is_south_up
                        )

                    dem_raw: npt.NDArray[np.float32] | None = None
                    dem_valid: npt.NDArray[np.bool_] | None = None
                    if height_mode == "asl" and dem is not None:
                        dem_raw, dem_valid = _read_window_sanitized(
                            dem, read_window, is_south_up=grid.is_south_up
                        )

                    weights_raw: npt.NDArray[np.float32] | None = None
                    weights_valid: npt.NDArray[np.bool_] | None = None
                    if weights is not None:
                        weights_raw, weights_valid = _read_window_sanitized(
                            weights, read_window, is_south_up=grid.is_south_up
                        )
                        if np.any(weights_valid) and np.any(
                            weights_raw[weights_valid] < 0.0
                        ):
                            raise CanopyAeroError(
                                "Negative weights detected in spatial weights grid; "
                                "all valid weights must be >= 0.0."
                            )

                    dsm_agl, cdsm_agl, valid_mask = validate_height_datum(
                        dsm_raw,
                        cdsm_raw,
                        dem_raw,
                        height_mode,
                        dsm_valid=dsm_valid,
                        cdsm_valid=cdsm_valid,
                        dem_valid=dem_valid,
                        strict_agl_check=strict_agl_check,
                        in_place=True,
                    )
                    if weights_valid is not None:
                        valid_mask &= weights_valid

                    combined_mask = zone_mask & valid_mask
                    tile = TileWindow(
                        region_id=region_id,
                        core_window=core_window,
                        read_window=read_window,
                        window_transform=window_transform,
                        halo=halo,
                        row_slice=row_slice,
                        col_slice=col_slice,
                        dsm=dsm_agl,
                        cdsm=cdsm_agl,
                        dem=dem_raw,
                        weights=weights_raw,
                        zone_mask=zone_mask,
                        valid_mask=valid_mask,
                        mask=combined_mask,
                    )
                    del (
                        dsm_raw,
                        dsm_valid,
                        cdsm_raw,
                        cdsm_valid,
                        dem_raw,
                        dem_valid,
                        weights_raw,
                        weights_valid,
                        dsm_agl,
                        cdsm_agl,
                        zone_mask,
                        valid_mask,
                        combined_mask,
                    )
                    yield tile
                    del tile
