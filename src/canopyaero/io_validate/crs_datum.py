"""Projected metric CRS, grid alignment, anisotropy, nodata, and datum hygiene."""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import WktVersion
from rasterio.errors import CRSError

from canopyaero.io_validate.exceptions import (
    AnisotropicPixelWarning,
    CanopyAeroWarning,
    GeographicCRSError,
    GridAlignmentError,
    HeightDatumError,
)
from canopyaero.io_validate.inputs import CRSInput, RasterHandle

TRANSFORM_TOL: float = 1e-6
ROTATION_TOL: float = 1e-6
ANISOTROPY_TOL: float = 1e-3
METER_UNIT_FACTOR_TOL: float = 1e-9
AGL_NOISE_FLOOR_M: float = -0.5
AGL_NEGATIVE_MAX_FRAC: float = 0.001
AGL_SUSPECT_ASL_HEIGHT_M: float = 10.0
AGL_SUSPECT_ASL_MIN_FRAC: float = 0.95
AGL_NEAR_GROUND_M: float = 2.0
AGL_NEAR_GROUND_MAX_FRAC: float = 0.005
AGL_SUSPECT_ASL_P01_M: float = 5.0
AGL_HEURISTIC_MIN_VALID_PIXELS: int = 100

_VERT_LENGTHUNIT_RE = re.compile(
    r'(?:LENGTHUNIT|UNIT)\s*\[\s*"[^"]+"\s*,\s*([0-9eE.+\-]+)',
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ValidatedGrid:
    """Immutable validation record and geometric parameters for coregistered rasters."""

    crs: CRS
    transform: Affine
    north_up_transform: Affine
    shape: tuple[int, int]
    bounds: tuple[float, float, float, float]
    dx: float
    dy: float
    anisotropy_ratio: float
    is_anisotropic: bool
    is_south_up: bool
    nodata_dsm: float | None
    nodata_cdsm: float | None
    nodata_dem: float | None
    nodata_weights: float | None


def parse_crs(crs: CRSInput | None) -> CRS:
    """Convert any supported CRS input to ``rasterio.crs.CRS`` without ``pyproj``."""
    if crs is None or isinstance(crs, bool):
        raise GeographicCRSError(
            "CRS is missing or invalid (None/bool); a projected metric CRS is required."
        )
    try:
        if isinstance(crs, CRS):
            rio_crs = crs
        elif isinstance(crs, int):
            rio_crs = CRS.from_epsg(crs)
        elif isinstance(crs, str):
            if not crs.strip():
                raise GeographicCRSError(
                    "CRS string is empty; a projected metric CRS is required."
                )
            rio_crs = CRS.from_user_input(crs)
        elif hasattr(crs, "to_wkt") and callable(crs.to_wkt):
            rio_crs = CRS.from_user_input(crs.to_wkt())
        else:
            rio_crs = CRS.from_user_input(crs)
    except (CRSError, TypeError, ValueError) as exc:
        raise GeographicCRSError(
            f"Unable to parse CRS {crs!r}; a projected metric CRS is required."
        ) from exc

    if not bool(rio_crs):
        raise GeographicCRSError(
            "CRS is empty/undefined; a projected metric CRS is required."
        )
    return rio_crs


def crs_equivalent(crs_a: CRS, crs_b: CRS) -> bool:
    """Determine whether two rasterio CRS objects denote the same spatial reference."""
    return bool(crs_a == crs_b)


def _extract_compound_children(wkt: str) -> list[str]:
    """Extract top-level WKT child nodes inside a COMPOUNDCRS/COMPD_CS block."""
    start = wkt.find("[")
    end = wkt.rfind("]")
    if start == -1 or end <= start:
        return []
    body = wkt[start + 1 : end]
    children: list[str] = []
    depth = 0
    in_quotes = False
    token_start = 0
    for idx, ch in enumerate(body):
        if ch == '"' and (idx == 0 or body[idx - 1] != "\\"):
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                children.append(body[token_start:idx].strip())
                token_start = idx + 1
    tail = body[token_start:].strip()
    if tail:
        children.append(tail)
    return children


def validate_projected_crs(crs: CRSInput | None) -> CRS:
    """Verify that ``crs`` is defined, projected, and uses metric linear units."""
    rio_crs = parse_crs(crs)
    if rio_crs.is_geographic:
        raise GeographicCRSError(
            f"Geographic (angular) CRS {rio_crs.to_string()!r} is not supported; "
            "reproject to a projected metric CRS (e.g., local UTM)."
        )

    horiz_crs = rio_crs
    if not rio_crs.is_projected:
        wkt = rio_crs.to_wkt(version=WktVersion.WKT2_2019)
        if wkt.startswith(("COMPOUNDCRS[", "COMPD_CS[")):
            children = _extract_compound_children(wkt)
            horiz_wkt = next(
                (
                    c
                    for c in children
                    if c.startswith(("PROJCRS[", "PROJCS[", "GEOGCRS[", "GEOGCS["))
                ),
                None,
            )
            if horiz_wkt is None or horiz_wkt.startswith(("GEOGCRS[", "GEOGCS[")):
                raise GeographicCRSError(
                    f"Compound CRS {rio_crs.to_string()!r} does not have a projected "
                    "metric horizontal component; reproject to a projected metric CRS."
                )
            try:
                horiz_crs = CRS.from_wkt(horiz_wkt)
            except CRSError as exc:
                raise GeographicCRSError(
                    f"Failed to parse horizontal component of compound CRS "
                    f"{rio_crs.to_string()!r}."
                ) from exc

            vert_wkt = next(
                (c for c in children if c.startswith(("VERTCRS[", "VERT_CS["))),
                None,
            )
            if vert_wkt is not None:
                match = _VERT_LENGTHUNIT_RE.search(vert_wkt)
                if match is not None:
                    vert_factor = float(match.group(1))
                    if abs(vert_factor - 1.0) > METER_UNIT_FACTOR_TOL:
                        raise GeographicCRSError(
                            f"Compound CRS {rio_crs.to_string()!r} has non-metric "
                            f"vertical unit (factor={vert_factor}); meters required."
                        )
        else:
            raise GeographicCRSError(
                f"CRS {rio_crs.to_string()!r} is not a projected metric CRS; "
                "reproject to a projected metric CRS (e.g., local UTM)."
            )

    try:
        units_name, factor = horiz_crs.linear_units_factor
    except CRSError as exc:
        raise GeographicCRSError(
            f"CRS {rio_crs.to_string()!r} does not define valid linear units."
        ) from exc

    if abs(factor - 1.0) > METER_UNIT_FACTOR_TOL or units_name.strip().lower() in {
        "",
        "unknown",
    }:
        raise GeographicCRSError(
            f"Projected CRS {rio_crs.to_string()!r} uses non-metric linear unit "
            f"{units_name!r} (meter factor={factor}); metric units (1.0 m) required."
        )
    return rio_crs


def validate_grid_alignment(
    dsm: RasterHandle,
    cdsm: RasterHandle | None = None,
    dem: RasterHandle | None = None,
    weights: RasterHandle | None = None,
) -> ValidatedGrid:
    """Verify CRS, rectilinearity, shape, and affine coregistration across rasters."""
    crs = validate_projected_crs(dsm.crs)
    a, b, c, d, e, f = dsm.transform[:6]
    if not all(math.isfinite(v) for v in (a, b, c, d, e, f)):
        raise GridAlignmentError(
            f"DSM transform contains non-finite values: {dsm.transform}."
        )
    if abs(b) > ROTATION_TOL or abs(d) > ROTATION_TOL:
        raise GridAlignmentError(
            f"Rotated or sheared DSM transform is unsupported (b={b}, d={d}); "
            f"rectilinear tolerance is {ROTATION_TOL}."
        )
    if a <= 1e-12 or abs(e) <= 1e-12:
        raise GridAlignmentError(
            f"DSM transform has invalid or reversed pixel scale (a={a}, e={e}); "
            "strictly positive a and non-zero e are required."
        )

    dx = abs(float(a))
    dy = abs(float(e))
    anisotropy_ratio = abs(dx - dy) / max(dx, dy)
    is_anisotropic = anisotropy_ratio > ANISOTROPY_TOL
    if is_anisotropic:
        warnings.warn(
            f"Anisotropic pixels detected (dx={dx:.6f} m, dy={dy:.6f} m, "
            f"ratio={anisotropy_ratio:.4%}); downstream kernels will scale by dx, dy.",
            AnisotropicPixelWarning,
            stacklevel=2,
        )

    is_south_up = e > 0.0
    height, _ = dsm.shape
    north_up_transform = (
        Affine(a, 0.0, c, 0.0, -e, f + height * e) if is_south_up else dsm.transform
    )

    for sec in (cdsm, dem, weights):
        if sec is None:
            continue
        sec_crs = parse_crs(sec.crs)
        if not crs_equivalent(crs, sec_crs):
            raise GridAlignmentError(
                f"CRS mismatch between dsm ({crs.to_string()!r}) and "
                f"{sec.name} ({sec_crs.to_string()!r})."
            )
        if dsm.shape != sec.shape:
            raise GridAlignmentError(
                f"Shape mismatch: expected {dsm.shape} from dsm, "
                f"got {sec.shape} for {sec.name}."
            )
        max_diff = max(
            abs(t1 - t2)
            for t1, t2 in zip(dsm.transform[:6], sec.transform[:6], strict=True)
        )
        if max_diff > TRANSFORM_TOL:
            raise GridAlignmentError(
                f"Transform mismatch between dsm {dsm.transform[:6]} and "
                f"{sec.name} {sec.transform[:6]} "
                f"(max diff={max_diff:.3e} > {TRANSFORM_TOL})."
            )

    return ValidatedGrid(
        crs=crs,
        transform=dsm.transform,
        north_up_transform=north_up_transform,
        shape=dsm.shape,
        bounds=dsm.bounds,
        dx=dx,
        dy=dy,
        anisotropy_ratio=anisotropy_ratio,
        is_anisotropic=is_anisotropic,
        is_south_up=is_south_up,
        nodata_dsm=dsm.nodata,
        nodata_cdsm=cdsm.nodata if cdsm is not None else None,
        nodata_dem=dem.nodata if dem is not None else None,
        nodata_weights=weights.nodata if weights is not None else None,
    )


def build_valid_mask(
    raw_array: npt.NDArray[Any],
    nodata: float | None,
    *,
    gdal_mask: npt.NDArray[np.uint8] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Compute exact validity mask before precision-lossy ``float32`` conversion."""
    if np.issubdtype(raw_array.dtype, np.floating):
        valid: npt.NDArray[np.bool_] = np.isfinite(raw_array)
        if nodata is not None and math.isfinite(nodata):
            if raw_array.dtype == np.float32:
                nd_f32 = np.float32(nodata)
                if np.isfinite(nd_f32):
                    valid &= raw_array != nd_f32
            else:
                valid &= raw_array != nodata
    elif np.issubdtype(raw_array.dtype, np.integer):
        valid = np.ones(raw_array.shape, dtype=bool)
        if nodata is not None and math.isfinite(nodata) and float(nodata).is_integer():
            iinfo = np.iinfo(raw_array.dtype)
            nd_int = int(nodata)
            if iinfo.min <= nd_int <= iinfo.max:
                valid &= raw_array != raw_array.dtype.type(nd_int)
    else:
        valid = np.isfinite(raw_array)

    if gdal_mask is not None:
        valid &= gdal_mask != 0

    data_f32 = raw_array.astype(np.float32, copy=True)
    if not valid.all():
        data_f32[~valid] = np.float32(np.nan)
    return data_f32, valid


def _check_and_clip_negatives(
    arr: npt.NDArray[np.float32],
    valid: npt.NDArray[np.bool_],
    *,
    layer_name: str,
    update_valid: bool,
) -> None:
    """Enforce negative-AGL threshold (>0.1% < -0.5 m) and clip [-0.5, 0.0) to 0.0."""
    n_valid = int(np.count_nonzero(valid))
    if n_valid == 0:
        return
    neg_outliers = valid & (arr < AGL_NOISE_FLOOR_M)
    n_neg = int(np.count_nonzero(neg_outliers))
    if n_neg > 0:
        frac_neg = n_neg / n_valid
        if frac_neg > AGL_NEGATIVE_MAX_FRAC:
            min_val = float(np.min(arr[neg_outliers]))
            raise HeightDatumError(
                f"{layer_name} has {frac_neg:.3%} valid pixels below "
                f"{AGL_NOISE_FLOOR_M} m (min={min_val:.3f} m), exceeding "
                f"{AGL_NEGATIVE_MAX_FRAC:.3%} tolerance."
            )
        arr[neg_outliers] = np.float32(np.nan)
        if update_valid:
            valid[neg_outliers] = False

    noise_band = valid & (arr >= AGL_NOISE_FLOOR_M) & (arr < 0.0)
    if np.any(noise_band):
        arr[noise_band] = np.float32(0.0)


def validate_height_datum(
    dsm_tile: npt.NDArray[np.float32],
    cdsm_tile: npt.NDArray[np.float32] | None,
    dem_tile: npt.NDArray[np.float32] | None,
    height_mode: Literal["agl", "asl"],
    *,
    dsm_valid: npt.NDArray[np.bool_] | None = None,
    cdsm_valid: npt.NDArray[np.bool_] | None = None,
    dem_valid: npt.NDArray[np.bool_] | None = None,
    strict_agl_check: bool = True,
    in_place: bool = False,
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.bool_],
]:
    """Validate ASL/AGL datum conventions, subtract DEM in ASL mode, and clip noise."""
    if height_mode not in ("agl", "asl"):
        raise HeightDatumError(
            f"Invalid height_mode {height_mode!r}; expected 'agl' or 'asl'."
        )

    valid_domain: npt.NDArray[np.bool_] = (
        np.isfinite(dsm_tile) if dsm_valid is None else dsm_valid.copy()
    )
    cdsm_v: npt.NDArray[np.bool_] | None = (
        (np.isfinite(cdsm_tile) if cdsm_valid is None else cdsm_valid.copy())
        if cdsm_tile is not None
        else None
    )

    dsm_agl = dsm_tile if in_place else dsm_tile.copy()
    cdsm_agl = (
        (cdsm_tile if in_place else cdsm_tile.copy()) if cdsm_tile is not None else None
    )

    if height_mode == "asl":
        if dem_tile is None:
            raise HeightDatumError("dem_tile is mandatory when height_mode='asl'.")
        dem_v = np.isfinite(dem_tile) if dem_valid is None else dem_valid
        valid_domain &= dem_v
        dsm_agl[valid_domain] = dsm_agl[valid_domain] - dem_tile[valid_domain]
        if not valid_domain.all():
            dsm_agl[~valid_domain] = np.float32(np.nan)
        if cdsm_agl is not None and cdsm_v is not None:
            cdsm_v &= dem_v
            cdsm_agl[cdsm_v] = cdsm_agl[cdsm_v] - dem_tile[cdsm_v]
            if not cdsm_v.all():
                cdsm_agl[~cdsm_v] = np.float32(np.nan)
    else:
        if dem_tile is not None:
            warnings.warn(
                "DEM provided with height_mode='agl'; ignoring DEM.",
                CanopyAeroWarning,
                stacklevel=2,
            )
        if not valid_domain.all():
            dsm_agl[~valid_domain] = np.float32(np.nan)
        if cdsm_agl is not None and cdsm_v is not None and not cdsm_v.all():
            cdsm_agl[~cdsm_v] = np.float32(np.nan)

        n_valid = int(np.count_nonzero(valid_domain))
        if strict_agl_check and n_valid >= AGL_HEURISTIC_MIN_VALID_PIXELS:
            z = dsm_agl[valid_domain]
            frac_gt10 = float(np.mean(z > AGL_SUSPECT_ASL_HEIGHT_M))
            frac_le2 = float(np.mean(z <= AGL_NEAR_GROUND_M))
            p01 = float(np.percentile(z, 1.0))
            if (
                frac_gt10 > AGL_SUSPECT_ASL_MIN_FRAC
                and frac_le2 < AGL_NEAR_GROUND_MAX_FRAC
                and p01 > AGL_SUSPECT_ASL_P01_M
            ):
                raise HeightDatumError(
                    "Suspected un-subtracted ASL heights passed with height_mode='agl' "
                    f"(frac>10m={frac_gt10:.3f}, frac<=2m={frac_le2:.4f}, "
                    f"p01={p01:.2f} m). Supply a DEM with height_mode='asl' or pass "
                    "strict_agl_check=False for verified ground-free rooftop zones."
                )

    _check_and_clip_negatives(
        dsm_agl, valid_domain, layer_name="dsm_agl", update_valid=True
    )
    if cdsm_agl is not None and cdsm_v is not None:
        _check_and_clip_negatives(
            cdsm_agl, cdsm_v, layer_name="cdsm_agl", update_valid=False
        )

    return dsm_agl, cdsm_agl, valid_domain
