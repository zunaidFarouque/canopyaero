"""Module 3: Core geometric morphometry, ray sweeping, vector normals, and moments."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
from affine import Affine
from rasterio.enums import WktVersion
from shapely.geometry.base import BaseGeometry

from canopyaero.geometry._backend import HAS_NUMBA, optional_njit
from canopyaero.geometry.gradient import (
    accumulate_gradient_tile,
    normalized_gaussian_smooth,
)
from canopyaero.geometry.moments import (
    HeightMoments,
    RegionAccumulator,
    StreamingQuantileHistogram,
)
from canopyaero.geometry.overlap import (
    OverlapArrays,
    OverlapPolicy,
    VectorPlanPiece,
    resolve_raster_overlap,
    resolve_vector_overlap_for_zone,
)
from canopyaero.geometry.ray_sweep import (
    DirectionalAccumulator,
    sweep_tile_directional,
)
from canopyaero.geometry.vector_normals import (
    VectorMorphometryBundle,
    compute_vector_normals_for_zones,
    project_oriented_ring_edges,
)
from canopyaero.io_validate.crs_datum import validate_grid_alignment
from canopyaero.io_validate.exceptions import CanopyAeroError, CanopyAeroWarning
from canopyaero.io_validate.inputs import (
    CRSInput,
    RasterInput,
    RegionID,
    WeightGridInput,
    normalize_vector_zones,
    open_raster_inputs,
)
from canopyaero.io_validate.windowing import compute_halo_pixels, generate_tile_stream

if TYPE_CHECKING:
    import geopandas as gpd


@dataclass(frozen=True)
class MorphometryResult:
    """Clean, xarray-free morphometry container consumed by roughness and export."""

    region_ids: tuple[RegionID, ...]
    geometry_wkb: tuple[bytes, ...]
    crs_wkt: str
    azimuths: npt.NDArray[np.float64]
    z_bin_edges: npt.NDArray[np.float64] | None
    z_mid: npt.NDArray[np.float64] | None
    z_bounds: npt.NDArray[np.float64] | None

    lambda_p: npt.NDArray[np.float64]
    lambda_p_bldg: npt.NDArray[np.float64]
    lambda_p_veg: npt.NDArray[np.float64]

    lambda_f: npt.NDArray[np.float64]
    lambda_f_bldg: npt.NDArray[np.float64]
    lambda_f_veg: npt.NDArray[np.float64]

    lambda_f_z: npt.NDArray[np.float64] | None
    lambda_f_z_bldg: npt.NDArray[np.float64] | None
    lambda_f_z_veg: npt.NDArray[np.float64] | None

    h_mean: npt.NDArray[np.float64]
    h_bldg_mean: npt.NDArray[np.float64]
    h_veg_mean: npt.NDArray[np.float64]
    h_std: npt.NDArray[np.float64]
    h_aw: npt.NDArray[np.float64]
    h_max: npt.NDArray[np.float64]
    h_max_raw: npt.NDArray[np.float64]
    h_p995: npt.NDArray[np.float64]
    porosity_eff: npt.NDArray[np.float64] | None

    overlap_fraction: npt.NDArray[np.float64]
    nodata_fraction: npt.NDArray[np.float64]
    zero_element_flag: npt.NDArray[np.bool_]

    def to_dict(self) -> dict[str, Any]:
        """Return flat raw dictionary matching Blueprint ``return_format='dict'``."""
        return {
            "region_ids": self.region_ids,
            "geometry_wkb": self.geometry_wkb,
            "crs_wkt": self.crs_wkt,
            "azimuths": self.azimuths,
            "z_bin_edges": self.z_bin_edges,
            "z_mid": self.z_mid,
            "z_bounds": self.z_bounds,
            "lambda_p": self.lambda_p,
            "lambda_p_bldg": self.lambda_p_bldg,
            "lambda_p_veg": self.lambda_p_veg,
            "lambda_f": self.lambda_f,
            "lambda_f_bldg": self.lambda_f_bldg,
            "lambda_f_veg": self.lambda_f_veg,
            "lambda_f_z": self.lambda_f_z,
            "lambda_f_z_bldg": self.lambda_f_z_bldg,
            "lambda_f_z_veg": self.lambda_f_z_veg,
            "h_mean": self.h_mean,
            "h_bldg_mean": self.h_bldg_mean,
            "h_veg_mean": self.h_veg_mean,
            "h_std": self.h_std,
            "h_aw": self.h_aw,
            "h_max": self.h_max,
            "h_max_raw": self.h_max_raw,
            "h_p995": self.h_p995,
            "porosity_eff": self.porosity_eff,
            "overlap_fraction": self.overlap_fraction,
            "nodata_fraction": self.nodata_fraction,
            "zero_element_flag": self.zero_element_flag,
        }


def _validate_common_params(
    *,
    azimuth_count: int,
    min_element_height: float,
    hmax_clip_quantile: float | None,
    z_bins: npt.ArrayLike | Sequence[float] | None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float64] | None,
]:
    """Validate common morphometry parameters and construct azimuth/z-bin grids."""
    if azimuth_count < 1:
        raise CanopyAeroError(f"azimuth_count must be >= 1; got {azimuth_count}.")
    if min_element_height <= 0.0:
        raise CanopyAeroError(
            f"min_element_height must be > 0.0; got {min_element_height}."
        )
    if hmax_clip_quantile is not None and not (0.0 < hmax_clip_quantile <= 1.0):
        raise CanopyAeroError(
            f"hmax_clip_quantile must be in (0.0, 1.0]; got {hmax_clip_quantile}."
        )

    azimuths = np.linspace(0.0, 360.0, azimuth_count, endpoint=False, dtype=np.float64)
    z_edges: npt.NDArray[np.float64] | None = None
    z_mid: npt.NDArray[np.float64] | None = None
    z_bounds: npt.NDArray[np.float64] | None = None
    if z_bins is not None:
        z_edges = np.asarray(z_bins, dtype=np.float64)
        if z_edges.ndim != 1 or z_edges.shape[0] < 2:
            raise CanopyAeroError("z_bins must be a 1D sequence with >= 2 bin edges.")
        if not np.all(np.isfinite(z_edges)) or np.any(z_edges < 0.0):
            raise CanopyAeroError("z_bins must be finite and non-negative.")
        if not np.all(np.diff(z_edges) > 0.0):
            raise CanopyAeroError("z_bins must be strictly monotonically increasing.")
        z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
        z_bounds = np.column_stack((z_edges[:-1], z_edges[1:]))

    return azimuths, z_edges, z_mid, z_bounds


def _moments_to_arrays(
    moments: Sequence[HeightMoments],
) -> dict[str, npt.NDArray[Any]]:
    """Pack sequence of HeightMoments into aligned 1D NumPy arrays."""
    return {
        "lambda_p": np.array([m.lambda_p for m in moments], dtype=np.float64),
        "lambda_p_bldg": np.array([m.lambda_p_bldg for m in moments], dtype=np.float64),
        "lambda_p_veg": np.array([m.lambda_p_veg for m in moments], dtype=np.float64),
        "h_mean": np.array([m.h_mean for m in moments], dtype=np.float64),
        "h_bldg_mean": np.array([m.h_bldg_mean for m in moments], dtype=np.float64),
        "h_veg_mean": np.array([m.h_veg_mean for m in moments], dtype=np.float64),
        "h_std": np.array([m.h_std for m in moments], dtype=np.float64),
        "h_aw": np.array([m.h_aw for m in moments], dtype=np.float64),
        "h_max": np.array([m.h_max for m in moments], dtype=np.float64),
        "h_max_raw": np.array([m.h_max_raw for m in moments], dtype=np.float64),
        "h_p995": np.array([m.h_p995 for m in moments], dtype=np.float64),
        "overlap_fraction": np.array(
            [m.overlap_fraction for m in moments], dtype=np.float64
        ),
        "nodata_fraction": np.array(
            [m.nodata_fraction for m in moments], dtype=np.float64
        ),
        "zero_element_flag": np.array(
            [m.zero_element_flag for m in moments], dtype=np.bool_
        ),
    }


def accumulate_raster_morphometry(
    dsm: RasterInput,
    *,
    cdsm: RasterInput | None = None,
    dem: RasterInput | None = None,
    weights: RasterInput | None = None,
    zones: (
        gpd.GeoDataFrame
        | Sequence[BaseGeometry]
        | Mapping[RegionID, BaseGeometry]
        | None
    ) = None,
    transform: Affine | None = None,
    crs: CRSInput | None = None,
    zones_crs: CRSInput | None = None,
    nodata: float | None = None,
    height_mode: Literal["agl", "asl"] = "agl",
    overlap_policy: OverlapPolicy = "building_precedence",
    raster_method: Literal["ray_bilinear", "gradient_smooth"] = "ray_bilinear",
    min_element_height: float = 2.0,
    hmax_clip_quantile: float | None = None,
    azimuth_count: int = 36,
    z_bins: npt.ArrayLike | Sequence[float] | None = None,
    ray_step_factor: float = 1.5,
    ray_cross_step: float = 1.0,
    gradient_sigma: float = 1.0,
    tile_size: int = 2048,
    all_touched: bool = False,
    strict_agl_check: bool = True,
    gdal_cachemax_mb: int = 256,
) -> MorphometryResult:
    """Orchestrate out-of-core tile streaming and compute morphometry."""
    if raster_method not in ("ray_bilinear", "gradient_smooth"):
        raise CanopyAeroError(f"Unsupported raster_method {raster_method!r}.")
    if ray_step_factor <= 0.0 or ray_cross_step <= 0.0:
        raise CanopyAeroError("ray_step_factor and ray_cross_step must be > 0.0.")
    if gradient_sigma <= 0.0:
        raise CanopyAeroError("gradient_sigma must be > 0.0.")

    azimuths, z_edges, z_mid, z_bounds = _validate_common_params(
        azimuth_count=azimuth_count,
        min_element_height=min_element_height,
        hmax_clip_quantile=hmax_clip_quantile,
        z_bins=z_bins,
    )

    fill_z_nan = False
    if raster_method == "gradient_smooth" and z_edges is not None:
        warnings.warn(
            "z_bins supplied with raster_method='gradient_smooth'; vertical profiles "
            "are undefined for 2D derivatives and will be filled with NaN.",
            CanopyAeroWarning,
            stacklevel=2,
        )
        fill_z_nan = True

    halo_pixels = compute_halo_pixels(
        raster_method,
        ray_step_factor=ray_step_factor,
        gradient_sigma=gradient_sigma,
    )

    with open_raster_inputs(
        dsm,
        cdsm=cdsm,
        dem=dem,
        weights=weights,
        transform=transform,
        crs=crs,
        nodata=nodata,
    ) as handles:
        dsm_h = handles["dsm"]
        assert dsm_h is not None
        grid = validate_grid_alignment(
            dsm_h,
            cdsm=handles["cdsm"],
            dem=handles["dem"],
            weights=handles["weights"],
        )
        norm_zones = normalize_vector_zones(
            zones,
            grid.crs,
            raster_bounds=grid.bounds,
            zones_crs=zones_crs,
        )

        # Patch 3: pre-allocate accumulators for every zone in exact order
        n_regions = len(norm_zones.region_ids)
        region_to_idx: dict[RegionID, int] = {
            rid: idx for idx, rid in enumerate(norm_zones.region_ids)
        }
        reg_accs = [RegionAccumulator(region_id=rid) for rid in norm_zones.region_ids]
        dir_acc = DirectionalAccumulator.create(
            n_regions=n_regions,
            azimuths=azimuths,
            z_bin_edges=z_edges,
            fill_z_nan=fill_z_nan,
        )

        x_ref = float(grid.north_up_transform.c)
        y_ref = float(grid.north_up_transform.f)

        for tile in generate_tile_stream(
            dsm_h,
            grid,
            cdsm=handles["cdsm"],
            dem=handles["dem"],
            weights=handles["weights"],
            zones=norm_zones,
            height_mode=height_mode,
            tile_size=tile_size,
            halo_pixels=halo_pixels,
            all_touched=all_touched,
            strict_agl_check=strict_agl_check,
            gdal_cachemax_mb=gdal_cachemax_mb,
        ):
            r_idx = region_to_idx[tile.region_id]
            overlap = resolve_raster_overlap(
                tile.dsm,
                tile.cdsm,
                tile.valid_mask,
                tile.mask,
                tile.row_slice,
                tile.col_slice,
                overlap_policy=overlap_policy,
                min_element_height=min_element_height,
                region_id=tile.region_id,
            )
            reg_accs[r_idx].update_tile(
                overlap,
                tile.dsm,
                tile.cdsm,
                tile.weights,
                tile.zone_mask,
                tile.valid_mask,
                tile.row_slice,
                tile.col_slice,
                grid.dx,
                grid.dy,
                min_element_height=min_element_height,
            )
            if raster_method == "ray_bilinear":
                sweep_tile_directional(
                    overlap,
                    tile.valid_mask,
                    tile.mask,
                    tile.weights,
                    tile.row_slice,
                    tile.col_slice,
                    float(tile.window_transform.c),
                    float(tile.window_transform.f),
                    x_ref,
                    y_ref,
                    grid.dx,
                    grid.dy,
                    dir_acc,
                    r_idx,
                    ray_step_factor=ray_step_factor,
                    ray_cross_step=ray_cross_step,
                )
            else:
                accumulate_gradient_tile(
                    overlap,
                    tile.valid_mask,
                    tile.mask,
                    tile.weights,
                    tile.row_slice,
                    tile.col_slice,
                    grid.dx,
                    grid.dy,
                    dir_acc,
                    r_idx,
                    gradient_sigma=gradient_sigma,
                )
            del overlap, tile

    moments = [acc.finalize(hmax_clip_quantile=hmax_clip_quantile) for acc in reg_accs]
    w_areas = np.array([acc.w_area_sum for acc in reg_accs], dtype=np.float64)
    lf_tot, lf_b, lf_v, lf_zt, lf_zb, lf_zv = dir_acc.finalize(w_areas)
    m_arrs = _moments_to_arrays(moments)

    return MorphometryResult(
        region_ids=norm_zones.region_ids,
        geometry_wkb=tuple(bytes(g.wkb) for g in norm_zones.geometries),
        crs_wkt=grid.crs.to_wkt(version=WktVersion.WKT2_2019),
        azimuths=azimuths,
        z_bin_edges=z_edges,
        z_mid=z_mid,
        z_bounds=z_bounds,
        lambda_p=m_arrs["lambda_p"],
        lambda_p_bldg=m_arrs["lambda_p_bldg"],
        lambda_p_veg=m_arrs["lambda_p_veg"],
        lambda_f=lf_tot,
        lambda_f_bldg=lf_b,
        lambda_f_veg=lf_v,
        lambda_f_z=lf_zt,
        lambda_f_z_bldg=lf_zb,
        lambda_f_z_veg=lf_zv,
        h_mean=m_arrs["h_mean"],
        h_bldg_mean=m_arrs["h_bldg_mean"],
        h_veg_mean=m_arrs["h_veg_mean"],
        h_std=m_arrs["h_std"],
        h_aw=m_arrs["h_aw"],
        h_max=m_arrs["h_max"],
        h_max_raw=m_arrs["h_max_raw"],
        h_p995=m_arrs["h_p995"],
        porosity_eff=None,
        overlap_fraction=m_arrs["overlap_fraction"],
        nodata_fraction=m_arrs["nodata_fraction"],
        zero_element_flag=m_arrs["zero_element_flag"],
    )


def compute_vector_morphometry_core(
    buildings: gpd.GeoDataFrame | Sequence[BaseGeometry],
    *,
    trees: gpd.GeoDataFrame | Sequence[BaseGeometry] | None = None,
    bldg_heights: npt.ArrayLike | None = None,
    tree_heights: npt.ArrayLike | None = None,
    tree_porosities: npt.ArrayLike | None = None,
    height_col_bldg: str = "height_m",
    height_col_tree: str = "height_m",
    porosity_col_tree: str | None = None,
    zones: (
        gpd.GeoDataFrame
        | Sequence[BaseGeometry]
        | Mapping[RegionID, BaseGeometry]
        | None
    ) = None,
    crs: CRSInput | None = None,
    zones_crs: CRSInput | None = None,
    weight_grid: WeightGridInput | None = None,
    overlap_policy: OverlapPolicy = "building_precedence",
    min_element_height: float = 2.0,
    hmax_clip_quantile: float | None = None,
    azimuth_count: int = 36,
    z_bins: npt.ArrayLike | Sequence[float] | None = None,
) -> MorphometryResult:
    """Orchestrate exact 2.5D vector morphometry and return MorphometryResult."""
    azimuths, z_edges, z_mid, z_bounds = _validate_common_params(
        azimuth_count=azimuth_count,
        min_element_height=min_element_height,
        hmax_clip_quantile=hmax_clip_quantile,
        z_bins=z_bins,
    )
    bundle = compute_vector_normals_for_zones(
        buildings,
        azimuths_deg=azimuths,
        trees=trees,
        bldg_heights=bldg_heights,
        tree_heights=tree_heights,
        tree_porosities=tree_porosities,
        height_col_bldg=height_col_bldg,
        height_col_tree=height_col_tree,
        porosity_col_tree=porosity_col_tree,
        zones=zones,
        crs=crs,
        zones_crs=zones_crs,
        weight_grid=weight_grid,
        overlap_policy=overlap_policy,
        min_element_height=min_element_height,
        hmax_clip_quantile=hmax_clip_quantile,
        z_bin_edges=z_edges,
    )
    m_arrs = _moments_to_arrays(bundle.moments)

    return MorphometryResult(
        region_ids=bundle.region_ids,
        geometry_wkb=bundle.geometry_wkb,
        crs_wkt=bundle.crs_wkt,
        azimuths=azimuths,
        z_bin_edges=z_edges,
        z_mid=z_mid,
        z_bounds=z_bounds,
        lambda_p=m_arrs["lambda_p"],
        lambda_p_bldg=m_arrs["lambda_p_bldg"],
        lambda_p_veg=m_arrs["lambda_p_veg"],
        lambda_f=bundle.lambda_f,
        lambda_f_bldg=bundle.lambda_f_bldg,
        lambda_f_veg=bundle.lambda_f_veg,
        lambda_f_z=bundle.lambda_f_z,
        lambda_f_z_bldg=bundle.lambda_f_z_bldg,
        lambda_f_z_veg=bundle.lambda_f_z_veg,
        h_mean=m_arrs["h_mean"],
        h_bldg_mean=m_arrs["h_bldg_mean"],
        h_veg_mean=m_arrs["h_veg_mean"],
        h_std=m_arrs["h_std"],
        h_aw=m_arrs["h_aw"],
        h_max=m_arrs["h_max"],
        h_max_raw=m_arrs["h_max_raw"],
        h_p995=m_arrs["h_p995"],
        porosity_eff=bundle.porosity_eff,
        overlap_fraction=m_arrs["overlap_fraction"],
        nodata_fraction=m_arrs["nodata_fraction"],
        zero_element_flag=m_arrs["zero_element_flag"],
    )


__all__ = [
    "HAS_NUMBA",
    "DirectionalAccumulator",
    "HeightMoments",
    "MorphometryResult",
    "OverlapArrays",
    "OverlapPolicy",
    "RegionAccumulator",
    "StreamingQuantileHistogram",
    "VectorMorphometryBundle",
    "VectorPlanPiece",
    "accumulate_gradient_tile",
    "accumulate_raster_morphometry",
    "compute_vector_morphometry_core",
    "compute_vector_normals_for_zones",
    "normalized_gaussian_smooth",
    "optional_njit",
    "project_oriented_ring_edges",
    "resolve_raster_overlap",
    "resolve_vector_overlap_for_zone",
    "sweep_tile_directional",
]
