"""Public functional entry points for canopyaero."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

if TYPE_CHECKING:
    from collections.abc import Sequence

    import geopandas as gpd
    import numpy as np
    import numpy.typing as npt
    import xarray as xr
    from affine import Affine
    from rasterio.crs import CRS
    from rasterio.io import DatasetReader

    RasterInput: TypeAlias = (
        PathLike[str] | str | DatasetReader | npt.NDArray[np.floating[Any]]
    )


def compute_morphometry(
    dsm: RasterInput,
    *,
    cdsm: RasterInput | None = None,
    dem: RasterInput | None = None,
    weights: RasterInput | None = None,
    zones: gpd.GeoDataFrame | None = None,
    transform: Affine | None = None,
    crs: CRS | str | int | None = None,
    nodata: float | None = None,
    height_mode: Literal["agl", "asl"] = "agl",
    overlap_policy: Literal[
        "building_precedence", "max_height", "strict_error"
    ] = "building_precedence",
    raster_method: Literal["ray_bilinear", "gradient_smooth"] = "ray_bilinear",
    min_element_height: float = 2.0,
    hmax_clip_quantile: float | None = None,
    azimuth_count: int = 36,
    z_bins: npt.ArrayLike | Sequence[float] | None = None,
    ray_step_factor: float = 1.5,
    ray_cross_step: float = 1.0,
    gradient_sigma: float = 1.0,
    tile_size: int = 2048,
    return_format: Literal["xarray", "dict"] = "xarray",
) -> xr.Dataset | dict[str, Any]:
    """Compute directional urban aerodynamic morphometrics from coregistered rasters.

    Streams raster inputs out-of-core in float32 tiles via ``rasterio.windows.Window``
    when disk paths or open ``DatasetReader`` objects are supplied, never materializing
    per-pixel 4D ``a_F(y, x, z, theta)`` tensors.

    Parameters
    ----------
    dsm : PathLike, str, rasterio.DatasetReader, or 2D numpy.ndarray
        Digital Surface Model representing ground + buildings (or building heights AGL).
        If an in-memory ``ndarray`` is passed, ``transform`` and ``crs`` are mandatory.
    cdsm : RasterInput, optional
        Canopy Digital Surface Model representing vegetation canopy heights/elevations.
        Must share exact grid alignment and CRS with ``dsm``.
    dem : RasterInput, optional
        Digital Elevation Model (bare-earth elevation). Mandatory when
        ``height_mode="asl"``; ignored with a warning if supplied with ``"agl"``.
    weights : RasterInput, optional
        Non-negative 2D spatial weight grid (e.g., eddy-covariance flux footprint)
        coregistered to ``dsm``. Normalized internally over valid pixels per zone.
    zones : geopandas.GeoDataFrame, optional
        Arbitrary evaluation polygons in the same projected CRS as ``dsm`` (silent
        reprojection is never performed; CRS mismatch raises ``GridAlignmentError``).
        If None, computes metrics over the full valid raster extent as region 0.
    transform : affine.Affine, optional
        Affine geotransform. Required when ``dsm`` is a NumPy array; inferred from
        raster metadata otherwise.
    crs : rasterio.crs.CRS, str, or int, optional
        Projected metric Coordinate Reference System (e.g., ``"EPSG:32631"``).
        Geographic CRSs (e.g., ``"EPSG:4326"``) raise ``GeographicCRSError``.
    nodata : float, optional
        Explicit nodata sentinel for in-memory arrays (in addition to NaN). Excluded
        from plan-area denominators and wall-difference stencils without DEM infilling.
    height_mode : {"agl", "asl"}, default="agl"
        Vertical datum convention. ``"asl"`` subtracts ``dem`` from ``dsm`` and
        ``cdsm``; raises ``HeightDatumError`` if ``dem`` is missing or AGL heights
        fall below -0.5 m.
    overlap_policy : {"building_precedence", "max_height", "strict_error"},
        default="building_precedence"
        Resolution rule for pixels containing both active building (DSM) and canopy
        (CDSM) elements above ``min_element_height``. Guarantees ``lambda_p <= 1.0``.
    raster_method : {"ray_bilinear", "gradient_smooth"}, default="ray_bilinear"
        Frontal area algorithm. ``"ray_bilinear"`` performs wide-step bilinear
        directional ray sweeping for both integrated ``lambda_f`` and vertical
        ``lambda_f_z`` profiles. ``"gradient_smooth"`` performs fast Gaussian-smoothed
        windward gradient projection for integrated ``lambda_f`` (vertical profiles
        omitted / set to NaN).
    min_element_height : float, default=2.0
        Minimum element height above ground (meters) to classify as a roughness element.
    hmax_clip_quantile : float, optional
        Upper quantile (e.g., ``0.995``) used to clip sparse height spikes when
        computing ``h_max``. ``h_max_raw`` and ``spike_inflation_pct`` are recorded.
    azimuth_count : int, default=36
        Number of evenly spaced wind-direction sectors over [0, 360) degrees (e.g., 36
        yields 10-degree bins clockwise from North).
    z_bins : array-like of float, optional
        Monotonic vertical bin edges in meters (e.g., ``np.arange(0, 105, 5)``) for
        ``lambda_f_z``. Ignored if ``raster_method="gradient_smooth"``.
    ray_step_factor : float, default=1.5
        Along-wind ray sampling step in pixel units (recommended 1.5–2.0 px) for
        ``raster_method="ray_bilinear"``.
    ray_cross_step : float, default=1.0
        Cross-wind ray spacing in pixel units (recommended 0.5–1.0 px).
    gradient_sigma : float, default=1.0
        Gaussian smoothing standard deviation in pixels (recommended 0.7–1.0 px) for
        ``raster_method="gradient_smooth"``.
    tile_size : int, default=2048
        Internal streaming window side length in pixels (halo computed automatically).
    return_format : {"xarray", "dict"}, default="xarray"
        Output container type. Use ``"dict"`` when optional ``[io]`` extras are absent.

    Returns
    -------
    xarray.Dataset or dict[str, Any]
        Structured morphometry output containing plan fractions, height moments,
        directional frontal area indices/profiles, zone WKB geometries, and QA flags.

    Raises
    ------
    GeographicCRSError
        If CRS is missing or geographic (angular units).
    HeightDatumError
        If ``height_mode="asl"`` lacks ``dem`` or produces invalid negative AGL values.
    GridAlignmentError
        If coregistered rasters differ in shape, affine transform, resolution, or CRS.
    OverlapConflictError
        If ``overlap_policy="strict_error"`` detects any building–canopy pixel overlap.
    """
    raise NotImplementedError(
        "compute_morphometry is not yet implemented (scheduled for Phase 1–3 TDD)."
    )


def compute_vector_morphometry(
    buildings: gpd.GeoDataFrame,
    *,
    trees: gpd.GeoDataFrame | None = None,
    height_col_bldg: str = "height_m",
    height_col_tree: str = "height_m",
    porosity_col_tree: str | None = None,
    zones: gpd.GeoDataFrame | None = None,
    weight_grid: (
        tuple[npt.NDArray[np.floating[Any]], Affine] | RasterInput | None
    ) = None,
    overlap_policy: Literal[
        "building_precedence", "max_height", "strict_error"
    ] = "building_precedence",
    min_element_height: float = 2.0,
    hmax_clip_quantile: float | None = None,
    azimuth_count: int = 36,
    z_bins: npt.ArrayLike | Sequence[float] | None = None,
    return_format: Literal["xarray", "geodataframe"] = "xarray",
) -> xr.Dataset | gpd.GeoDataFrame:
    """Compute exact analytical urban morphometrics from 2.5D vector footprints.

    Integrates windward facade projections directly over oriented polygon exterior
    and interior ring edges, achieving 0.00% staircasing error at all wind azimuths.

    Parameters
    ----------
    buildings : geopandas.GeoDataFrame
        2.5D building footprint polygons in a projected metric CRS.
    trees : geopandas.GeoDataFrame, optional
        2.5D tree crown polygons in the same projected CRS as ``buildings``.
    height_col_bldg : str, default="height_m"
        Numeric column in ``buildings`` giving element height AGL in meters.
    height_col_tree : str, default="height_m"
        Numeric column in ``trees`` giving crown top height AGL in meters.
    porosity_col_tree : str, optional
        Optional column in ``trees`` supplying per-feature 3D aerodynamic porosity
        in [0.0, 1.0]. Area-weighted mean porosity is exported as ``porosity_eff``.
    zones : geopandas.GeoDataFrame, optional
        Evaluation polygons defining plan area denominators ``A_T``. If None, uses the
        bounding envelope of input geometries (or the valid extent of ``weight_grid``).
    weight_grid : tuple[ndarray, Affine] or RasterInput, optional
        External 2D spatial weight grid (e.g., flux-tower footprint) sampled over
        polygon centroids/intersections to weight plan, frontal, and height statistics.
    overlap_policy : {"building_precedence", "max_height", "strict_error"},
        default="building_precedence"
        Exact Shapely 2.x overlay rule resolving building–tree intersections so total
        plan area fraction never exceeds 1.0.
    min_element_height : float, default=2.0
        Minimum polygon height in meters for inclusion.
    hmax_clip_quantile : float, optional
        Optional plan-area-weighted upper quantile (e.g., ``0.995``) for clipping
        outlier ``h_max`` values.
    azimuth_count : int, default=36
        Number of wind-direction sectors over [0, 360) degrees.
    z_bins : array-like of float, optional
        Vertical bin edges in meters for exact analytical ``lambda_f_z`` accumulation.
    return_format : {"xarray", "geodataframe"}, default="xarray"
        Return an ``xarray.Dataset`` (preserving 3D profiles and ``geometry_wkb``)
        or a ``geopandas.GeoDataFrame`` with zone geometries and scalar/list columns.

    Returns
    -------
    xarray.Dataset or geopandas.GeoDataFrame
        Exact analytical morphometry metrics, directional profiles, and diagnostics.

    Raises
    ------
    GeographicCRSError
        If vector layers use a geographic or undefined CRS.
    GridAlignmentError
        If ``buildings``, ``trees``, ``zones``, or ``weight_grid`` have mismatched CRSs.
    OverlapConflictError
        If ``overlap_policy="strict_error"`` detects building/tree overlap.
    """
    raise NotImplementedError(
        "compute_vector_morphometry is not yet implemented (scheduled for Phase 3 TDD)."
    )


def compute_roughness(
    morphometry: xr.Dataset | gpd.GeoDataFrame | dict[str, Any],
    *,
    method: Literal[
        "kent", "kanda", "macdonald", "raupach", "millward_hopkins"
    ] = "kent",
    kent_base: Literal["kanda", "macdonald"] = "kanda",
    drag_curve: Literal["guan2000", "guan2003"] = "guan2003",
    porosity: float | dict[str, float] = 0.4,
    porosity_type: Literal["p3d", "p2d"] = "p3d",
    p2d_exponent: float = 0.40,
    cd_building: float = 1.2,
    alpha: float = 4.43,
    beta: float = 1.0,
    kappa: float = 0.40,
    hmax_clip_quantile: float | None = None,
    reference_height: float | None = None,
) -> xr.Dataset | dict[str, Any]:
    """Compute aerodynamic roughness length (z0) and displacement height (zd).

    Operates standalone on pre-computed morphometrics from ``compute_morphometry()``,
    ``compute_vector_morphometry()``, or a user-supplied dictionary of scalar/array
    morphometric variables.

    Parameters
    ----------
    morphometry : xarray.Dataset, geopandas.GeoDataFrame, or dict[str, Any]
        Pre-computed morphometrics containing at minimum ``lambda_p``, ``lambda_f``,
        and ``h_mean`` (plus ``h_std`` and ``h_max`` for Kanda/Kent/Millward-Hopkins,
        and ``lambda_p_veg`` / ``lambda_f_veg`` for Kent porous vegetation).
    method : {"kent", "kanda", "macdonald", "raupach", "millward_hopkins"},
        default="kent"
        Aerodynamic parameterization model.
    kent_base : {"kanda", "macdonald"}, default="kanda"
        Underlying bluff-body formulation adapted for porous vegetation when
        ``method="kent"``.
    drag_curve : {"guan2000", "guan2003"}, default="guan2003"
        Porous-vegetation drag curve ``C_Dv(P_3D)``. Defaults to monotonic
        ``"guan2003"``; ``"guan2000"`` emits ``DomainBoundWarning`` if ``P_3D > 0.85``.
    porosity : float or dict[str, float], default=0.4
        Vegetation porosity in [0.0, 1.0] (0.0 = solid, 1.0 = fully open; typical
        P_3D is 0.2 leaf-on, 0.4 transition, 0.6 leaf-off). Accepts a scalar float
        or a mapping by class (e.g., ``{"evergreen": 0.2, "deciduous": 0.6}``).
    porosity_type : {"p3d", "p2d"}, default="p3d"
        Whether ``porosity`` represents 3D aerodynamic porosity (``"p3d"``) or 2D
        optical porosity (``"p2d"``, converted via ``P_3D = P_2D ** p2d_exponent``).
    p2d_exponent : float, default=0.40
        Conversion exponent from 2D optical to 3D aerodynamic porosity (0.40 per
        Guan et al. 2003; 0.36 per Grant & Nickling 1998).
    cd_building : float, default=1.2
        Solid building drag coefficient ``C_Db``.
    alpha : float, default=4.43
        Macdonald displacement-height convexity constant (4.43 staggered; 3.59 square).
    beta : float, default=1.0
        Macdonald drag correction coefficient (1.0 staggered; 0.55 square).
    kappa : float, default=0.40
        von Karman constant.
    hmax_clip_quantile : float, optional
        If provided and raw height distribution metadata are present in ``morphometry``,
        re-evaluates clipped ``h_max``; otherwise validates against pre-clipped
        ``h_max`` and triggers ``SpikeInflationWarning`` when raw outliers shift
        Kanda ``zd`` > 5%.
    reference_height : float, optional
        Sensor or lowest atmospheric model level height (meters AGL). If supplied and
        ``reference_height <= 2.5 * h_mean`` (or ``reference_height <= zd``), sets
        ``rsl_warning=True`` and emits ``RoughnessSublayerWarning``.

    Returns
    -------
    xarray.Dataset or dict[str, Any]
        Copy of input morphometrics enriched with ``z0``, ``zd``, ``cd_veg``,
        ``lambda_p_eff``, ``lambda_f_eff``, and diagnostic QA flags.
    """
    raise NotImplementedError(
        "compute_roughness is not yet implemented (scheduled for Phase 2 TDD)."
    )
