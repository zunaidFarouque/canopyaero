"""Top-level orchestration facade for io_validate, geometry, roughness, and export."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal, overload

import numpy as np
import numpy.typing as npt
from affine import Affine
from rasterio.crs import CRS

from canopyaero.export.geoparquet_adapter import (
    _import_geopandas,
    _safe_row_nanmean,
    dict_to_geodataframe,
)
from canopyaero.export.xarray_adapter import (
    _import_xarray,
    attach_roughness_to_dataset,
    to_xarray,
)
from canopyaero.geometry import (
    MorphometryResult,
    accumulate_raster_morphometry,
    compute_vector_morphometry_core,
)
from canopyaero.io_validate.exceptions import (
    CanopyAeroError,
    DomainBoundWarning,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
)
from canopyaero.io_validate.inputs import RasterInput, WeightGridInput
from canopyaero.roughness import RoughnessMethod, solve_kanda, solve_roughness
from canopyaero.roughness.drag_curves import DragCurveName, PorosityType
from canopyaero.roughness.kent import KentBaseMethod

if TYPE_CHECKING:
    import geopandas as gpd
    import xarray as xr

_DEFAULT_POROSITY: Final[float] = 0.4


def _is_xarray_dataset(obj: Any) -> bool:
    return (
        hasattr(obj, "data_vars")
        and hasattr(obj, "coords")
        and hasattr(obj, "sizes")
        and hasattr(obj, "copy")
    )


def _is_geodataframe(obj: Any) -> bool:
    return (
        hasattr(obj, "geometry")
        and hasattr(obj, "columns")
        and hasattr(obj, "copy")
        and hasattr(obj, "to_parquet")
    )


def _extract_gdf_array(gdf: Any, col: str) -> npt.NDArray[np.float64] | None:
    """Extract 1D scalar or 2D list-packed directional column from a GeoDataFrame."""
    if col not in gdf.columns:
        return None
    series = gdf[col]
    first_valid = next((v for v in series.tolist() if v is not None), None)
    if isinstance(first_valid, (list, tuple, np.ndarray)):
        return np.asarray(
            [np.asarray(row, dtype=np.float64) for row in series.tolist()],
            dtype=np.float64,
        )
    return np.asarray(series.to_numpy(), dtype=np.float64)


def _extract_morphometry_fields(
    morphometry: xr.Dataset | gpd.GeoDataFrame | MorphometryResult | Mapping[str, Any],
) -> tuple[Literal["xarray", "geodataframe", "dict"], dict[str, Any]]:
    """Normalize supported morphometry containers into a plain extraction dict."""
    if isinstance(morphometry, MorphometryResult):
        return "dict", morphometry.to_dict()
    if _is_xarray_dataset(morphometry):
        ds_obj: Any = morphometry
        fields: dict[str, Any] = {str(k): ds_obj[k].values for k in ds_obj.data_vars}
        return "xarray", fields
    if _is_geodataframe(morphometry):
        candidate_cols = (
            "lambda_p",
            "lambda_p_bldg",
            "lambda_p_veg",
            "lambda_f",
            "lambda_f_bldg",
            "lambda_f_veg",
            "h_mean",
            "h_bldg_mean",
            "h_veg_mean",
            "h_std",
            "h_max",
            "h_max_raw",
            "h_p995",
            "porosity_eff",
        )
        gdf_fields: dict[str, Any] = {}
        for col in candidate_cols:
            arr = _extract_gdf_array(morphometry, col)
            if arr is not None:
                gdf_fields[col] = arr
        return "geodataframe", gdf_fields
    if isinstance(morphometry, Mapping):
        return "dict", dict(morphometry)
    raise CanopyAeroError(
        "compute_roughness() expects xarray.Dataset, geopandas.GeoDataFrame, "
        f"MorphometryResult, or dict; got {type(morphometry).__name__}."
    )


def _reduce_regional_bool(val: bool | npt.NDArray[np.bool_], target_ndim: int) -> Any:
    """Reduce 2D (region, azimuth) QA bool arrays to 1D (region,) per Blueprint."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    arr = np.asarray(val, dtype=np.bool_)
    if target_ndim == 1 and arr.ndim == 2:
        return np.any(arr, axis=-1)
    return arr


def _reduce_regional_float_max(
    val: float | npt.NDArray[np.float64], target_ndim: int
) -> Any:
    """Reduce 2D (region, azimuth) spike_inflation_pct to 1D (region,) safely."""
    if isinstance(val, (float, int, np.floating)):
        return float(val)
    arr = np.asarray(val, dtype=np.float64)
    if target_ndim == 1 and arr.ndim == 2:
        out = np.full(arr.shape[0], np.nan, dtype=np.float64)
        for i in range(arr.shape[0]):
            finite = arr[i][np.isfinite(arr[i])]
            if finite.size > 0:
                out[i] = float(np.max(finite))
        return out
    return arr


def _reduce_regional_constant_if_uniform(
    val: float | npt.NDArray[np.float64] | None,
    target_ndim: int,
) -> Any:
    """Collapse 2D (region, azimuth) array to 1D (region,) when azimuth-invariant."""
    if val is None or isinstance(val, (float, int, np.floating)):
        return val
    arr = np.asarray(val, dtype=np.float64)
    if target_ndim == 1 and arr.ndim == 2 and arr.shape[1] > 0:
        first = arr[:, :1]
        same = np.all(np.isclose(arr, first, rtol=1e-12, atol=1e-12, equal_nan=True))
        if bool(same):
            return arr[:, 0].copy()
    return arr


@overload
def compute_morphometry(
    dsm: RasterInput,
    *,
    cdsm: RasterInput | None = ...,
    dem: RasterInput | None = ...,
    weights: RasterInput | None = ...,
    zones: gpd.GeoDataFrame | None = ...,
    transform: Affine | None = ...,
    crs: CRS | str | int | None = ...,
    nodata: float | None = ...,
    height_mode: Literal["agl", "asl"] = ...,
    overlap_policy: Literal["building_precedence", "max_height", "strict_error"] = ...,
    raster_method: Literal["ray_bilinear", "gradient_smooth"] = ...,
    min_element_height: float = ...,
    hmax_clip_quantile: float | None = ...,
    azimuth_count: int = ...,
    z_bins: npt.ArrayLike | Sequence[float] | None = ...,
    ray_step_factor: float = ...,
    ray_cross_step: float = ...,
    gradient_sigma: float = ...,
    tile_size: int = ...,
    return_format: Literal["xarray"] = ...,
) -> xr.Dataset: ...


@overload
def compute_morphometry(
    dsm: RasterInput,
    *,
    cdsm: RasterInput | None = ...,
    dem: RasterInput | None = ...,
    weights: RasterInput | None = ...,
    zones: gpd.GeoDataFrame | None = ...,
    transform: Affine | None = ...,
    crs: CRS | str | int | None = ...,
    nodata: float | None = ...,
    height_mode: Literal["agl", "asl"] = ...,
    overlap_policy: Literal["building_precedence", "max_height", "strict_error"] = ...,
    raster_method: Literal["ray_bilinear", "gradient_smooth"] = ...,
    min_element_height: float = ...,
    hmax_clip_quantile: float | None = ...,
    azimuth_count: int = ...,
    z_bins: npt.ArrayLike | Sequence[float] | None = ...,
    ray_step_factor: float = ...,
    ray_cross_step: float = ...,
    gradient_sigma: float = ...,
    tile_size: int = ...,
    return_format: Literal["dict"],
) -> dict[str, Any]: ...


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

    Streams GeoTIFF or ``rasterio.DatasetReader`` inputs out-of-core in ``float32``
    windows. Works with zero optional ``[io]`` dependencies when
    ``return_format="dict"``. Validates optional ``xarray`` availability before
    streaming when ``return_format="xarray"``.
    """
    if return_format not in ("xarray", "dict"):
        raise CanopyAeroError(
            f"Unsupported return_format {return_format!r}. Expected 'xarray' or 'dict'."
        )
    if return_format == "xarray":
        _import_xarray(feature='compute_morphometry(..., return_format="xarray")')
    if dsm is None:
        raise CanopyAeroError("dsm is required and cannot be None.")

    morpho_res: MorphometryResult = accumulate_raster_morphometry(
        dsm=dsm,
        cdsm=cdsm,
        dem=dem,
        weights=weights,
        zones=zones,
        transform=transform,
        crs=crs,
        nodata=nodata,
        height_mode=height_mode,
        overlap_policy=overlap_policy,
        raster_method=raster_method,
        min_element_height=min_element_height,
        hmax_clip_quantile=hmax_clip_quantile,
        azimuth_count=azimuth_count,
        z_bins=z_bins,
        ray_step_factor=ray_step_factor,
        ray_cross_step=ray_cross_step,
        gradient_sigma=gradient_sigma,
        tile_size=tile_size,
    )
    payload = morpho_res.to_dict()
    if return_format == "dict":
        return payload
    return to_xarray(payload)


@overload
def compute_vector_morphometry(
    buildings: gpd.GeoDataFrame,
    *,
    trees: gpd.GeoDataFrame | None = ...,
    height_col_bldg: str = ...,
    height_col_tree: str = ...,
    porosity_col_tree: str | None = ...,
    zones: gpd.GeoDataFrame | None = ...,
    weight_grid: WeightGridInput | None = ...,
    overlap_policy: Literal["building_precedence", "max_height", "strict_error"] = ...,
    min_element_height: float = ...,
    hmax_clip_quantile: float | None = ...,
    azimuth_count: int = ...,
    z_bins: npt.ArrayLike | Sequence[float] | None = ...,
    return_format: Literal["xarray"] = ...,
) -> xr.Dataset: ...


@overload
def compute_vector_morphometry(
    buildings: gpd.GeoDataFrame,
    *,
    trees: gpd.GeoDataFrame | None = ...,
    height_col_bldg: str = ...,
    height_col_tree: str = ...,
    porosity_col_tree: str | None = ...,
    zones: gpd.GeoDataFrame | None = ...,
    weight_grid: WeightGridInput | None = ...,
    overlap_policy: Literal["building_precedence", "max_height", "strict_error"] = ...,
    min_element_height: float = ...,
    hmax_clip_quantile: float | None = ...,
    azimuth_count: int = ...,
    z_bins: npt.ArrayLike | Sequence[float] | None = ...,
    return_format: Literal["geodataframe"],
) -> gpd.GeoDataFrame: ...


def compute_vector_morphometry(
    buildings: gpd.GeoDataFrame,
    *,
    trees: gpd.GeoDataFrame | None = None,
    height_col_bldg: str = "height_m",
    height_col_tree: str = "height_m",
    porosity_col_tree: str | None = None,
    zones: gpd.GeoDataFrame | None = None,
    weight_grid: WeightGridInput | None = None,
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

    Preserves area-and-weight-averaged ``porosity_eff`` when ``porosity_col_tree``
    is supplied so downstream ``compute_roughness()`` consumes per-zone tree porosity
    seamlessly.
    """
    if return_format not in ("xarray", "geodataframe"):
        raise CanopyAeroError(
            f"Unsupported return_format {return_format!r}. "
            "Expected 'xarray' or 'geodataframe'."
        )
    if return_format == "xarray":
        _import_xarray(
            feature='compute_vector_morphometry(..., return_format="xarray")'
        )
    else:
        _import_geopandas(
            feature='compute_vector_morphometry(..., return_format="geodataframe")'
        )
    if buildings is None:
        raise CanopyAeroError("buildings is required and cannot be None.")

    morpho_res: MorphometryResult = compute_vector_morphometry_core(
        buildings=buildings,
        trees=trees,
        height_col_bldg=height_col_bldg,
        height_col_tree=height_col_tree,
        porosity_col_tree=porosity_col_tree,
        zones=zones,
        weight_grid=weight_grid,
        overlap_policy=overlap_policy,
        min_element_height=min_element_height,
        hmax_clip_quantile=hmax_clip_quantile,
        azimuth_count=azimuth_count,
        z_bins=z_bins,
    )
    payload = morpho_res.to_dict()
    if return_format == "xarray":
        return to_xarray(payload)
    return dict_to_geodataframe(payload, zones=zones)


@overload
def compute_roughness(
    morphometry: xr.Dataset,
    *,
    method: RoughnessMethod = ...,
    kent_base: KentBaseMethod = ...,
    drag_curve: DragCurveName = ...,
    porosity: float | npt.NDArray[np.float64] | Mapping[str, float] | None = ...,
    porosity_type: PorosityType = ...,
    p2d_exponent: float = ...,
    cd_building: float = ...,
    alpha: float = ...,
    beta: float = ...,
    kappa: float = ...,
    hmax_clip_quantile: float | None = ...,
    reference_height: float | None = ...,
) -> xr.Dataset: ...


@overload
def compute_roughness(
    morphometry: MorphometryResult | Mapping[str, Any],
    *,
    method: RoughnessMethod = ...,
    kent_base: KentBaseMethod = ...,
    drag_curve: DragCurveName = ...,
    porosity: float | npt.NDArray[np.float64] | Mapping[str, float] | None = ...,
    porosity_type: PorosityType = ...,
    p2d_exponent: float = ...,
    cd_building: float = ...,
    alpha: float = ...,
    beta: float = ...,
    kappa: float = ...,
    hmax_clip_quantile: float | None = ...,
    reference_height: float | None = ...,
) -> dict[str, Any]: ...


@overload
def compute_roughness(
    morphometry: gpd.GeoDataFrame,
    *,
    method: RoughnessMethod = ...,
    kent_base: KentBaseMethod = ...,
    drag_curve: DragCurveName = ...,
    porosity: float | npt.NDArray[np.float64] | Mapping[str, float] | None = ...,
    porosity_type: PorosityType = ...,
    p2d_exponent: float = ...,
    cd_building: float = ...,
    alpha: float = ...,
    beta: float = ...,
    kappa: float = ...,
    hmax_clip_quantile: float | None = ...,
    reference_height: float | None = ...,
) -> gpd.GeoDataFrame: ...


def compute_roughness(
    morphometry: xr.Dataset | gpd.GeoDataFrame | MorphometryResult | Mapping[str, Any],
    *,
    method: RoughnessMethod = "kent",
    kent_base: KentBaseMethod = "kanda",
    drag_curve: DragCurveName = "guan2003",
    porosity: float | npt.NDArray[np.float64] | Mapping[str, float] | None = None,
    porosity_type: PorosityType = "p3d",
    p2d_exponent: float = 0.40,
    cd_building: float = 1.2,
    alpha: float = 4.43,
    beta: float = 1.0,
    kappa: float = 0.40,
    hmax_clip_quantile: float | None = None,
    reference_height: float | None = None,
) -> xr.Dataset | gpd.GeoDataFrame | dict[str, Any]:
    """Compute aerodynamic roughness length (z0), displacement height (zd), and QA.

    Never mutates ``morphometry``. Evaluates aerodynamic ``zd`` using ``h_max`` (raw
    or clipped) while unconditionally computing Kanda ``spike_inflation_pct`` and
    emitting ``SpikeInflationWarning`` comparing ``h_max_raw`` against ``h_p995``
    whenever present. When ``porosity is None``, automatically preserves
    ``morphometry["porosity_eff"]`` if present (sanitizing zero-vegetation NaN slots)
    and otherwise defaults to ``0.4``.
    """
    if method not in ("kent", "kanda", "macdonald", "raupach", "millward_hopkins"):
        raise CanopyAeroError(f"Unknown roughness method {method!r}.")

    kind, fields = _extract_morphometry_fields(morphometry)

    if "h_mean" not in fields or fields["h_mean"] is None:
        raise CanopyAeroError("morphometry is missing required field 'h_mean'.")
    h_mean = fields["h_mean"]
    h_std = fields.get("h_std", 0.0)
    if h_std is None:
        h_std = 0.0

    h_mean_arr = np.asarray(h_mean, dtype=np.float64)
    target_regional_ndim = 1 if h_mean_arr.ndim >= 1 else 0

    if method == "kent":
        lp_in = fields.get("lambda_p_bldg", fields.get("lambda_p"))
        lf_in = fields.get("lambda_f_bldg", fields.get("lambda_f"))
        if lp_in is None or lf_in is None:
            raise CanopyAeroError(
                "method='kent' requires 'lambda_p_bldg'/'lambda_p' "
                "and 'lambda_f_bldg'/'lambda_f'."
            )
        lp_veg_in = fields.get("lambda_p_veg", 0.0)
        lf_veg_in = fields.get("lambda_f_veg", 0.0)
        if lp_veg_in is None:
            lp_veg_in = 0.0
        if lf_veg_in is None:
            lf_veg_in = 0.0
    elif method == "raupach":
        lp_in = fields.get("lambda_p", 0.0)
        lf_in = fields.get("lambda_f")
        if lf_in is None:
            raise CanopyAeroError("method='raupach' requires 'lambda_f'.")
        lp_veg_in, lf_veg_in = 0.0, 0.0
    else:
        lp_in = fields.get("lambda_p")
        lf_in = fields.get("lambda_f")
        if lp_in is None or lf_in is None:
            raise CanopyAeroError(
                f"method={method!r} requires 'lambda_p' and 'lambda_f'."
            )
        lp_veg_in, lf_veg_in = 0.0, 0.0

    h_max_stored = fields.get("h_max")
    h_max_raw = fields.get("h_max_raw")
    h_p995 = fields.get("h_p995")
    updated_h_max: npt.NDArray[np.float64] | None = None

    if hmax_clip_quantile is not None:
        if not (0.0 < hmax_clip_quantile <= 1.0):
            raise CanopyAeroError(
                f"hmax_clip_quantile must lie in (0.0, 1.0]; got {hmax_clip_quantile}."
            )
        if abs(hmax_clip_quantile - 0.995) <= 1e-9:
            if h_p995 is None:
                raise CanopyAeroError(
                    "hmax_clip_quantile=0.995 requested in compute_roughness(), "
                    "but 'h_p995' is not present in morphometry. Pass "
                    "hmax_clip_quantile during compute_morphometry() or "
                    "compute_vector_morphometry()."
                )
            h_max_eval: Any = h_p995
            updated_h_max = np.asarray(h_p995, dtype=np.float64).copy()
        elif abs(hmax_clip_quantile - 1.0) <= 1e-9:
            h_max_eval = (
                h_max_raw
                if h_max_raw is not None
                else (h_max_stored if h_max_stored is not None else h_mean)
            )
            updated_h_max = np.asarray(h_max_eval, dtype=np.float64).copy()
        else:
            raise CanopyAeroError(
                f"Arbitrary post-streaming hmax_clip_quantile={hmax_clip_quantile} "
                "cannot be recomputed after streaming finished (only 0.995 via stored "
                "'h_p995' or 1.0 via 'h_max_raw' is supported). Pass "
                "hmax_clip_quantile directly to compute_morphometry() or "
                "compute_vector_morphometry()."
            )
    else:
        h_max_eval = h_max_stored if h_max_stored is not None else h_mean

    preserved_porosity_eff: Any = None
    porosity_for_solver: Any
    if porosity is None:
        stored_p_eff = fields.get("porosity_eff")
        if (
            stored_p_eff is not None
            and not isinstance(lp_veg_in, Mapping)
            and not isinstance(lf_veg_in, Mapping)
        ):
            preserved_porosity_eff = np.asarray(stored_p_eff, dtype=np.float64).copy()
            p_arr = preserved_porosity_eff.copy()
            lp_v_arr = np.asarray(lp_veg_in, dtype=np.float64)
            lf_v_arr = np.asarray(lf_veg_in, dtype=np.float64)
            no_lf_veg = (
                np.all(lf_v_arr == 0.0, axis=-1)
                if lf_v_arr.ndim == 2
                else (lf_v_arr == 0.0)
            )
            zero_veg_nan = np.isnan(p_arr) & (lp_v_arr == 0.0) & no_lf_veg
            p_arr = np.where(zero_veg_nan, _DEFAULT_POROSITY, p_arr)
            porosity_for_solver = p_arr
        else:
            porosity_for_solver = _DEFAULT_POROSITY
    else:
        porosity_for_solver = porosity

    uses_kanda = method == "kanda" or (method == "kent" and kent_base == "kanda")
    evaluate_p995_seam = uses_kanda and (h_p995 is not None) and (h_max_raw is not None)

    rres = solve_roughness(
        lambda_p=lp_in,
        lambda_f=lf_in,
        h_mean=h_mean,
        method=method,
        h_std=h_std,
        h_max=h_max_eval,
        h_max_raw=None if evaluate_p995_seam else h_max_raw,
        lambda_p_veg=lp_veg_in,
        lambda_f_veg=lf_veg_in,
        h_veg=None,
        kent_base=kent_base,
        drag_curve=drag_curve,
        porosity=porosity_for_solver,
        porosity_type=porosity_type,
        p2d_exponent=p2d_exponent,
        alpha=alpha,
        beta=beta,
        cd_b=cd_building,
        kappa=kappa,
        reference_height=reference_height,
    )

    spike_pct_raw: Any = rres.spike_inflation_pct
    if uses_kanda and h_p995 is not None and h_max_raw is not None:
        lp_for_kanda = (
            rres.lambda_p_eff
            if (method == "kent" and rres.lambda_p_eff is not None)
            else lp_in
        )
        lf_for_kanda = (
            rres.lambda_f_eff
            if (method == "kent" and rres.lambda_f_eff is not None)
            else lf_in
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SpikeInflationWarning)
            warnings.simplefilter("ignore", DomainBoundWarning)
            warnings.simplefilter("ignore", RoughnessSublayerWarning)
            _, _, kdiag = solve_kanda(
                lp_for_kanda,
                lf_for_kanda,
                h_mean,
                h_std,
                h_p995,
                h_max_raw=h_max_raw,
                alpha=alpha,
                beta=beta,
                cd_b=cd_building,
                kappa=kappa,
            )
        spike_pct_raw = kdiag.spike_inflation_pct
        for w in caught:
            if issubclass(w.category, SpikeInflationWarning):
                warnings.warn(str(w.message), SpikeInflationWarning, stacklevel=2)

    out_vars: dict[str, Any] = {
        "z0": rres.z0,
        "zd": rres.zd,
        "rsl_warning": _reduce_regional_bool(rres.rsl_warning, target_regional_ndim),
        "kanda_clamped": _reduce_regional_bool(
            rres.kanda_clamped, target_regional_ndim
        ),
        "domain_bound_flagged": _reduce_regional_bool(
            rres.domain_bound_flagged, target_regional_ndim
        ),
        "zero_element_flag": _reduce_regional_bool(
            rres.zero_element_flag, target_regional_ndim
        ),
        "spike_inflation_pct": _reduce_regional_float_max(
            spike_pct_raw, target_regional_ndim
        ),
    }

    if method == "kent":
        out_vars["lambda_p_eff"] = _reduce_regional_constant_if_uniform(
            rres.lambda_p_eff, target_regional_ndim
        )
        out_vars["lambda_f_eff"] = rres.lambda_f_eff
        out_vars["cd_veg"] = _reduce_regional_constant_if_uniform(
            rres.cd_veg, target_regional_ndim
        )
        out_vars["porosity_eff"] = (
            preserved_porosity_eff
            if preserved_porosity_eff is not None
            else _reduce_regional_constant_if_uniform(
                rres.porosity_eff, target_regional_ndim
            )
        )

    if kind == "xarray":
        return attach_roughness_to_dataset(
            morphometry,  # type: ignore[arg-type]
            out_vars,
            updated_h_max=updated_h_max,
        )

    if kind == "geodataframe":
        gdf_out: Any = morphometry.copy(deep=True)  # type: ignore[union-attr]
        if updated_h_max is not None:
            gdf_out["h_max"] = updated_h_max
        for key, val in out_vars.items():
            if val is None:
                continue
            arr = np.asarray(val)
            if arr.ndim == 2:
                arr_f64 = np.asarray(arr, dtype=np.float64)
                gdf_out[f"{key}_mean"] = _safe_row_nanmean(arr_f64)
                gdf_out[key] = [row.tolist() for row in arr_f64]
            else:
                gdf_out[key] = arr
        return gdf_out

    base_dict: dict[str, Any] = {
        k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in fields.items()
    }
    if updated_h_max is not None:
        base_dict["h_max"] = (
            float(updated_h_max.item())
            if target_regional_ndim == 0 and updated_h_max.ndim == 0
            else updated_h_max
        )
    for key, val in out_vars.items():
        if val is not None:
            base_dict[key] = val.copy() if isinstance(val, np.ndarray) else val
    return base_dict
