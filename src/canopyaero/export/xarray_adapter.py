"""CF-1.12 annotated xarray.Dataset adapter for CanopyAero outputs."""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
import numpy.typing as npt

from canopyaero.io_validate.exceptions import CanopyAeroError

if TYPE_CHECKING:
    import xarray as xr
    from rasterio.crs import CRS

_IO_INSTALL_HINT: Final[str] = (
    'Optional [io] dependency "{pkg}" is required for {feature}. '
    'Install it with: pip install "canopyaero[io]"'
)

_FLOAT32_PROFILE_VARS: Final[frozenset[str]] = frozenset(
    {"lambda_f_z", "lambda_f_z_bldg", "lambda_f_z_veg"}
)

_BOOL_QA_VARS: Final[frozenset[str]] = frozenset(
    {"rsl_warning", "kanda_clamped", "domain_bound_flagged", "zero_element_flag"}
)

# Strictly ONLY z0 ("surface_roughness_length") and h_veg_mean ("canopy_height")
# carry official CF standard_name attributes.
_VAR_ATTRS: Final[dict[str, dict[str, Any]]] = {
    "z0": {
        "standard_name": "surface_roughness_length",
        "long_name": "aerodynamic_roughness_length_for_momentum",
        "units": "m",
        "valid_min": 0.0,
    },
    "zd": {
        "long_name": "zero_plane_displacement_height",
        "units": "m",
        "valid_min": 0.0,
    },
    "lambda_p": {
        "long_name": "total_plan_area_fraction",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "lambda_p_bldg": {
        "long_name": "building_plan_area_fraction",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "lambda_p_veg": {
        "long_name": "vegetation_plan_area_fraction",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "lambda_p_eff": {
        "long_name": "porosity_adjusted_effective_plan_area_fraction",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "lambda_f": {
        "long_name": "total_directional_frontal_area_index",
        "units": "1",
        "valid_min": 0.0,
    },
    "lambda_f_bldg": {
        "long_name": "building_directional_frontal_area_index",
        "units": "1",
        "valid_min": 0.0,
    },
    "lambda_f_veg": {
        "long_name": "solid_equivalent_vegetation_frontal_area_index",
        "units": "1",
        "valid_min": 0.0,
    },
    "lambda_f_eff": {
        "long_name": "drag_weighted_effective_frontal_area_index",
        "units": "1",
        "valid_min": 0.0,
    },
    "lambda_f_z": {
        "long_name": "total_vertical_frontal_area_density_profile",
        "units": "m-1",
        "valid_min": np.float32(0.0),
    },
    "lambda_f_z_bldg": {
        "long_name": "vertical_building_frontal_area_density_profile",
        "units": "m-1",
        "valid_min": np.float32(0.0),
    },
    "lambda_f_z_veg": {
        "long_name": "vertical_vegetation_frontal_area_density_profile",
        "units": "m-1",
        "valid_min": np.float32(0.0),
    },
    "h_mean": {
        "long_name": "mean_roughness_element_height_agl",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_bldg_mean": {
        "long_name": "mean_building_height_agl",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_veg_mean": {
        "standard_name": "canopy_height",
        "long_name": "mean_vegetation_canopy_height_agl",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_std": {
        "long_name": "standard_deviation_of_roughness_element_heights",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_max": {
        "long_name": "maximum_roughness_element_height_post_clipping",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_max_raw": {
        "long_name": "unclipped_raw_maximum_roughness_element_height",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_p995": {
        "long_name": "p99_5_roughness_element_height_agl",
        "units": "m",
        "valid_min": 0.0,
    },
    "h_aw": {
        "long_name": "plan_area_weighted_mean_element_height",
        "units": "m",
        "valid_min": 0.0,
    },
    "cd_veg": {
        "long_name": "effective_porous_vegetation_drag_coefficient",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.2,
    },
    "porosity_eff": {
        "long_name": "effective_3d_aerodynamic_vegetation_porosity",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "overlap_fraction": {
        "long_name": "fraction_of_valid_zone_with_building_canopy_overlap",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "nodata_fraction": {
        "long_name": "fraction_of_zone_excluded_due_to_nodata",
        "units": "1",
        "valid_min": 0.0,
        "valid_max": 1.0,
    },
    "spike_inflation_pct": {
        "long_name": "percentage_shift_in_kanda_zd_from_raw_h_max_relative_to_p995",
        "units": "percent",
    },
    "rsl_warning": {
        "long_name": "roughness_sublayer_breakdown_warning_flag",
    },
    "kanda_clamped": {
        "long_name": "kanda_domain_clamping_flag",
    },
    "domain_bound_flagged": {
        "long_name": "solver_domain_bound_exceedance_flag",
    },
    "zero_element_flag": {
        "long_name": "zero_active_roughness_elements_flag",
    },
}

_KNOWN_COORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "region",
        "region_ids",
        "geometry_wkb",
        "azimuth",
        "azimuths",
        "z_mid",
        "z_bounds",
        "z_bin_edges",
        "crs_wkt",
    }
)


def _import_xarray(feature: str = "to_xarray()") -> Any:
    """Lazy-import xarray with an actionable pip install hint."""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            _IO_INSTALL_HINT.format(pkg="xarray", feature=feature)
        ) from exc
    return xr


def _get_package_version() -> str:
    """Resolve installed canopyaero version via stdlib metadata."""
    try:
        return importlib.metadata.version("canopyaero")
    except importlib.metadata.PackageNotFoundError:
        return "1.0.0"


def _encode_wkb_to_unicode_hex(
    wkb_seq: Any,
) -> npt.NDArray[np.str_]:
    """Encode raw WKB bytes or hex strings into fixed-width Unicode hex (<U*)."""
    hex_list: list[str] = []
    for item in wkb_seq:
        if isinstance(item, bytes | bytearray | memoryview):
            hex_list.append(bytes(item).hex())
        elif isinstance(item, str):
            bytes.fromhex(item)
            hex_list.append(item.lower())
        else:
            raise CanopyAeroError(
                f"Unsupported geometry_wkb entry type {type(item).__name__}; "
                "expected bytes or hex str."
            )
    if not hex_list:
        return np.array([], dtype="U1")
    max_len = max(len(s) for s in hex_list)
    return np.array(hex_list, dtype=f"U{max(1, max_len)}")


def _normalize_region_coord(region_raw: Any, n_regions: int) -> npt.NDArray[Any]:
    """Normalize region IDs to int64 or fixed-width Unicode (<U*)."""
    if region_raw is None:
        return np.arange(n_regions, dtype=np.int64)
    items = list(region_raw)
    if len(items) != n_regions:
        raise CanopyAeroError(
            f"region_ids length ({len(items)}) does not match "
            f"array region axis ({n_regions})."
        )
    if all(isinstance(v, int | np.integer) and not isinstance(v, bool) for v in items):
        return np.asarray(items, dtype=np.int64)
    str_items = [str(v) for v in items]
    max_len = max((len(s) for s in str_items), default=1)
    return np.asarray(str_items, dtype=f"U{max(1, max_len)}")


def _extract_crs_wkt(crs: CRS | str | None, results: dict[str, Any]) -> str:
    """Resolve WKT CRS string from explicit crs argument or results['crs_wkt']."""
    if crs is not None:
        if hasattr(crs, "to_wkt"):
            return str(crs.to_wkt())
        return str(crs)
    raw = results.get("crs_wkt")
    return "" if raw is None else str(raw)


def _infer_dimensions(
    name: str,
    arr: npt.NDArray[Any],
    n_regions: int,
    n_azimuths: int | None,
    n_zbins: int | None,
) -> tuple[str, ...]:
    """Infer CF dimension tuple from array rank and validate against coordinates."""
    if arr.ndim == 1:
        if arr.shape[0] != n_regions:
            raise CanopyAeroError(
                f"Variable '{name}' length {arr.shape[0]} does not match "
                f"n_regions={n_regions}."
            )
        return ("region",)
    if arr.ndim == 2:
        if n_azimuths is None or arr.shape != (n_regions, n_azimuths):
            raise CanopyAeroError(
                f"2D variable '{name}' shape {arr.shape} requires matching "
                f"'azimuths' coordinate (expected ({n_regions}, {n_azimuths}))."
            )
        return ("region", "azimuth")
    if arr.ndim == 3:
        if (
            n_zbins is None
            or n_azimuths is None
            or arr.shape != (n_regions, n_zbins, n_azimuths)
        ):
            raise CanopyAeroError(
                f"3D variable '{name}' shape {arr.shape} requires matching "
                f"'z_mid'/'azimuths' (expected ({n_regions}, {n_zbins}, {n_azimuths}))."
            )
        return ("region", "z_mid", "azimuth")
    raise CanopyAeroError(f"Unsupported rank {arr.ndim} for variable '{name}'.")


def to_xarray(
    results: dict[str, Any],
    *,
    crs: CRS | str | None = None,
) -> xr.Dataset:
    """Wrap raw NumPy/dict morphometry or roughness outputs into a CF-1.12 Dataset."""
    xr_mod = _import_xarray(feature="to_xarray()")
    if not isinstance(results, dict):
        raise CanopyAeroError(
            f"to_xarray() requires a dict[str, Any]; got {type(results).__name__}."
        )

    region_raw = results.get("region_ids", results.get("region"))
    n_regions: int | None = len(region_raw) if region_raw is not None else None
    if n_regions is None:
        for key, val in results.items():
            if key in _KNOWN_COORD_KEYS or val is None:
                continue
            arr = np.atleast_1d(np.asarray(val))
            n_regions = int(arr.shape[0])
            break
    if n_regions is None:
        raise CanopyAeroError(
            "Cannot build xarray.Dataset from an empty results dictionary."
        )

    coords: dict[str, Any] = {
        "region": (
            ("region",),
            _normalize_region_coord(region_raw, n_regions),
            {"long_name": "evaluation_region_identifier"},
        )
    }

    wkb_raw = results.get("geometry_wkb")
    if wkb_raw is not None:
        wkb_arr = _encode_wkb_to_unicode_hex(wkb_raw)
        if wkb_arr.shape[0] != n_regions:
            raise CanopyAeroError(
                f"geometry_wkb length ({wkb_arr.shape[0]}) != n_regions ({n_regions})."
            )
        coords["geometry_wkb"] = (
            ("region",),
            wkb_arr,
            {
                "long_name": "region_geometry_well_known_binary_hex",
                "wkb_encoding": "hex",
            },
        )

    az_raw = results.get("azimuths", results.get("azimuth"))
    n_azimuths: int | None = None
    if az_raw is not None:
        az_arr = np.asarray(az_raw, dtype=np.float64)
        n_azimuths = int(az_arr.shape[0])
        coords["azimuth"] = (
            ("azimuth",),
            az_arr,
            {
                "long_name": "wind_from_azimuth_clockwise_from_north",
                "units": "degree",
                "valid_min": 0.0,
                "valid_max": 360.0,
            },
        )

    z_mid_raw = results.get("z_mid")
    z_bounds_raw = results.get("z_bounds")
    z_edges_raw = results.get("z_bin_edges")
    if z_mid_raw is None and z_edges_raw is not None:
        edges = np.asarray(z_edges_raw, dtype=np.float64)
        z_mid_raw = 0.5 * (edges[:-1] + edges[1:])
        z_bounds_raw = np.column_stack((edges[:-1], edges[1:]))

    n_zbins: int | None = None
    if z_mid_raw is not None:
        z_mid_arr = np.asarray(z_mid_raw, dtype=np.float64)
        n_zbins = int(z_mid_arr.shape[0])
        z_mid_attrs: dict[str, Any] = {
            "long_name": "vertical_bin_midpoint_height_agl",
            "units": "m",
            "positive": "up",
            "axis": "Z",
            "valid_min": 0.0,
        }
        if z_bounds_raw is not None:
            z_bounds_arr = np.asarray(z_bounds_raw, dtype=np.float64)
            if z_bounds_arr.shape != (n_zbins, 2):
                raise CanopyAeroError(
                    f"z_bounds shape {z_bounds_arr.shape} must match ({n_zbins}, 2)."
                )
            z_mid_attrs["bounds"] = "z_bounds"
            coords["z_bounds"] = (
                ("z_mid", "nv"),
                z_bounds_arr,
                {"long_name": "vertical_bin_height_bounds", "units": "m"},
            )
        coords["z_mid"] = (("z_mid",), z_mid_arr, z_mid_attrs)

    data_vars: dict[str, Any] = {}
    for key, val in results.items():
        if key in _KNOWN_COORD_KEYS or val is None:
            continue
        if key in _BOOL_QA_VARS:
            arr = np.atleast_1d(np.asarray(val, dtype=np.bool_))
        elif key in _FLOAT32_PROFILE_VARS:
            arr = np.asarray(val, dtype=np.float32)
        else:
            arr = np.atleast_1d(np.asarray(val, dtype=np.float64))

        dims = _infer_dimensions(key, arr, n_regions, n_azimuths, n_zbins)
        attrs = dict(_VAR_ATTRS.get(key, {"long_name": key}))
        data_vars[key] = (dims, arr, attrs)

    global_attrs: dict[str, Any] = {
        "Conventions": "CF-1.12",
        "canopyaero_version": _get_package_version(),
        "crs_wkt": _extract_crs_wkt(crs, results),
    }

    return cast(
        "xr.Dataset",
        xr_mod.Dataset(data_vars=data_vars, coords=coords, attrs=global_attrs),
    )


def attach_roughness_to_dataset(
    ds: xr.Dataset,
    roughness_vars: dict[str, Any],
    *,
    updated_h_max: npt.NDArray[np.float64] | None = None,
) -> xr.Dataset:
    """Return a deep copy of an xarray.Dataset enriched with CF roughness outputs."""
    xr_mod = _import_xarray(feature="compute_roughness()")
    out: xr.Dataset = ds.copy(deep=True)
    n_regions = int(out.sizes["region"])
    n_azimuths = int(out.sizes["azimuth"]) if "azimuth" in out.sizes else None

    if updated_h_max is not None:
        h_arr = np.atleast_1d(np.asarray(updated_h_max, dtype=np.float64))
        out["h_max"] = xr_mod.DataArray(
            h_arr, dims=("region",), attrs=dict(_VAR_ATTRS["h_max"])
        )

    for key, val in roughness_vars.items():
        if val is None:
            continue
        if key in _BOOL_QA_VARS:
            arr = np.atleast_1d(np.asarray(val, dtype=np.bool_))
        else:
            arr = np.atleast_1d(np.asarray(val, dtype=np.float64))
        dims = _infer_dimensions(key, arr, n_regions, n_azimuths, None)
        out[key] = xr_mod.DataArray(
            arr,
            dims=dims,
            attrs=dict(_VAR_ATTRS.get(key, {"long_name": key})),
        )
    return out
