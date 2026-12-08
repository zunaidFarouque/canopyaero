"""GeoParquet 1.0.0/1.1.0 and tabular GeoDataFrame adapter for CanopyAero."""

from __future__ import annotations

from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import shapely
from rasterio.crs import CRS
from shapely.geometry.base import BaseGeometry

from canopyaero.io_validate.exceptions import CanopyAeroError, GridAlignmentError

if TYPE_CHECKING:
    import geopandas as gpd
    import xarray as xr

_IO_INSTALL_HINT: Final[str] = (
    'Optional [io] dependency "{pkg}" is required for {feature}. '
    'Install it with: pip install "canopyaero[io]"'
)

_VALID_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({"1.0.0", "1.1.0"})
_VALID_COMPRESSIONS: Final[frozenset[str]] = frozenset({"zstd", "snappy", "gzip"})


def _import_geopandas(feature: str = "to_geoparquet()") -> Any:
    """Lazy-import geopandas with an actionable pip install hint."""
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError(
            _IO_INSTALL_HINT.format(pkg="geopandas", feature=feature)
        ) from exc
    return gpd


def _import_pyarrow(feature: str = "to_geoparquet()") -> Any:
    """Lazy-import pyarrow with an actionable pip install hint."""
    try:
        import pyarrow as pa  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            _IO_INSTALL_HINT.format(pkg="pyarrow", feature=feature)
        ) from exc
    return pa


def _is_xarray_dataset(obj: Any) -> bool:
    """Duck-type xarray.Dataset without importing xarray at top level."""
    return (
        hasattr(obj, "data_vars")
        and hasattr(obj, "coords")
        and hasattr(obj, "sizes")
        and hasattr(obj, "attrs")
    )


def _is_geodataframe(obj: Any) -> bool:
    """Duck-type geopandas.GeoDataFrame without importing geopandas at top level."""
    return (
        hasattr(obj, "geometry")
        and hasattr(obj, "to_parquet")
        and hasattr(obj, "columns")
    )


def _decode_wkb_sequence(wkb_seq: Any) -> list[BaseGeometry]:
    """Decode raw WKB bytes or hex-encoded WKB strings into Shapely geometries."""
    geoms: list[BaseGeometry] = []
    for item in wkb_seq:
        if isinstance(item, str):
            geoms.append(shapely.from_wkb(bytes.fromhex(item)))
        elif isinstance(item, bytes | bytearray | memoryview):
            raw = bytes(item)
            try:
                geoms.append(shapely.from_wkb(raw))
            except Exception:
                geoms.append(shapely.from_wkb(bytes.fromhex(raw.decode("ascii"))))
        else:
            raise CanopyAeroError(
                f"Cannot decode geometry_wkb entry of type {type(item).__name__}."
            )
    return geoms


def _safe_row_nanmean(arr_2d: np.ndarray[Any, Any]) -> list[float]:
    """Compute per-row nanmean without RuntimeWarning on all-NaN slices."""
    means: list[float] = []
    for row in arr_2d:
        finite = row[np.isfinite(row)]
        means.append(float(np.mean(finite)) if finite.size > 0 else float("nan"))
    return means


def _validate_crs_match(crs_a: Any, crs_b: Any, context: str) -> None:
    """Raise GridAlignmentError if two non-empty CRSs are not equivalent."""
    if not crs_a or not crs_b:
        return
    try:
        parsed_a = CRS.from_user_input(crs_a)
        parsed_b = CRS.from_user_input(crs_b)
    except Exception as exc:
        raise CanopyAeroError(
            f"Invalid CRS encountered during {context}: {exc}"
        ) from exc
    if parsed_a != parsed_b:
        raise GridAlignmentError(
            f"CRS mismatch in {context}: zones CRS ({parsed_a}) != "
            f"dataset CRS ({parsed_b}). Silent reprojection is not permitted."
        )


def _align_zones_to_region_ids(zones: Any, region_ids: list[Any]) -> Any:
    """Align zones by index if unique labels match region_ids, else positionally."""
    if zones.index.is_unique and set(zones.index.tolist()) == set(region_ids):
        return zones.loc[region_ids]
    return zones


def _resolve_geometries_and_crs(
    region_ids: list[Any],
    wkb_seq: Any | None,
    crs_wkt: str,
    zones: gpd.GeoDataFrame | None,
) -> tuple[list[BaseGeometry], Any]:
    """Resolve polygon geometries and CRS from zones or stored geometry_wkb."""
    n_regions = len(region_ids)
    if zones is not None:
        if len(zones) != n_regions:
            raise CanopyAeroError(
                f"zones length ({len(zones)}) does not match "
                f"dataset region count ({n_regions})."
            )
        _validate_crs_match(zones.crs, crs_wkt, context="to_geoparquet(zones=...)")
        zones_aligned = _align_zones_to_region_ids(zones, region_ids)
        geoms = list(zones_aligned.geometry.tolist())
        out_crs = (
            zones_aligned.crs if zones_aligned.crs is not None else (crs_wkt or None)
        )
        return geoms, out_crs

    if wkb_seq is None:
        raise CanopyAeroError(
            "Cannot reconstruct geometries for GeoParquet export: 'geometry_wkb' is "
            "absent and zones=None. Pass explicit zones GeoDataFrame."
        )
    geoms = _decode_wkb_sequence(wkb_seq)
    if len(geoms) != n_regions:
        raise CanopyAeroError(
            f"geometry_wkb length ({len(geoms)}) does not match "
            f"region count ({n_regions})."
        )
    return geoms, (crs_wkt or None)


def dict_to_geodataframe(
    results: dict[str, Any],
    *,
    zones: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Convert raw morphometry/roughness dict to a GeoDataFrame without xarray."""
    gpd = _import_geopandas(feature='return_format="geodataframe"')
    region_raw = results.get("region_ids", results.get("region"))
    if region_raw is None:
        raise CanopyAeroError("results dict missing 'region_ids' / 'region'.")
    region_ids = list(region_raw)
    n_regions = len(region_ids)

    geoms, out_crs = _resolve_geometries_and_crs(
        region_ids=region_ids,
        wkb_seq=results.get("geometry_wkb"),
        crs_wkt=str(results.get("crs_wkt") or ""),
        zones=zones,
    )

    columns: dict[str, Any] = {"region": region_ids}
    skip = {
        "region",
        "region_ids",
        "geometry_wkb",
        "crs_wkt",
        "azimuth",
        "azimuths",
        "z_mid",
        "z_bounds",
        "z_bin_edges",
    }

    for key, val in results.items():
        if key in skip or val is None:
            continue
        arr = np.asarray(val)
        if arr.ndim == 1:
            columns[key] = arr
        elif arr.ndim == 2:
            arr_f64 = np.asarray(arr, dtype=np.float64)
            columns[f"{key}_mean"] = _safe_row_nanmean(arr_f64)
            columns[key] = [row.tolist() for row in arr_f64]
        elif arr.ndim == 3:
            arr_f32 = np.asarray(arr, dtype=np.float32)
            columns[key] = [arr_f32[i].tolist() for i in range(n_regions)]

    az = results.get("azimuths", results.get("azimuth"))
    if az is not None:
        az_list = np.asarray(az, dtype=np.float64).tolist()
        columns["azimuths"] = [list(az_list) for _ in range(n_regions)]

    z_mid = results.get("z_mid")
    if z_mid is not None:
        z_list = np.asarray(z_mid, dtype=np.float64).tolist()
        columns["z_mid"] = [list(z_list) for _ in range(n_regions)]
    z_bounds = results.get("z_bounds")
    if z_bounds is not None:
        zb_list = np.asarray(z_bounds, dtype=np.float64).tolist()
        columns["z_bounds"] = [
            [list(pair) for pair in zb_list] for _ in range(n_regions)
        ]

    return gpd.GeoDataFrame(columns, geometry=geoms, crs=out_crs)


def dataset_to_geodataframe(
    ds: xr.Dataset,
    *,
    zones: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Convert a CF-1.12 CanopyAero xarray.Dataset into a GeoDataFrame."""
    payload: dict[str, Any] = {
        "region_ids": ds.coords["region"].values.tolist(),
        "crs_wkt": str(ds.attrs.get("crs_wkt", "")),
    }
    if "geometry_wkb" in ds.coords:
        payload["geometry_wkb"] = ds.coords["geometry_wkb"].values.tolist()
    elif "geometry_wkb" in ds.data_vars:
        payload["geometry_wkb"] = ds["geometry_wkb"].values.tolist()

    if "azimuth" in ds.coords:
        payload["azimuths"] = ds.coords["azimuth"].values
    if "z_mid" in ds.coords:
        payload["z_mid"] = ds.coords["z_mid"].values
    if "z_bounds" in ds.coords:
        payload["z_bounds"] = ds.coords["z_bounds"].values

    for name, da in ds.data_vars.items():
        if str(name) == "geometry_wkb":
            continue
        payload[str(name)] = da.values

    return dict_to_geodataframe(payload, zones=zones)


def to_geoparquet(
    results: xr.Dataset | gpd.GeoDataFrame,
    output_path: PathLike[str] | str,
    *,
    zones: gpd.GeoDataFrame | None = None,
    schema_version: Literal["1.0.0", "1.1.0"] = "1.1.0",
    compression: Literal["zstd", "snappy", "gzip"] = "zstd",
) -> Path:
    """Serialize zonal morphometry and roughness metrics to GeoParquet."""
    if schema_version not in _VALID_SCHEMA_VERSIONS:
        raise CanopyAeroError(
            f"Unsupported schema_version {schema_version!r}. "
            "Expected '1.0.0' or '1.1.0'."
        )
    if compression not in _VALID_COMPRESSIONS:
        raise CanopyAeroError(
            f"Unsupported compression {compression!r}. "
            "Expected 'zstd', 'snappy', or 'gzip'."
        )

    _import_geopandas(feature="to_geoparquet()")
    _import_pyarrow(feature="to_geoparquet()")

    if _is_xarray_dataset(results):
        gdf: Any = dataset_to_geodataframe(results, zones=zones)
    elif _is_geodataframe(results):
        gdf = results.copy(deep=False)
        if zones is not None:
            if len(zones) != len(gdf):
                raise CanopyAeroError(
                    f"zones length ({len(zones)}) does not match "
                    f"GeoDataFrame length ({len(gdf)})."
                )
            _validate_crs_match(zones.crs, gdf.crs, context="to_geoparquet(zones=...)")
            region_ids = (
                gdf["region"].tolist()
                if "region" in gdf.columns
                else gdf.index.tolist()
            )
            zones_aligned = _align_zones_to_region_ids(zones, region_ids)
            gdf = gdf.set_geometry(
                zones_aligned.geometry.to_list(), crs=zones_aligned.crs or gdf.crs
            )
    else:
        raise CanopyAeroError(
            f"to_geoparquet() expects xarray.Dataset or geopandas.GeoDataFrame; "
            f"got {type(results).__name__}."
        )

    write_bbox = schema_version == "1.1.0"
    if write_bbox and "bbox" in gdf.columns:
        gdf = gdf.drop(columns=["bbox"])

    out_path = Path(output_path)
    gdf.to_parquet(
        out_path,
        index=False,
        compression=compression,
        geometry_encoding="WKB",
        write_covering_bbox=write_bbox,
        schema_version=schema_version,
    )
    return out_path
