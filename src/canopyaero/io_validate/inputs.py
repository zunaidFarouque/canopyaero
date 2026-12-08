"""Unified raster and vector input normalization and leak-proof context management."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from os import PathLike, fspath
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt
import rasterio
import shapely
from affine import Affine
from rasterio.crs import CRS
from rasterio.io import DatasetReader
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from canopyaero.io_validate.exceptions import (
    CanopyAeroError,
    GeographicCRSError,
    GridAlignmentError,
)

if TYPE_CHECKING:
    import geopandas as gpd

RasterInput: TypeAlias = (
    PathLike[str]
    | str
    | DatasetReader
    | npt.NDArray[np.floating[Any]]
    | npt.NDArray[np.integer[Any]]
)
WeightGridInput: TypeAlias = (
    tuple[npt.NDArray[np.floating[Any]] | npt.NDArray[np.integer[Any]], Affine]
    | RasterInput
)
CRSInput: TypeAlias = CRS | str | int | Any
RegionID: TypeAlias = int | str


@dataclass(frozen=True)
class RasterHandle:
    """Immutable handle unifying disk DatasetReader and in-memory ndarray rasters."""

    name: str
    reader: DatasetReader | None
    array: npt.NDArray[Any] | None
    transform: Affine
    crs: CRS
    nodata: float | None
    dtype: np.dtype[Any]
    band: int
    is_in_memory: bool
    owns_handle: bool
    shape: tuple[int, int]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return exact spatial bounding box as ``(left, bottom, right, top)``."""
        height, width = self.shape
        a, _, c, _, e, f = self.transform[:6]
        x0 = c
        x1 = c + width * a
        y0 = f
        y1 = f + height * e
        return (
            float(min(x0, x1)),
            float(min(y0, y1)),
            float(max(x0, x1)),
            float(max(y0, y1)),
        )


@dataclass(frozen=True)
class NormalizedZones:
    """Zero-GeoPandas container holding validated 2D areal zone geometries and IDs."""

    region_ids: tuple[RegionID, ...]
    geometries: tuple[BaseGeometry, ...]
    crs: CRS
    is_whole_domain: bool


def _validate_reader_metadata(
    reader: DatasetReader,
    *,
    name: str,
    band: int,
    crs: CRSInput | None,
    transform: Affine | None,
    nodata: float | None,
) -> tuple[CRS, float | None]:
    """Validate band index, embedded CRS, optional caller overrides, and nodata."""
    from canopyaero.io_validate.crs_datum import (
        TRANSFORM_TOL,
        crs_equivalent,
        parse_crs,
    )

    if band < 1 or band > reader.count:
        raise CanopyAeroError(
            f"Invalid band {band} for raster {name!r} with {reader.count} band(s)."
        )
    if reader.crs is None or not bool(reader.crs):
        raise GeographicCRSError(
            f"Raster {name!r} has no embedded CRS; embedded CRS is mandatory."
        )
    file_crs = parse_crs(reader.crs)
    if crs is not None:
        caller_crs = parse_crs(crs)
        if not crs_equivalent(file_crs, caller_crs):
            raise GridAlignmentError(
                f"Caller CRS {caller_crs.to_string()!r} conflicts with embedded CRS "
                f"{file_crs.to_string()!r} for raster {name!r}."
            )
    if transform is not None:
        if not isinstance(transform, Affine):
            raise CanopyAeroError(
                f"Expected Affine transform for raster {name!r}, "
                f"got {type(transform).__name__}."
            )
        max_diff = max(
            abs(t1 - t2)
            for t1, t2 in zip(reader.transform[:6], transform[:6], strict=True)
        )
        if max_diff > TRANSFORM_TOL:
            raise GridAlignmentError(
                f"Caller transform {transform} conflicts with embedded transform "
                f"{reader.transform} for raster {name!r} (max diff={max_diff:.3e})."
            )
    raw_nodata = reader.nodatavals[band - 1]
    eff_nodata = (
        float(nodata)
        if nodata is not None
        else (float(raw_nodata) if raw_nodata is not None else None)
    )
    return file_crs, eff_nodata


@contextmanager
def normalize_raster_input(
    source: RasterInput | None,
    *,
    name: str = "input",
    transform: Affine | None = None,
    crs: CRSInput | None = None,
    nodata: float | None = None,
    band: int = 1,
) -> Generator[RasterHandle | None, None, None]:
    """Normalize a single raster input into a RasterHandle with leak-proof hygiene."""
    from canopyaero.io_validate.crs_datum import parse_crs

    if source is None:
        yield None
        return

    if isinstance(source, PathLike | str):
        path_str = fspath(source)
        if "://" not in path_str and not path_str.startswith("/vsi"):
            path_obj = Path(path_str)
            if not path_obj.exists():
                raise FileNotFoundError(
                    f"Raster file not found for {name!r}: {path_str}"
                )
        reader = rasterio.open(path_str)
        try:
            file_crs, eff_nodata = _validate_reader_metadata(
                reader,
                name=name,
                band=band,
                crs=crs,
                transform=transform,
                nodata=nodata,
            )
            yield RasterHandle(
                name=name,
                reader=reader,
                array=None,
                transform=reader.transform,
                crs=file_crs,
                nodata=eff_nodata,
                dtype=np.dtype(reader.dtypes[band - 1]),
                band=band,
                is_in_memory=False,
                owns_handle=True,
                shape=(int(reader.height), int(reader.width)),
            )
        finally:
            reader.close()
        return

    if isinstance(source, DatasetReader):
        if source.closed:
            raise CanopyAeroError(
                f"Raster input {name!r} is an already-closed DatasetReader."
            )
        file_crs, eff_nodata = _validate_reader_metadata(
            source,
            name=name,
            band=band,
            crs=crs,
            transform=transform,
            nodata=nodata,
        )
        yield RasterHandle(
            name=name,
            reader=source,
            array=None,
            transform=source.transform,
            crs=file_crs,
            nodata=eff_nodata,
            dtype=np.dtype(source.dtypes[band - 1]),
            band=band,
            is_in_memory=False,
            owns_handle=False,
            shape=(int(source.height), int(source.width)),
        )
        return

    if isinstance(source, np.ndarray):
        if source.ndim != 2 or source.size == 0:
            raise CanopyAeroError(
                f"In-memory raster {name!r} must be a non-empty 2D ndarray; "
                f"got shape={source.shape}."
            )
        is_numeric = (
            np.issubdtype(source.dtype, np.floating)
            or np.issubdtype(source.dtype, np.integer)
        ) and not np.issubdtype(source.dtype, np.bool_)
        if not is_numeric:
            raise CanopyAeroError(
                f"In-memory raster {name!r} must have floating or integer dtype; "
                f"got {source.dtype}."
            )
        if not isinstance(transform, Affine):
            raise CanopyAeroError(
                f"In-memory ndarray {name!r} requires an explicit Affine transform."
            )
        rio_crs = parse_crs(crs)
        yield RasterHandle(
            name=name,
            reader=None,
            array=source,
            transform=transform,
            crs=rio_crs,
            nodata=float(nodata) if nodata is not None else None,
            dtype=source.dtype,
            band=1,
            is_in_memory=True,
            owns_handle=False,
            shape=(int(source.shape[0]), int(source.shape[1])),
        )
        return

    raise CanopyAeroError(
        f"Unsupported raster input type for {name!r}: {type(source).__name__}."
    )


@contextmanager
def open_raster_inputs(
    dsm: RasterInput,
    *,
    cdsm: RasterInput | None = None,
    dem: RasterInput | None = None,
    weights: RasterInput | None = None,
    transform: Affine | None = None,
    crs: CRSInput | None = None,
    nodata: float | None = None,
    band: int = 1,
) -> Generator[dict[str, RasterHandle | None], None, None]:
    """Atomically open and normalize a mixed bundle of co-registered raster inputs."""
    with ExitStack() as stack:
        handles: dict[str, RasterHandle | None] = {}
        for key, src in (
            ("dsm", dsm),
            ("cdsm", cdsm),
            ("dem", dem),
            ("weights", weights),
        ):
            if isinstance(src, np.ndarray):
                handles[key] = stack.enter_context(
                    normalize_raster_input(
                        src,
                        name=key,
                        transform=transform,
                        crs=crs,
                        nodata=nodata,
                        band=band,
                    )
                )
            else:
                handles[key] = stack.enter_context(
                    normalize_raster_input(
                        src,
                        name=key,
                        crs=crs,
                        band=band,
                    )
                )
        yield handles


def normalize_weight_grid(
    weight_grid: WeightGridInput | None,
    *,
    crs: CRSInput | None = None,
    nodata: float | None = None,
) -> tuple[RasterInput | None, Affine | None, CRSInput | None, float | None]:
    """Unpack a ``(ndarray, Affine)`` tuple or ``RasterInput`` for weight_grid calls."""
    if weight_grid is None:
        return (None, None, crs, nodata)
    if isinstance(weight_grid, tuple):
        if len(weight_grid) != 2:
            raise CanopyAeroError(
                f"weight_grid tuple must have length 2; got {len(weight_grid)}."
            )
        arr, tfm = weight_grid
        if not isinstance(arr, np.ndarray) or not isinstance(tfm, Affine):
            raise CanopyAeroError(
                "weight_grid tuple must be (numpy.ndarray, affine.Affine)."
            )
        return (arr, tfm, crs, nodata)
    return (weight_grid, None, crs, nodata)


def _extract_areal_geometry(geom: BaseGeometry) -> BaseGeometry:
    """Force 2D, repair invalid topology, and retain strictly areal Polygon parts."""
    geom_2d = shapely.force_2d(geom)
    if geom_2d.is_empty:
        raise CanopyAeroError("Zone geometry is empty.")
    if not geom_2d.is_valid:
        geom_2d = shapely.make_valid(geom_2d)
    if isinstance(geom_2d, Polygon | MultiPolygon):
        areal = geom_2d
    elif hasattr(geom_2d, "geoms"):
        parts = [g for g in geom_2d.geoms if isinstance(g, Polygon | MultiPolygon)]
        if not parts:
            raise CanopyAeroError(
                f"Zone geometry {geom.geom_type!r} has no areal Polygon components."
            )
        areal = unary_union(parts)
    else:
        raise CanopyAeroError(
            f"Zone geometry must be areal (Polygon/MultiPolygon); "
            f"got {geom_2d.geom_type}."
        )
    if areal.is_empty or areal.area <= 0.0:
        raise CanopyAeroError("Zone geometry has zero area after topological repair.")
    return areal


def normalize_vector_zones(
    zones: (
        gpd.GeoDataFrame
        | Sequence[BaseGeometry]
        | Mapping[RegionID, BaseGeometry]
        | None
    ),
    target_crs: CRS,
    *,
    raster_bounds: tuple[float, float, float, float] | None = None,
    zones_crs: CRSInput | None = None,
) -> NormalizedZones:
    """Validate and normalize zonal evaluation polygons against ``target_crs``."""
    from canopyaero.io_validate.crs_datum import (
        crs_equivalent,
        validate_projected_crs,
    )

    target_rio_crs = validate_projected_crs(target_crs)

    if zones is None:
        if raster_bounds is None:
            raise CanopyAeroError(
                "raster_bounds is required when zones is None (whole-domain mode)."
            )
        return NormalizedZones(
            region_ids=(0,),
            geometries=(box(*raster_bounds),),
            crs=target_rio_crs,
            is_whole_domain=True,
        )

    if hasattr(zones, "geometry") and hasattr(zones, "crs") and hasattr(zones, "index"):
        # Duck-typed GeoDataFrame without importing geopandas
        gdf: Any = zones
        z_crs = validate_projected_crs(gdf.crs)
        if not crs_equivalent(z_crs, target_rio_crs):
            raise GridAlignmentError(
                f"GeoDataFrame CRS {z_crs.to_string()!r} does not match target CRS "
                f"{target_rio_crs.to_string()!r}; silent reprojection is prohibited."
            )
        region_ids = tuple(gdf.index.tolist())
        raw_geoms = list(gdf.geometry)
    elif isinstance(zones, Mapping):
        z_crs = validate_projected_crs(
            zones_crs if zones_crs is not None else target_rio_crs
        )
        if not crs_equivalent(z_crs, target_rio_crs):
            raise GridAlignmentError(
                f"Zones CRS {z_crs.to_string()!r} does not match target raster CRS "
                f"{target_rio_crs.to_string()!r}."
            )
        region_ids = tuple(zones.keys())
        raw_geoms = list(zones.values())
    else:
        z_crs = validate_projected_crs(
            zones_crs if zones_crs is not None else target_rio_crs
        )
        if not crs_equivalent(z_crs, target_rio_crs):
            raise GridAlignmentError(
                f"Zones CRS {z_crs.to_string()!r} does not match target raster CRS "
                f"{target_rio_crs.to_string()!r}."
            )
        raw_geoms = list(zones)
        region_ids = tuple(range(len(raw_geoms)))

    if len(raw_geoms) == 0:
        raise CanopyAeroError("Evaluation zones sequence cannot be empty.")

    clean_geoms = tuple(_extract_areal_geometry(g) for g in raw_geoms)
    return NormalizedZones(
        region_ids=region_ids,
        geometries=clean_geoms,
        crs=target_rio_crs,
        is_whole_domain=False,
    )
