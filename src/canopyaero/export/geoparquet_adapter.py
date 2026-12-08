"""GeoParquet 1.1+ export adapter (Phase 4 TDD)."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

    import geopandas as gpd
    import xarray as xr


def to_geoparquet(
    results: xr.Dataset | gpd.GeoDataFrame,
    output_path: PathLike[str] | str,
    *,
    zones: gpd.GeoDataFrame | None = None,
    schema_version: Literal["1.0.0", "1.1.0"] = "1.1.0",
    compression: Literal["zstd", "snappy", "gzip"] = "zstd",
) -> Path:
    """Serialize zonal morphometry and roughness metrics to GeoParquet.

    Uses ``zones`` geometries if supplied, or reconstructs region polygons automatically
    from the ``geometry_wkb`` coordinate attached to ``xarray.Dataset`` outputs.
    """
    raise NotImplementedError(
        "to_geoparquet is not yet implemented (scheduled for Phase 4 TDD)."
    )
