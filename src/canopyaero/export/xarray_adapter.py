"""CF-1.12 xarray.Dataset export adapter (Phase 4 TDD)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import xarray as xr
    from rasterio.crs import CRS


def to_xarray(
    results: dict[str, Any],
    *,
    crs: CRS | str | None = None,
) -> xr.Dataset:
    """Wrap NumPy/dict morphometry or roughness outputs into a CF xarray.Dataset."""
    raise NotImplementedError(
        "to_xarray is not yet implemented (scheduled for Phase 4 TDD)."
    )
