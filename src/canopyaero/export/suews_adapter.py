"""Version-agnostic SUEWS/SuPy morphometry dictionary export adapter (Phase 4 TDD)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import xarray as xr


def to_suews_dict(
    results: xr.Dataset | dict[str, Any],
    *,
    region: int | str = 0,
    azimuth_reduction: Literal["mean", "max"] = "mean",
    include_roughness: bool = True,
) -> dict[str, float | None]:
    """Extract a version-agnostic partial morphometry dictionary for SUEWS/SuPy configs.

    Returns canonical keys aligned with SUEWS 2026 YAML and legacy table conventions:
    ``bldgh`` (mean building height, m), ``faibldg`` (building FAI), ``sfr_bldgs``
    (building plan fraction), ``h_std`` (height std dev, m), ``vegh`` (mean tree
    height, m), ``faiveg`` (tree FAI), ``sfr_veg`` (tree plan fraction), and optionally
    ``z0m_in`` and ``zdm_in`` (m) when ``include_roughness=True``. Does NOT emit a
    complete SUEWS YAML.
    """
    raise NotImplementedError(
        "to_suews_dict is not yet implemented (scheduled for Phase 4 TDD)."
    )
