"""Minimal, version-agnostic partial morphometry dict extractor for SUEWS/SuPy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import numpy as np

from canopyaero.io_validate.exceptions import CanopyAeroError

if TYPE_CHECKING:
    import xarray as xr

_VALID_REDUCTIONS: Final[frozenset[str]] = frozenset({"mean", "max"})


def _is_xarray_dataset(obj: Any) -> bool:
    """Duck-type xarray.Dataset with zero runtime xarray import."""
    return (
        hasattr(obj, "data_vars")
        and hasattr(obj, "coords")
        and hasattr(obj, "isel")
        and hasattr(obj, "sizes")
    )


def _resolve_region_index(
    region_ids: list[Any],
    region: int | str,
) -> int:
    """Resolve string label or integer positional/label region selector to index."""
    if isinstance(region, bool):
        raise CanopyAeroError("region must be an int index or str label, not bool.")
    n_regions = len(region_ids)
    if n_regions == 0:
        raise CanopyAeroError(
            "Cannot extract SUEWS dictionary from a 0-region dataset."
        )

    for idx, label in enumerate(region_ids):
        if isinstance(region, str) and isinstance(label, str) and label == region:
            return idx
        if (
            isinstance(region, int)
            and isinstance(label, int | np.integer)
            and not isinstance(label, bool)
            and int(label) == region
        ):
            return idx

    if isinstance(region, int) and -n_regions <= region < n_regions:
        return region % n_regions

    raise CanopyAeroError(
        f"Region {region!r} not found in available regions {region_ids!r}."
    )


def _reduce_scalar_or_directional(
    raw_value: Any,
    region_idx: int | None,
    azimuth_reduction: Literal["mean", "max"],
) -> float | None:
    """Slice one region and safely reduce scalar or directional array."""
    if raw_value is None:
        return None
    arr = np.asarray(raw_value, dtype=np.float64)
    if arr.ndim == 0:
        val = float(arr.item())
        return val if np.isfinite(val) else None

    if region_idx is not None:
        if arr.ndim == 1:
            val = float(arr[region_idx])
            return val if np.isfinite(val) else None
        if arr.ndim == 2:
            slice_1d = arr[region_idx]
        else:
            raise CanopyAeroError(
                f"Expected 1D or 2D morphometry array for SUEWS; got ndim={arr.ndim}."
            )
    else:
        slice_1d = arr.ravel()

    finite = slice_1d[np.isfinite(slice_1d)]
    if finite.size == 0:
        return None
    if azimuth_reduction == "mean":
        return float(np.mean(finite))
    return float(np.max(finite))


def to_suews_dict(
    results: xr.Dataset | Mapping[str, Any],
    *,
    region: int | str = 0,
    azimuth_reduction: Literal["mean", "max"] = "mean",
    include_roughness: bool = True,
) -> dict[str, float | None]:
    """Extract a version-agnostic partial morphometry dictionary for SUEWS/SuPy."""
    if azimuth_reduction not in _VALID_REDUCTIONS:
        raise CanopyAeroError(
            f"Unsupported azimuth_reduction {azimuth_reduction!r}. "
            "Expected 'mean' or 'max'."
        )

    region_idx: int | None
    getter: Mapping[str, Any]

    if _is_xarray_dataset(results):
        ds_any: Any = results
        region_ids = ds_any.coords["region"].values.tolist()
        region_idx = _resolve_region_index(region_ids, region)
        getter = {str(k): ds_any[k].values for k in ds_any.data_vars}
    elif isinstance(results, Mapping):
        region_raw = results.get("region_ids", results.get("region"))
        if region_raw is not None:
            region_idx = _resolve_region_index(list(region_raw), region)
        else:
            first_1d_len: int | None = None
            for k in ("h_bldg_mean", "lambda_p_bldg", "h_mean", "lambda_p"):
                v = results.get(k)
                if v is not None and np.ndim(v) >= 1:
                    first_1d_len = int(np.asarray(v).shape[0])
                    break
            if first_1d_len is not None:
                region_idx = _resolve_region_index(list(range(first_1d_len)), region)
            else:
                if isinstance(region, bool) or region != 0:
                    raise CanopyAeroError(
                        f"Scalar results dict has only region=0; "
                        f"requested region={region!r}."
                    )
                region_idx = None
        getter = cast("Mapping[str, Any]", results)
    else:
        raise CanopyAeroError(
            f"to_suews_dict() expects xarray.Dataset or dict; "
            f"got {type(results).__name__}."
        )

    return {
        "bldgh": _reduce_scalar_or_directional(
            getter.get("h_bldg_mean"), region_idx, azimuth_reduction
        ),
        "faibldg": _reduce_scalar_or_directional(
            getter.get("lambda_f_bldg"), region_idx, azimuth_reduction
        ),
        "sfr_bldgs": _reduce_scalar_or_directional(
            getter.get("lambda_p_bldg"), region_idx, azimuth_reduction
        ),
        "h_std": _reduce_scalar_or_directional(
            getter.get("h_std"), region_idx, azimuth_reduction
        ),
        "vegh": _reduce_scalar_or_directional(
            getter.get("h_veg_mean"), region_idx, azimuth_reduction
        ),
        "faiveg": _reduce_scalar_or_directional(
            getter.get("lambda_f_veg"), region_idx, azimuth_reduction
        ),
        "sfr_veg": _reduce_scalar_or_directional(
            getter.get("lambda_p_veg"), region_idx, azimuth_reduction
        ),
        "z0m_in": (
            _reduce_scalar_or_directional(
                getter.get("z0"), region_idx, azimuth_reduction
            )
            if include_roughness
            else None
        ),
        "zdm_in": (
            _reduce_scalar_or_directional(
                getter.get("zd"), region_idx, azimuth_reduction
            )
            if include_roughness
            else None
        ),
    }
