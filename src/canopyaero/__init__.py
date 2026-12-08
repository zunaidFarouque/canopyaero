"""canopyaero: Pure-Python urban aerodynamic morphometry and roughness engine."""

from __future__ import annotations

from canopyaero._api import (
    compute_morphometry,
    compute_roughness,
    compute_vector_morphometry,
)
from canopyaero._version import __version__
from canopyaero.export import to_geoparquet, to_suews_dict, to_xarray
from canopyaero.io_validate.exceptions import (
    AnisotropicPixelWarning,
    CanopyAeroError,
    CanopyAeroWarning,
    DomainBoundWarning,
    GeographicCRSError,
    GridAlignmentError,
    HeightDatumError,
    OverlapConflictError,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
)

__all__ = [
    "__version__",
    "compute_morphometry",
    "compute_vector_morphometry",
    "compute_roughness",
    "to_xarray",
    "to_geoparquet",
    "to_suews_dict",
    "CanopyAeroError",
    "GeographicCRSError",
    "HeightDatumError",
    "GridAlignmentError",
    "OverlapConflictError",
    "CanopyAeroWarning",
    "AnisotropicPixelWarning",
    "SpikeInflationWarning",
    "RoughnessSublayerWarning",
    "DomainBoundWarning",
]
