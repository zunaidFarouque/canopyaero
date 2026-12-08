"""Exception and warning hierarchy for canopyaero validation and diagnostics."""

from __future__ import annotations


class CanopyAeroError(ValueError):
    """Base exception for all fatal validation errors in canopyaero."""


class GeographicCRSError(CanopyAeroError):
    """Raised when an input CRS is missing, geographic (angular), or non-linear."""


class HeightDatumError(CanopyAeroError):
    """Raised when height_mode='asl' lacks a DEM or produces invalid AGL heights."""


class GridAlignmentError(CanopyAeroError):
    """Raised when coregistered rasters or vector layers differ in grid or CRS."""


class OverlapConflictError(CanopyAeroError):
    """Raised when overlap_policy='strict_error' detects building-tree overlap."""


class CanopyAeroWarning(UserWarning):
    """Base warning for non-fatal physical and diagnostic alerts in canopyaero."""


class AnisotropicPixelWarning(CanopyAeroWarning):
    """Emitted when raster pixels are non-square (|dx| != |dy|)."""


class SpikeInflationWarning(CanopyAeroWarning):
    """Emitted when unclipped h_max_raw shifts Kanda zd by >5% relative to p99.5."""


class RoughnessSublayerWarning(CanopyAeroWarning):
    """Emitted when reference_height or morphology falls in the Roughness Sublayer."""


class DomainBoundWarning(CanopyAeroWarning):
    """Emitted when an aerodynamic solver hits an empirical or unity boundary guard."""


__all__ = [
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
