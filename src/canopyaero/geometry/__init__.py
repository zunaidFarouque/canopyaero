"""Dual-path morphometric geometry kernels (vector normals & raster ray sweep)."""

from __future__ import annotations

from canopyaero.geometry._backend import HAS_NUMBA, optional_njit

__all__ = ["HAS_NUMBA", "optional_njit"]
