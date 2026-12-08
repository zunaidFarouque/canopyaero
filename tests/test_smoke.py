"""Smoke tests for the canopyaero 0.1.0.dev0 repository scaffold."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import pytest

import canopyaero
from canopyaero.geometry import _backend
from canopyaero.geometry._backend import optional_njit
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


def test_version_and_exports() -> None:
    """Package imports cleanly and reports pre-release version."""
    assert canopyaero.__version__ == "0.5.0a1"
    assert hasattr(canopyaero, "compute_morphometry")
    assert hasattr(canopyaero, "compute_vector_morphometry")
    assert hasattr(canopyaero, "compute_roughness")


@pytest.mark.parametrize(
    "exc_cls",
    [
        GeographicCRSError,
        HeightDatumError,
        GridAlignmentError,
        OverlapConflictError,
    ],
)
def test_exception_hierarchy(exc_cls: type[CanopyAeroError]) -> None:
    """All custom exceptions inherit from CanopyAeroError and ValueError."""
    assert issubclass(exc_cls, CanopyAeroError)
    assert issubclass(exc_cls, ValueError)
    err = exc_cls("synthetic test message")
    assert str(err) == "synthetic test message"


@pytest.mark.parametrize(
    "warn_cls",
    [
        AnisotropicPixelWarning,
        SpikeInflationWarning,
        RoughnessSublayerWarning,
        DomainBoundWarning,
    ],
)
def test_warning_hierarchy(warn_cls: type[CanopyAeroWarning]) -> None:
    """All custom warnings inherit from CanopyAeroWarning and UserWarning."""
    assert issubclass(warn_cls, CanopyAeroWarning)
    assert issubclass(warn_cls, UserWarning)


def test_optional_njit_executes() -> None:
    """optional_njit decorates and runs pure-Python/NumPy functions cleanly."""

    @optional_njit(cache=False)
    def _add_one(x: int) -> int:
        return x + 1

    assert _add_one(41) == 42


def test_disable_numba_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """CANOPYAERO_DISABLE_NUMBA=1 forces HAS_NUMBA=False."""
    monkeypatch.setenv("CANOPYAERO_DISABLE_NUMBA", "1")
    reloaded = importlib.reload(_backend)
    try:
        assert reloaded.HAS_NUMBA is False

        def _mul_two(x: int) -> int:
            return x * 2

        wrapped = reloaded.optional_njit()(_mul_two)
        assert wrapped(21) == 42
    finally:
        monkeypatch.delenv("CANOPYAERO_DISABLE_NUMBA", raising=False)
        importlib.reload(_backend)


def test_public_entry_points_validate_inputs() -> None:
    """All v1.0 public API entry points validate inputs or optional [io] deps."""
    dummy: Any = None
    with pytest.raises(canopyaero.CanopyAeroError):
        canopyaero.compute_morphometry(dummy, return_format="dict")
    with pytest.raises(canopyaero.CanopyAeroError):
        canopyaero.compute_roughness({})
    with pytest.raises(canopyaero.CanopyAeroError):
        canopyaero.to_suews_dict(dummy)

    has_xarray = importlib.util.find_spec("xarray") is not None
    xarray_exc: type[Exception] = (
        canopyaero.CanopyAeroError if has_xarray else ImportError
    )
    with pytest.raises(xarray_exc):
        canopyaero.compute_morphometry(dummy)
    with pytest.raises(xarray_exc):
        canopyaero.compute_vector_morphometry(dummy)
    with pytest.raises(xarray_exc):
        canopyaero.to_xarray({})

    has_geoparquet = (
        importlib.util.find_spec("geopandas") is not None
        and importlib.util.find_spec("pyarrow") is not None
    )
    geoparquet_exc: type[Exception] = (
        canopyaero.CanopyAeroError if has_geoparquet else ImportError
    )
    with pytest.raises(geoparquet_exc):
        canopyaero.to_geoparquet(dummy, "out.parquet")
