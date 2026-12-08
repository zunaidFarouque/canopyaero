"""Optional Numba @njit dispatch with clean pure-NumPy fallback."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TypeVar, cast

F = TypeVar("F", bound=Callable[..., object])

_DISABLE_NUMBA = os.environ.get("CANOPYAERO_DISABLE_NUMBA", "0") == "1"

if not _DISABLE_NUMBA:
    try:
        from numba import njit as _numba_njit

        HAS_NUMBA = True
    except ImportError:
        HAS_NUMBA = False
else:
    HAS_NUMBA = False


def optional_njit(*, cache: bool = True, nogil: bool = False) -> Callable[[F], F]:
    """Compile kernel with Numba when available, else fall back to pure NumPy."""
    if HAS_NUMBA:
        return cast("Callable[[F], F]", _numba_njit(cache=cache, nogil=nogil))

    def _identity(func: F) -> F:
        return func

    return _identity


__all__ = ["HAS_NUMBA", "optional_njit"]
