# Changelog

All notable changes to `canopyaero` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial `0.1.0.dev0` repository scaffold with 4-module acyclic package layout (`io_validate`, `geometry`, `roughness`, `export`).
- Full exception (`CanopyAeroError`) and warning (`CanopyAeroWarning`) hierarchy in `canopyaero.io_validate.exceptions`.
- Dual-backend Numba/NumPy decorator (`optional_njit`, `HAS_NUMBA`, `CANOPYAERO_DISABLE_NUMBA=1`) in `canopyaero.geometry._backend`.
- Typed public API stubs (`compute_morphometry`, `compute_vector_morphometry`, `compute_roughness`, `to_xarray`, `to_geoparquet`, `to_suews_dict`).
- JOSS 2026 governance artifacts (`LICENSE`, `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`), technical docs (`docs/SCOPE.md`, `docs/ARCHITECTURE.md`), GitHub Actions CI, and smoke tests.
