# External Benchmarks & Clean-Room Policy

This directory is reserved for **optional, user-run external intercomparison scripts** (e.g., comparing `canopyaero` outputs against published urban morphology benchmarks such as Gothenburg or London).

## Why Municipal Rasters Are Excluded

To preserve `canopyaero`'s MIT license and strict **clean-room firewall**:

1. **No GPL-3.0 Datasets or Code:** UMEP tutorial datasets (e.g., Gothenburg `CDSM_KRbig.asc`, which is distributed under GPL-3.0 and lacks an embedded CRS) are **never** committed to this repository.
2. **No Proprietary Municipal Data:** Ordnance Survey MasterMap London rasters and other license-encumbered municipal datasets are **never** committed or redistributed here.
3. **Zero-Encumbrance CI:** All automated `pytest` suites in `tests/` run exclusively on deterministic, programmatically generated synthetic scenes.

## Running External Intercomparisons Locally

External benchmark scripts (to be added in Phase 5) will provide manual download instructions and local-only output paths (ignored by `.gitignore` under `benchmarks_external/data/` and `benchmarks_external/outputs/`).
