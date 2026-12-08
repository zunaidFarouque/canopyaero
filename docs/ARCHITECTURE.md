# `canopyaero` v1.0 Architecture

`canopyaero` enforces a strict four-module **acyclic** hierarchy (`io_validate -> geometry -> roughness -> export`), orchestrated by a thin public facade (`_api.py` re-exported in `__init__.py`).

## 1. Four-Module Acyclic Package Layout

| Module | Responsibility | Allowed Internal Imports |
| :--- | :--- | :--- |
| **`io_validate`** | Validates projected CRSs, grid alignment, ASL/AGL datums, nodata masks, anisotropic scaling, and yields halo-buffered `float32` tiles via `rasterio.windows.Window`. | Zero imports from other `canopyaero` modules. |
| **`geometry`** | Implements DSM/CDSM overlap policies, Numba `@njit(cache=True)` + pure-NumPy bilinear ray sweeping (`_backend.py`), Gaussian-smoothed gradient projection, analytical Shapely 2.x polygon-edge normals, and streaming height/quantile moments. | Imports only `io_validate`. |
| **`roughness`** | Pure mathematical aerodynamic formulations (Macdonald 1998, Raupach 1994, Millward-Hopkins 2011, Kanda 2013, Kent 2017a/2017b) with frozen constants, Guan (2000)/(2003) drag curves, zero/unity guards, spike diagnostics, and RSL/domain warnings. | Imports only `io_validate.exceptions`. |
| **`export`** | Lazy-imports optional `[io]` packages (`xarray`, `geopandas`, `pyarrow`) with clear `ImportError` installation hints, formatting CF-1.12 metadata, GeoParquet 1.1+ files, and version-agnostic SUEWS dicts. | Imports only `io_validate.exceptions`. |

## 2. Authoritative Aerodynamic Constants & Drag Curves

<!-- Equations verified in Step 2/3 module specs -->

- **Kanda et al. (2013):** Authoritative linear roughness-length and displacement-height constants:
  $$a_0 = 1.29, \quad b_0 = 0.36, \quad c_0 = -0.17, \quad a_1 = 0.71, \quad b_1 = 20.21, \quad c_1 = -0.77$$
  with $X$ clamped to $[0, 1]$ and $Y$ clamped to $[0, 1]$ (setting `kanda_clamped=True` and emitting `DomainBoundWarning` when clamped).
- **Kent et al. (2017b) Porous-Vegetation Drag Curves ($C_{Dv}(P_{3D})$):**
  - **Guan et al. (2000):** $C_{Dv}(P_{3D}) = 1.38 - 1.38\,P_{3D}$ <!-- Equation verified in Step 3 module spec --> (non-monotonicity/endpoint check emits `DomainBoundWarning` when $P_{3D} > 0.85$).
  - **Guan et al. (2003, default):** Monotonic windbreak drag formulation parameterized in $P_{3D}$, with optional 2D optical-to-3D volumetric conversion $P_{3D} = P_{2D}^{p}$ ($p = 0.40$ Guan 2003 default; $p = 0.36$ Grant & Nickling 1998).
- **Macdonald et al. (1998):** Default staggered-array constants ($\alpha = 4.43$, $\beta = 1.0$, $C_{Db} = 1.2$, $\kappa = 0.40$); square-array preset ($\alpha = 3.59$, $\beta = 0.55$).
- **Raupach (1994):** Constants $\kappa = 0.40$, $c_{d1} = 7.5$, $\psi_h = 0.193$, $C_S = 0.003$, $C_R = 0.3$, $(u_*/U_h)_{\max} = 0.3$.
- **Millward-Hopkins et al. (2011):** Heterogeneous-height sheltering solver incorporating $h_{\text{std}}$, with piecewise continuity verified at $\lambda_p = 0.25$ and strict zero/unity guards.

## 3. Streaming Windowed `float32` Memory Architecture

To process a $10 \times 10\text{ km}$, $1\text{ m}$ urban domain ($10^8$ pixels) without out-of-memory blowups (avoiding 28.8–57.6 GB rotated arrays or 1.44 TB 4D tensors), `canopyaero` executes a five-stage out-of-core lifecycle:

1. **Grid & Window Planning (`io_validate.windowing`):** Verifies grid alignment and CRS without reading pixel arrays, partitioning the domain into `rasterio.windows.Window` tiles of side `tile_size` (default `2048 px`) with an exact stencil halo buffer.
2. **Float32 Tile Hygiene (`io_validate.crs_datum`):** Reads `dsm`, `cdsm`, `dem`, and `weights` inside the active window as `float32` arrays, maps `nodata` to a boolean validity mask, and subtracts `dem` in-place when `height_mode="asl"`.
3. **In-Tile Overlap & Direct Accumulation (`geometry`):** Applies `overlap_policy` and accumulates weighted frontal area increments directly into compact `float64` region accumulators of shape `(n_regions, n_zbins, n_azimuths)` alongside streaming Welford/histogram height moments.
4. **Immediate Buffer Deallocation:** Releases 2D tile buffers before advancing to the next `Window` and caps GDAL's cache (`GDAL_CACHEMAX=256`).
5. **Compact Aerodynamic Finalization (`roughness` & `export`):** Evaluates aerodynamic solvers solely on compact `(n_regions, n_zbins, n_azimuths)` accumulators.

| Streaming Configuration ($10\times 10\text{ km}$ @ $1\text{ m}$) | Active Window Buffers | Lossless `float64` Accumulators (1,000 zones $\times 100\ z \times 36\ \theta$) | GDAL Cache + Runtime | Estimated Peak RSS |
| :--- | :--- | :--- | :--- | :--- |
| `tile_size=1024` (Low-RAM / CI) | 40.1 MB | 57.6 MB | 406.0 MB | **503.7 MB (0.49 GiB)** |
| `tile_size=2048` (Default) | 155.8 MB | 57.6 MB | 406.0 MB | **619.4 MB (0.60 GiB)** |
| `tile_size=4096` (High-Throughput) | 613.5 MB | 57.6 MB | 406.0 MB | **1,077.1 MB (1.05 GiB)** |

## 4. Output `xarray.Dataset` Schema

- **Coordinates:** `region` (`(region,)`), `geometry_wkb` (`(region,)`, non-dimension WKB bytes), `azimuth` (`(azimuth,)`, degrees clockwise from North over $[0, 360)$), `z_mid` (`(z_mid,)`, meters AGL), `z_bounds` (`(z_mid, 2)`, meters AGL).
- **Primary Variables:** `z0` (`standard_name: "surface_roughness_length"`), `zd`, `lambda_p`, `lambda_p_bldg`, `lambda_p_veg`, `lambda_p_eff`, `lambda_f`, `lambda_f_bldg`, `lambda_f_veg`, `lambda_f_eff`, `lambda_f_z_bldg`, `lambda_f_z_veg`, `h_mean`, `h_bldg_mean`, `h_veg_mean` (`standard_name: "canopy_height"`), `h_std`, `h_max`, `h_max_raw`, `h_aw`, `cd_veg`, `porosity_eff`.
- **QA Diagnostics:** `overlap_fraction`, `nodata_fraction`, `spike_inflation_pct`, `rsl_warning`, `kanda_clamped`, `domain_bound_flagged`, `zero_element_flag`.
- **Global Metadata:** `canopyaero_version`, `crs_wkt`, `Conventions = "CF-1.12"`.

## 5. Exception & Warning Hierarchy

All validation errors inherit from `CanopyAeroError(ValueError)` and all non-fatal physical diagnostics inherit from `CanopyAeroWarning(UserWarning)` in `canopyaero.io_validate.exceptions`:

- **Exceptions (`CanopyAeroError`):**
  - `GeographicCRSError` — Missing, geographic (e.g., `EPSG:4326`), or non-linear CRS.
  - `HeightDatumError` — Missing `dem` for `height_mode="asl"`, negative AGL heights `< -0.5 m` across `> 0.1%` of valid pixels, or un-subtracted ASL heuristic triggered in `"agl"` mode.
  - `GridAlignmentError` — Shape, affine transform, pixel resolution, or CRS mismatch across coregistered rasters or vector layers.
  - `OverlapConflictError` — Building–vegetation overlap detected under `overlap_policy="strict_error"`.
- **Warnings (`CanopyAeroWarning`):**
  - `AnisotropicPixelWarning` — Non-square raster pixels ($|\Delta x| \ne |\Delta y|$); handled via exact $(\Delta x, \Delta y)$ metric scaling.
  - `SpikeInflationWarning` — Unclipped `h_max_raw` shifts Kanda $z_d$ by `> 5.0%` relative to $p_{99.5}$.
  - `RoughnessSublayerWarning` — Reference height lies inside the Roughness Sublayer ($z_{\text{ref}} \le 2.5 h_{\text{mean}}$ or $\le z_d$), or ill-conditioned ultra-low FAI regime.
  - `DomainBoundWarning` — Parameter clamping or empirical domain boundary reached (e.g., Kanda $\lambda_p > 0.6$, $\lambda_p \to 1$, Guan 2000 at $P_{3D} > 0.85$).
