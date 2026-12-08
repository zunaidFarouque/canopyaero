# `canopyaero` v1.0 Scope and Permanent Non-Goals

This document defines the exact v1.0 deliverable boundary for `canopyaero` and documents five permanent architectural cuts designed to prevent scope creep and brittle upstream coupling.

## Locked v1.0 In-Scope Matrix

| Domain | Included v1.0 Capabilities | Mathematical & Engineering Contract |
| :--- | :--- | :--- |
| **Spatial Inputs** | Co-registered raster DSM, optional CDSM, optional DEM, optional 2D footprint weights (GeoTIFF paths, `rasterio.DatasetReader`, or in-memory `float32` NumPy arrays + `Affine` + `CRS`); 2.5D building and tree polygon `GeoDataFrame`s. | Projected metric CRS mandatory; `nodata` excluded cleanly from $A_T$ and wall stencils without DEM-mean infilling; exact $(\Delta x, \Delta y)$ scaling on anisotropic pixels. |
| **Morphometric Outputs** | Total, building, and vegetation plan area fractions ($\lambda_p$, $\lambda_{p,\text{bldg}}$, $\lambda_{p,\text{veg}}$); `overlap_fraction`; mean ($h_{\text{mean}}$), std ($h_{\text{std}}$), raw and clipped max ($h_{\text{max}}$), and plan-area-weighted height ($h_{\text{aw}}$); directional frontal area index $\lambda_f(\theta)$ and vertical profiles $\lambda_{f,z}(z, \theta)$ separated by building and vegetation. | Dual-path geometry engine: analytical edge-normal projection for 2.5D vectors; wide-step bilinear ray sweeping (`step = 1.5–2.0 px`) or Gaussian-smoothed gradient (`sigma = 0.7–1.0 px`) for rasters; arbitrary azimuth count (`36` default) and custom `z_bins`. |
| **Aerodynamic Solvers** | Five formulations: (1) Macdonald et al. (1998), (2) Raupach (1994), (3) Millward-Hopkins et al. (2011), (4) Kanda et al. (2013), and (5) Kent et al. (2017a, 2017b) joint porous-vegetation Macdonald/Kanda extensions. | Authoritative Kanda constants ($a_0=1.29$, $b_0=0.36$, $c_0=-0.17$, $a_1=0.71$, $b_1=20.21$, $c_1=-0.77$); explicit Guan (2000)/(2003) $C_{Dv}(P_{3D})$ curves; Millward-Hopkins continuity verified at $\lambda_p = 0.25$ ($0.7520$ vs. $0.7526$); zero/unity guards across all solvers. |
| **Hygiene & Overlap Controls** | `height_mode` (`"agl"`, `"asl"`), `overlap_policy` (`"building_precedence"`, `"max_height"`, `"strict_error"`), `min_element_height` (default `2.0 m`), and `hmax_clip_quantile` (`None` default, e.g., `0.995` optional). | Combined plan area mathematically bounded to $\lambda_p \le 1.0$; crane-spike inflation diagnostic always computed relative to $p_{99.5}$. |
| **Export Adapters** | `to_xarray()` (CF-annotated `xarray.Dataset`), `to_geoparquet()` (GeoParquet 1.1+ via GeoPandas/PyArrow), and `to_suews_dict()` (minimal version-agnostic morphometric dictionary). | Optional `[io]` dependency group; core engine returns lightweight NumPy/dict result objects even without `xarray` or `geopandas` installed. |

## Five Permanent v1.0 Cuts (Explicit Non-Goals)

1. **No Full SUEWS YAML or Site-Configuration Serializer:**
   SUEWS/SuPy's YAML schema evolves rapidly across releases and bundles non-morphometric hydrology, soil-conductance, water-routing (`waterdist`), SPARTACUS radiation, and anthropogenic heat blocks. Maintaining a full YAML writer inside `canopyaero` would introduce brittle upstream coupling. v1.0 ships only `to_suews_dict()`, returning a clean, version-agnostic partial morphometry dictionary that users merge into their `suews init` starter configuration.

2. **No WRF 132-Layer `URB_PARAM` Binary or Fortran Namelist Writer:**
   Packing the 132 NUDAPT-44 layers (including building-height histograms, sky-view factors, and Fortran unformatted WPS binaries for `GEOGRID.TBL`) is already handled by `naturf`. `canopyaero` exports standard CF-annotated `xarray.Dataset` (NetCDF/Zarr-ready) and GeoParquet files.

3. **No Coupled Iterative Kljun or Kormann–Meixner Flux-Footprint Inversion Loop:**
   Dynamically inverting stability-dependent Monin–Obukhov flux footprints ($z_0, z_d \leftrightarrow L, u_*, \sigma_v$) couples aerodynamic morphometry to time-series micrometeorological forcing and iterative root-finding. v1.0 decouples these cleanly by accepting any pre-computed 2D spatial `weights` array (raster or `(array, Affine)` tuple) so users can drive `canopyaero` inside their own external footprint loop.

4. **No Raster Image Rotation via `scipy.ndimage.rotate`:**
   Rotating urban elevation grids introduces up to `+135.0%` cubic interpolation error, inflates bounding-box memory up to 57.6 GB on 10×10 km rasters, and smears vertical building walls across multiple pixels. Image rotation is permanently excluded in favor of native-grid bilinear ray sweeping, Gaussian-smoothed gradients, and exact analytical vector edge normals.

5. **No Raw Point-Cloud LiDAR Ingestion or Desktop QGIS Plugin Wrappers:**
   Parsing `.las`/`.laz` point clouds (ground classification, canopy segmentation, DSM/CDSM gridding) belongs in dedicated point-cloud pipelines (`PDAL`/`laspy`), and desktop QGIS/Qt GUI bindings contradict `canopyaero`'s headless, pure-PyPI, MIT-licensed architecture and clean-room separation from GPL-3.0 UMEP.
