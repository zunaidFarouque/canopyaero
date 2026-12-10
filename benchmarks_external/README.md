# External Benchmarks & Clean-Room Policy

This directory contains **optional, user-run external validation scripts** (strictly excluded from the packaged Python wheel) for benchmarking `canopyaero` against real-world urban rasters and published morphology datasets.

## Why Municipal Rasters Are Excluded

To preserve `canopyaero`'s MIT license and strict **clean-room firewall**:

1. **No GPL-3.0 Datasets or Code:** UMEP tutorial datasets (e.g., Gothenburg `CDSM_KRbig.asc`, which is distributed under GPL-3.0 and lacks an embedded CRS) are **never** committed to this repository.
2. **No Proprietary Municipal Data:** Ordnance Survey MasterMap London rasters and other license-encumbered municipal datasets are **never** committed or redistributed here.
3. **Zero-Encumbrance CI:** All automated `pytest` suites in `tests/` run exclusively on deterministic, programmatically generated synthetic scenes.
4. **Local-Only Inputs & Outputs:** Both `benchmarks_external/data/` and `benchmarks_external/outputs/` are listed in `.gitignore`.

## Prerequisites

Install `canopyaero` with optional I/O and benchmarking dependencies (`geopandas`, `xarray`, `pyarrow`, `psutil`):

```bash
pip install -e ".[dev]"
```

## Running `run_city_benchmark.py`

`benchmarks_external/run_city_benchmark.py` runs `compute_morphometry()` with both `ray_bilinear` and `gradient_smooth` (measuring wall-clock time and peak RSS via `psutil`), evaluates `compute_roughness()` across all 5 methods (`macdonald`, `raupach`, `millward_hopkins`, `kanda`, and `kent` with `guan2000`/`guan2003`, leaf-on/leaf-off porosity, and raw vs. `hmax_clip_quantile=0.995`), prints a physical sanity table, and writes + verifies NetCDF (`.nc`), GeoParquet 1.1.0 (`.parquet`), and SUEWS JSON (`.json`) exports.

### 1. Local USGS 3DEP-Derived City Rasters (AGL or ASL)

If you have local GeoTIFFs derived from USGS 3DEP LiDAR (e.g., 1 m DSM, optional CDSM, and optional DEM in a projected metric CRS such as UTM):

```bash
# Whole-domain AGL run with DSM + CDSM
python benchmarks_external/run_city_benchmark.py \
  --dsm benchmarks_external/data/city_dsm_agl.tif \
  --cdsm benchmarks_external/data/city_cdsm_agl.tif \
  --height-mode agl

# ASL run with DEM subtraction and a 250 m analysis grid
python benchmarks_external/run_city_benchmark.py \
  --dsm benchmarks_external/data/city_dsm_asl.tif \
  --cdsm benchmarks_external/data/city_cdsm_asl.tif \
  --dem benchmarks_external/data/city_dem.tif \
  --height-mode asl \
  --grid-size-m 250 \
  --porosity-leaf-on 0.20 \
  --porosity-leaf-off 0.60 \
  --out-dir benchmarks_external/outputs
```

### 2. Custom Analysis Zones (GeoPackage / Shapefile / GeoParquet)

To evaluate morphometry and roughness over neighborhood polygons or LCZ zones:

```bash
python benchmarks_external/run_city_benchmark.py \
  --dsm benchmarks_external/data/city_dsm.tif \
  --cdsm benchmarks_external/data/city_cdsm.tif \
  --zones benchmarks_external/data/neighborhoods.gpkg
```

### 3. Manually Downloaded External UMEP Tutorial Archives

External benchmark archives (such as the UMEP Gothenburg tutorial dataset) are **not** redistributed in this MIT repository. If you manually download an external archive locally:

1. Place the extracted rasters under `benchmarks_external/data/` (ignored by Git).
2. If an ASCII grid (`.asc`) lacks an embedded CRS (or is in ASL rather than AGL), convert/assign the appropriate projected CRS (e.g., `EPSG:3006` for Gothenburg SWEREF99 TM) into a GeoTIFF before passing `--dsm` / `--cdsm` / `--dem`.
3. Run `run_city_benchmark.py` with `--out-dir benchmarks_external/outputs` and inspect the printed sanity table and exported `.nc`, `.parquet`, and `_suews.json` files.

## Independent Peer-Reviewed Literature Validation

To verify `canopyaero` directly against published urban boundary-layer meteorology benchmarks (Kent et al., 2017a, *Boundary-Layer Meteorol.* 164:183–213; Kent et al., 2017b, *J. Wind Eng. Ind. Aerodyn.* 169:168–176) across all five roughness solvers (`macdonald`, `raupach`, `millward_hopkins`, `kanda`, and `kent`):

```bash
# Print the 12-case (23-check) peer-reviewed validation summary table
python benchmarks_external/validate_against_literature.py

# Run the parametrized pytest suite + negative-control Kanda erratum regression test
pytest benchmarks_external/test_literature_benchmarks.py
```

* **Kent et al. (2017b) `drag_curve` selection:** `canopyaero` defaults to `drag_curve="guan2003"` because it is physically monotonic and vanishes at `P3D = 1.0`, whereas Kent et al. (2017b) Tables 1–2 used `drag_curve="guan2000"`. The literature suite passes `drag_curve="guan2000"` explicitly to reproduce the published `Pa`, `CC_hv`, and `SB_hv` benchmarks within `±0.000–0.016 m`.
* **Millward-Hopkins (2011) homogeneous `Af*` assumption:** `canopyaero` implements the closed-form bulk unsheltered frontal fraction `Af*/AT = lambda_f * (1 - zd_U / H_av)`, which yields a lower homogeneous peak (`~0.027 H_av`) than 3D height-stratified sheltering (`~0.10 H_av`), while reproducing the heterogeneous London KSSW `4×` amplification (`4.01×`) and `zd > H_av` regime.
