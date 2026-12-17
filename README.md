# canopyaero

**Headless, MIT-licensed pure-Python engine for 360° urban aerodynamic morphometry and porous-vegetation surface roughness.**

[![CI](https://github.com/zunaidFarouque/canopyaero/actions/workflows/ci.yml/badge.svg)](https://github.com/zunaidFarouque/canopyaero/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/canopyaero?include_prereleases&label=PyPI)](https://pypi.org/project/canopyaero/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/zunaidFarouque/canopyaero/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

![canopyaero overview: 30° rotated urban DSM and CDSM with 2D footprint weights, 360° directional frontal area rose, vertical frontal area density profile, and seasonal Kent–Kanda porous-vegetation roughness curves](https://raw.githubusercontent.com/zunaidFarouque/canopyaero/main/docs/assets/canopyaero_overview.png)

`canopyaero` computes directional urban morphometric parameters (`λp`, `λf(θ)`, vertical `aF(z, θ)` profiles, and element height moments) alongside aerodynamic roughness length (`z0`) and zero-plane displacement height (`zd`) directly from 1 m elevation rasters or 2.5D building and tree footprints. It is built for urban climate modelers (SUEWS/SuPy, WRF-Urban, TARGET), eddy-covariance flux-tower workflows, and automated HPC pipelines.

---

## Why `canopyaero`?

Existing urban morphometry tools leave an awkward gap for scripted workflows. UMEP couples its solver to desktop QGIS and GPL-3.0, while `naturf` drops vegetation altogether and caps vertical profiles at 75 m across four cardinal directions. `canopyaero` provides a headless, MIT-licensed pure-Python alternative that handles both buildings and porous trees at city scale (via out-of-core `float32` tile streaming under 1 GiB RAM) and avoids raster rotation, which introduces oblique staircasing and high memory use.

### Comparison with Existing Tools

| Capability | `canopyaero` | UMEP / QGIS | `naturf` |
| --- | --- | --- | --- |
| **Runtime & License** | Headless pure-Python (MIT) | Desktop QGIS / Qt plugin (GPL-3.0) | Headless pure-Python (BSD-2-Clause) |
| **Porous Vegetation (Kent 2017b)** | Yes (Guan 2003 & 2000, multi-class `P3D`) | Yes | No (solid buildings only) |
| **Wind Directions** | Arbitrary 360° (default 36 × 10° sectors) | Configurable | 4 cardinal directions |
| **Vertical Profiles `aF(z, θ)`** | Uncapped user-defined `z_bins` | Limited | Fixed 15 × 5 m bins (75 m cap) |
| **Evaluation Geometry** | Arbitrary polygons + 2D footprint `weights` | Axis-aligned rectangular grid | Square 100 m grid |
| **Oblique Staircasing Control** | Exact 2.5D normals / bilinear ray sweep | Raster rotation | Vector (4 cardinal projections) |
| **Validation Guardrails** | Strict CRS, ASL/AGL datum, `λp ≤ 1.0`, `Hmax` spike QA | Manual datum and overlap prep | WRF NUDAPT-44 schema focus |

---

## Workflow

| Stage | Entry Point | Inputs & Outputs |
| --- | --- | --- |
| **1. Morphometry** | `compute_morphometry()` or `compute_vector_morphometry()` | Co-registered rasters (DSM, CDSM, DEM) or 2.5D building/tree footprints + arbitrary `zones` and optional 2D flux-footprint `weights` → `λp`, `λf(θ)`, `aF(z, θ)`, height moments |
| **2. Roughness** | `compute_roughness()` | Morphometry dataset or dict + solver (`kent`, `kanda`, `macdonald`, `raupach`, `millward_hopkins`) and canopy porosity `P3D` → `z0`, `zd`, drag diagnostics, RSL & spike QA flags |
| **3. Export** | `.to_netcdf()`, `to_geoparquet()`, `to_suews_dict()` | Aerodynamic results → CF-1.12 NetCDF (`xarray.Dataset`), GeoParquet 1.1.0, or version-agnostic SUEWS/SuPy parameter dict |

---

## Installation

`canopyaero v0.5.0a1` is an **alpha pre-release** (include `--pre` when installing from PyPI):

```bash
# 1. Minimal core (NumPy, SciPy, Rasterio, Shapely, Affine)
pip install --pre canopyaero

# 2. Core + Numba JIT acceleration for city-scale raster ray sweeping
pip install --pre "canopyaero[fast]"

# 3. Core + xarray, GeoPandas, and PyArrow export adapters
pip install --pre "canopyaero[io]"

# 4. Recommended full stack (JIT acceleration + all I/O adapters)
pip install --pre "canopyaero[all]"
```

Requires Python 3.11 or newer.

---

## Quickstart

### Example A: Minimal example (no external files)

Runs immediately with the minimal core install (`pip install --pre canopyaero`), comparing summer leaf-on (`P3D = 0.20`) versus winter leaf-off (`P3D = 0.60`) aerodynamics using Kent et al. (2017b) on Kanda et al. (2013):

```python
from canopyaero import compute_roughness

# Pre-computed morphometry for a mixed residential neighborhood (buildings + trees)
neighborhood = {
    "lambda_p": 0.35,
    "lambda_p_bldg": 0.20,
    "lambda_p_veg": 0.15,
    "lambda_f": 0.30,
    "lambda_f_bldg": 0.18,
    "lambda_f_veg": 0.12,
    "h_mean": 14.0,   # mean element height AGL (m)
    "h_std": 5.0,     # height standard deviation σH (m)
    "h_max": 35.0,    # maximum element height Hmax (m)
}

for season, p3d in [("Leaf-on (summer)", 0.20), ("Leaf-off (winter)", 0.60)]:
    aero = compute_roughness(
        neighborhood,
        method="kent",
        kent_base="kanda",
        drag_curve="guan2003",
        porosity=p3d,
        reference_height=40.0,
    )
    print(f"{season:18s} | zd = {aero['zd']:.2f} m | z0 = {aero['z0']:.2f} m")
```

### Example B: City-scale out-of-core raster pipeline

Streams co-registered Above-Sea-Level (`asl`) GeoTIFFs directly from disk in `float32` windows (`< 1 GiB` peak RAM on 10 × 10 km domains), evaluates arbitrary neighborhood polygons, and exports CF-1.12 NetCDF plus a minimal SUEWS/SuPy parameter dictionary (requires `canopyaero[io]` or `canopyaero[all]`):

```python
import geopandas as gpd
import numpy as np
from canopyaero import compute_morphometry, compute_roughness
from canopyaero.export import to_suews_dict

zones = gpd.read_file("neighborhoods_utm.gpkg")

# Step 1: Out-of-core directional morphometry (36 azimuths x 5 m vertical bins)
morpho = compute_morphometry(
    dsm="city_dsm_asl.tif",
    cdsm="city_cdsm_asl.tif",
    dem="city_dem_asl.tif",
    zones=zones,
    height_mode="asl",                      # subtract DEM for ASL inputs
    overlap_policy="building_precedence",   # preserve canopy while keeping λp <= 1.0
    raster_method="ray_bilinear",           # bilinear ray sweep on native grid
    min_element_height=2.0,
    hmax_clip_quantile=0.995,               # clip sparse rooftop/crane spikes
    azimuth_count=36,
    z_bins=np.arange(0.0, 105.0, 5.0),
)

# Step 2: Coupled porous-vegetation aerodynamics
aero = compute_roughness(
    morpho,
    method="kent",
    kent_base="kanda",
    drag_curve="guan2003",
    porosity=0.40,
    reference_height=45.0,
)

# Step 3: Export CF-1.12 NetCDF and version-agnostic SUEWS morphometry dict
aero.to_netcdf("neighborhood_aerodynamics.nc")
suews_params = to_suews_dict(aero, region=0, azimuth_reduction="mean")
```

---

## Scientific Validation

Unit and integration tests cover analytical geometries, tile-seam invariance, Numba/NumPy parity, and streaming memory bounds ([`tests/`](https://github.com/zunaidFarouque/canopyaero/tree/main/tests)). External validation against published Macdonald et al. (1998), Raupach (1994), Millward-Hopkins et al. (2011), Kanda et al. (2013), and Kent et al. (2017a, 2017b) benchmarks lives in [`benchmarks_external/validate_against_literature.py`](https://github.com/zunaidFarouque/canopyaero/blob/main/benchmarks_external/validate_against_literature.py) (including regression guards for printed sign-drop errata on Kanda's `c0 = -0.17` and `c1 = -0.77`, denominator grouping across the Millward-Hopkins `λp = 0.19` splice, and Guan 2003 vs. Guan 2000 drag-curve behavior).

---

## Scope & Current Limitations

- **Millward-Hopkins (2011) sheltering:** Uses the closed-form bulk unsheltered frontal area approximation rather than 3D building-by-building sheltering integrals.
- **Attached row-house polygons:** Raw attached footprints (such as undissolved OSM building polygons) currently project shared interior walls individually. Party-wall sheltering is planned for `v0.6`.
- **Out-of-scope preprocessing:** Raw LiDAR `.las`/`.laz` gridding and full SUEWS YAML generation are intentionally out of scope (see [`docs/SCOPE.md`](https://github.com/zunaidFarouque/canopyaero/blob/main/docs/SCOPE.md)).

---

## Project Status & Roadmap

`canopyaero` is currently in **public alpha (`v0.5.0a1`)**. The core four-module engine (`io_validate`, `geometry`, `roughness`, `export`) is implemented and test-verified. Minor API refinements may occur prior to `v1.0.0`.

* **`v0.5` (Current):** Core raster/vector morphometry, all 5 aerodynamic solvers, porous-vegetation drag coupling, out-of-core streaming, and CF-1.12 / GeoParquet / SUEWS export adapters.
* **`v0.6`:** Attached-building party-wall sheltering refinements for 2.5D vector footprints and a dedicated documentation site with worked tutorials.
* **`v0.9`:** Five-city open-data sensitivity benchmarks (Helsinki, Berlin, NYC, Zurich, Miami-Dade) and `conda-forge` distribution.
* **`v1.0`:** API stability freeze and peer-reviewed software release.

### Documentation & Contributing

* [Scope and Non-Goals](https://github.com/zunaidFarouque/canopyaero/blob/main/docs/SCOPE.md)
* [Architecture Specification](https://github.com/zunaidFarouque/canopyaero/blob/main/docs/ARCHITECTURE.md)
* [Contributing Guide](https://github.com/zunaidFarouque/canopyaero/blob/main/CONTRIBUTING.md)
* [Changelog](https://github.com/zunaidFarouque/canopyaero/blob/main/CHANGELOG.md)

---

## Citation

If you use `canopyaero` in your research, please cite the software alongside the underlying aerodynamic parameterization papers (Macdonald et al., 1998; Raupach, 1994; Millward-Hopkins et al., 2011; Kanda et al., 2013; Kent et al., 2017a, 2017b):

```bibtex
@software{farouque2026canopyaero,
  author  = {Farouque, Md Zunaid},
  title   = {canopyaero: Headless pure-Python urban aerodynamic morphometry and porous-vegetation roughness engine},
  year    = {2026},
  version = {0.5.0a1},
  url     = {https://github.com/zunaidFarouque/canopyaero},
  license = {MIT}
}
```

## License

Released under the [MIT License](https://github.com/zunaidFarouque/canopyaero/blob/main/LICENSE).
