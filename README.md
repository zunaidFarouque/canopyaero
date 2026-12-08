# `canopyaero`

**Headless, pure-Python urban aerodynamic morphometry and porous-vegetation surface roughness engine.**

[![CI](https://github.com/zunaidFarouque/canopyaero/actions/workflows/ci.yml/badge.svg)](https://github.com/zunaidFarouque/canopyaero/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Status: Pre-Alpha](https://img.shields.io/badge/status-0.1.0.dev0%20Pre--Alpha-orange.svg)](#project-status--roadmap)

---

## What is `canopyaero`?

`canopyaero` is a standalone, MIT-licensed Python library for computing directional urban morphometric parameters ($\lambda_p$, $\lambda_f(\theta)$, vertical profiles $a_F(z, \theta)$, height moments) and joint building–vegetation aerodynamic roughness parameters ($z_0$, $z_d$) from raster DSM/CDSM/DEM inputs or 2.5D vector footprints. Designed for urban climate modelers, eddy-covariance flux-tower researchers, and GIS scientists, it runs headlessly on standard PyPI stacks without desktop GIS or Qt dependencies.

## Why `canopyaero`?

| Capability | `canopyaero` | UMEP / QGIS | `naturf` |
| :--- | :--- | :--- | :--- |
| **Execution & License** | Headless PyPI (`MIT`) | Desktop QGIS/Qt GUI (`GPL-3.0`) | Pure Python (`BSD-3-Clause`) |
| **Vegetation Aerodynamics** | Unified headless Kent (2017b) + selectable Guan (2000/2003) | Manual multi-step QGIS workflow | Solid buildings only (no trees) |
| **Directional & Vertical Resolution** | Arbitrary azimuths (36 default) & uncapped `z_bins` | Arbitrary azimuths & fixed/custom bins | 4 cardinal directions; capped at 75 m |
| **Oblique-Angle Accuracy** | 0.00% vector edge-normal; wide-step bilinear raster ray sweep | Pixel-face / raster rotation | Building footprint projection |
| **Evaluation Domains** | Arbitrary polygons + 2D flux-footprint weight grids | Axis-aligned rectangular grids | WRF NUDAPT-44 grid packing |
| **City-Scale Memory (10×10 km @ 1 m)** | `< 1 GiB` peak RSS (`float32` windowed streaming) | In-memory / QGIS tile limits | Heavy HPC scaling |

## Project Status & Roadmap

> **Note:** `canopyaero` is currently at **`0.1.0.dev0` (Pre-Alpha)**. The public repository scaffold, CI pipeline, exception/warning hierarchy, and typed API contracts are in place; mathematical and geometric kernels are being implemented sequentially via strict Test-Driven Development (TDD).

- [x] **`v0.1` (Completed):** Public MIT repository scaffold, CI matrix, exception/warning hierarchy, Numba/NumPy backend dispatch, and typed API stubs.
- [ ] **`v0.5` (In Progress):** Core TDD implementation of `io_validate`, `roughness`, `geometry` (2.5D vector normals + wide-step bilinear ray sweep), and `export` (`xarray`, GeoParquet, `to_suews_dict`).
- [ ] **`v0.9`:** Real-world multi-city urban validation benchmarks, performance profiling, and user tutorials.
- [ ] **`v1.0`:** Stable PyPI & conda-forge release.

## Target API Preview

*The snippet below illustrates the target **v1.0 API** (currently raising `NotImplementedError` in `0.1.0.dev0` until TDD implementation completes):*

```python
import geopandas as gpd
import numpy as np
from canopyaero import compute_morphometry, compute_roughness
from canopyaero.export import to_suews_dict

zones = gpd.read_file("neighborhoods_utm32n.gpkg")

# 1. Stream 1 m GeoTIFFs out-of-core in float32 windows (<1 GiB RAM)
morpho = compute_morphometry(
    dsm="city_dsm_asl.tif",
    cdsm="city_cdsm_asl.tif",
    dem="city_dem_asl.tif",
    zones=zones,
    height_mode="asl",
    overlap_policy="building_precedence",
    raster_method="ray_bilinear",
    hmax_clip_quantile=0.995,
    azimuth_count=36,
    z_bins=np.arange(0.0, 105.0, 5.0),
)

# 2. Compute Kent et al. (2017b) joint porous-vegetation roughness on Kanda (2013) base
aero = compute_roughness(
    morpho,
    method="kent",
    kent_base="kanda",
    drag_curve="guan2003",
    porosity=0.60,
    reference_height=40.0,
)

# 3. Export version-agnostic SUEWS morphometry dictionary
suews_patch = to_suews_dict(aero, region=0, azimuth_reduction="mean")
```

## Installation (Development)

```bash
git clone https://github.com/zunaidFarouque/canopyaero.git
cd canopyaero
pip install -e ".[dev]"
```

Optional extras will split acceleration (`canopyaero[fast]` for Numba) and high-level GIS containers (`canopyaero[io]` for `xarray`, `geopandas`, and `pyarrow`).

## Documentation

- [Scope & Permanent v1.0 Non-Goals](docs/SCOPE.md)
- [Architecture, Memory Budget & Output Schema](docs/ARCHITECTURE.md)
- [Contributing & TDD Guidelines](CONTRIBUTING.md)

## Open-Science & Reproducibility

All aerodynamic formulations and geometric kernels in `canopyaero` are implemented independently from peer-reviewed boundary-layer meteorology literature. To ensure full reproducibility and zero licensing friction, automated CI tests run exclusively on deterministic, programmatically generated synthetic urban scenes (see [`CONTRIBUTING.md`](CONTRIBUTING.md) for clean-room contributor guidelines).

## How to Cite

If you use `canopyaero` in your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{farouque_canopyaero,
  author  = {Farouque, Md Zunaid},
  title   = {canopyaero: Headless pure-Python urban aerodynamic morphometry and porous-vegetation roughness engine},
  url     = {https://github.com/zunaidFarouque/canopyaero},
  year    = {2026},
  version = {0.1.0.dev0},
  license = {MIT}
}
```
