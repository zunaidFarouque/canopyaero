"""Out-of-core metropolitan-scale streaming memory benchmarks for Module 3."""

from __future__ import annotations

import gc
import os
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.windows import Window
from shapely.geometry import box

from canopyaero.geometry import (
    DirectionalAccumulator,
    RegionAccumulator,
    accumulate_raster_morphometry,
)
from canopyaero.geometry import ray_sweep as _ray_sweep_mod


def test_synthetic_tiled_streaming_peak_rss_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Benchmark 1: 10,000x10,000 tiled GeoTIFF streaming stays < 1.0 GiB RSS."""
    height, width = 10_000, 10_000
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000000.0 + height)
    crs = CRS.from_epsg(32631)
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": -9999.0,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
    }

    dsm_path = tmp_path / "city_dsm_10km.tif"
    cdsm_path = tmp_path / "city_cdsm_10km.tif"

    # Build 64 deterministic 640x640 m zones spanning all 25 windows (tile_size=2048)
    zones = []
    coords_1d = [200.0 + i * 1250.0 for i in range(8)]
    for y0 in coords_1d:
        for x0 in coords_1d:
            zones.append(
                box(
                    500000.0 + x0,
                    4000000.0 + y0,
                    500000.0 + x0 + 640.0,
                    4000000.0 + y0 + 640.0,
                )
            )

    # Write sparse 10,000x10,000 GeoTIFFs in 1024-row strips (compressed ~15 MB)
    strip_rows = 1024
    for path, h_val in ((dsm_path, 15.0), (cdsm_path, 20.0)):
        with rasterio.open(path, "w", **profile) as dst:
            buf = np.zeros((strip_rows, width), dtype=np.float32)
            for r0 in range(0, height, strip_rows):
                rows = min(strip_rows, height - r0)
                buf[:rows, :] = 0.0
                if (r0 // strip_rows) % 2 == 0:
                    buf[: min(64, rows), 100:200] = h_val
                dst.write(buf[:rows], 1, window=Window(0, r0, width, rows))
            del buf

    gc.collect()
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss
    rss_samples: list[float] = []

    orig_sweep = _ray_sweep_mod.sweep_tile_directional

    def _instrumented_sweep(*args: Any, **kwargs: Any) -> Any:
        rss_samples.append(process.memory_info().rss / (1024.0 * 1024.0))
        return orig_sweep(*args, **kwargs)

    monkeypatch.setattr(_ray_sweep_mod, "sweep_tile_directional", _instrumented_sweep)
    import canopyaero.geometry as _geom_init

    monkeypatch.setattr(_geom_init, "sweep_tile_directional", _instrumented_sweep)

    tracemalloc.start()
    res = accumulate_raster_morphometry(
        dsm_path,
        cdsm=cdsm_path,
        zones=zones,
        zones_crs=crs,
        azimuth_count=36,
        z_bins=np.arange(0.0, 105.0, 5.0, dtype=np.float64),
        tile_size=2048,
        gdal_cachemax_mb=256,
        strict_agl_check=False,
    )
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_samples.append(process.memory_info().rss / (1024.0 * 1024.0))

    assert len(res.region_ids) == 64
    assert len(rss_samples) >= 25
    peak_rss_mib = max(rss_samples)
    rss_delta_mib = peak_rss_mib - baseline_rss / (1024.0 * 1024.0)
    mid = len(rss_samples) // 2
    steady_drift_mib = max(rss_samples[mid:]) - max(rss_samples[:mid])

    assert peak_py / (1024.0 * 1024.0) < 400.0
    assert rss_delta_mib < 750.0
    assert peak_rss_mib < 1024.0
    assert steady_drift_mib < 64.0


def test_region_accumulator_memory_footprint_1000_zones() -> None:
    """Benchmark 2: 1,000 RegionAccumulators + DirectionalAccumulator < 110 MiB."""
    gc.collect()
    tracemalloc.start()

    azimuths = np.linspace(0.0, 360.0, 36, endpoint=False, dtype=np.float64)
    z_edges = np.linspace(0.0, 100.0, 101, dtype=np.float64)
    accs = [RegionAccumulator(region_id=i) for i in range(1000)]
    dir_acc = DirectionalAccumulator.create(
        n_regions=1000, azimuths=azimuths, z_bin_edges=z_edges
    )

    h_batch = np.linspace(2.0, 45.0, 50, dtype=np.float64)
    w_batch = np.ones(50, dtype=np.float64)
    for acc in accs:
        acc.update_weighted_batch(h_batch, w_batch)

    current_py, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert dir_acc.af_bldg.shape == (1000, 36)
    assert peak_py / (1024.0 * 1024.0) < 110.0
    assert current_py / (1024.0 * 1024.0) < 110.0
