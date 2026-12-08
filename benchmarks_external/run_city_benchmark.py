"""Standalone real-world validation & benchmarking harness for CanopyAero.

This script is intentionally excluded from the packaged Python wheel and
operates only on user-supplied local rasters (e.g., USGS 3DEP-derived city
DSMs/CDSMs/DEMs or manually downloaded external benchmark archives).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numpy as np
import psutil
import rasterio
import xarray as xr
from shapely.geometry import box

from canopyaero import (
    compute_morphometry,
    compute_roughness,
    to_geoparquet,
    to_suews_dict,
)


@dataclass(frozen=True)
class MorphometryBenchmark:
    """Timing and memory metrics for one morphometry raster method run."""

    raster_method: Literal["ray_bilinear", "gradient_smooth"]
    elapsed_s: float
    rss_before_mib: float
    rss_after_mib: float
    peak_rss_mib: float
    warning_types: tuple[str, ...]
    dataset: xr.Dataset


@dataclass(frozen=True)
class RoughnessSummaryRow:
    """Single row in the physical sanity comparison table."""

    label: str
    lambda_p: float
    lambda_p_bldg: float
    lambda_p_veg: float
    overlap_fraction: float
    nodata_fraction: float
    h_mean: float
    h_max_raw: float
    h_p995: float
    spike_inflation_pct: float
    z0: float
    zd: float
    flags: str


def _get_rss_and_peak_mib(proc: psutil.Process) -> tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) using psutil."""
    mem = proc.memory_info()
    rss_mib = float(mem.rss) / (1024.0 * 1024.0)
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    peak_mib = max(rss_mib, float(peak_bytes) / (1024.0 * 1024.0))
    return rss_mib, peak_mib


def _load_or_build_zones(
    dsm_path: Path,
    zones_path: Path | None,
    grid_size_m: float | None,
) -> gpd.GeoDataFrame | None:
    """Load user zones or build a regular grid over the DSM bounds if requested."""
    if zones_path is not None:
        if not zones_path.exists():
            raise FileNotFoundError(f"Zones file not found: {zones_path}")
        if zones_path.suffix.lower() in {".parquet", ".geoparquet"}:
            return gpd.read_parquet(zones_path)
        return gpd.read_file(zones_path)

    if grid_size_m is None:
        return None

    if grid_size_m <= 0.0:
        raise ValueError(f"--grid-size-m must be positive; got {grid_size_m}.")

    with rasterio.open(dsm_path) as src:
        if src.crs is None:
            raise ValueError(
                f"Cannot generate metric grid: DSM {dsm_path} has no embedded CRS."
            )
        left, bottom, right, top = src.bounds
        crs = src.crs

    xs = np.arange(left, right, grid_size_m, dtype=np.float64)
    ys = np.arange(bottom, top, grid_size_m, dtype=np.float64)
    geoms = [
        box(
            float(x0),
            float(y0),
            min(float(x0 + grid_size_m), float(right)),
            min(float(y0 + grid_size_m), float(top)),
        )
        for y0 in ys
        for x0 in xs
    ]
    zone_ids = [f"cell_{idx:04d}" for idx in range(len(geoms))]
    return gpd.GeoDataFrame({"zone_id": zone_ids}, geometry=geoms, crs=crs)


def _nanmean_scalar(ds: xr.Dataset, var_name: str) -> float:
    """Safely compute nanmean over all regions/azimuths for a dataset variable."""
    if var_name not in ds.data_vars:
        return float("nan")
    arr = np.asarray(ds[var_name].values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _format_flags(ds: xr.Dataset, warning_types: tuple[str, ...]) -> str:
    """Summarize boolean QA flags in the dataset and captured Python warnings."""
    active: list[str] = []
    for flag_var in (
        "rsl_warning",
        "kanda_clamped",
        "domain_bound_flagged",
        "zero_element_flag",
    ):
        if flag_var in ds.data_vars:
            vals = np.asarray(ds[flag_var].values, dtype=bool)
            if bool(np.any(vals)):
                active.append(flag_var)
    for wname in warning_types:
        if wname not in active:
            active.append(wname)
    return ",".join(active) if active else "none"


def _run_morphometry_benchmark(
    *,
    dsm_path: Path,
    cdsm_path: Path | None,
    dem_path: Path | None,
    zones: gpd.GeoDataFrame | None,
    height_mode: Literal["agl", "asl"],
    raster_method: Literal["ray_bilinear", "gradient_smooth"],
    proc: psutil.Process,
) -> MorphometryBenchmark:
    """Execute compute_morphometry() and record runtime, RSS, and warnings."""
    rss_before, _ = _get_rss_and_peak_mib(proc)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = compute_morphometry(
            dsm_path,
            cdsm=cdsm_path,
            dem=dem_path,
            zones=zones,
            height_mode=height_mode,
            raster_method=raster_method,
            return_format="xarray",
        )
    elapsed_s = time.perf_counter() - t0
    rss_after, peak_mib = _get_rss_and_peak_mib(proc)
    warning_types = tuple(sorted({w.category.__name__ for w in caught}))
    return MorphometryBenchmark(
        raster_method=raster_method,
        elapsed_s=elapsed_s,
        rss_before_mib=rss_before,
        rss_after_mib=rss_after,
        peak_rss_mib=peak_mib,
        warning_types=warning_types,
        dataset=ds,
    )


def _evaluate_roughness_suite(
    ds_morph: xr.Dataset,
    *,
    porosity_leaf_on: float,
    porosity_leaf_off: float,
) -> tuple[list[RoughnessSummaryRow], xr.Dataset]:
    """Run all 5 roughness methods and Kent drag/porosity/clipping variants."""
    configs: list[dict[str, Any]] = []
    for method in ("macdonald", "raupach", "millward_hopkins", "kanda"):
        for clip_q, clip_tag in ((None, "raw"), (0.995, "p995")):
            configs.append(
                {
                    "label": f"{method} [{clip_tag}]",
                    "method": method,
                    "hmax_clip_quantile": clip_q,
                }
            )

    for drag_curve in ("guan2000", "guan2003"):
        for season, porosity in (
            ("leaf_on", porosity_leaf_on),
            ("leaf_off", porosity_leaf_off),
        ):
            for clip_q, clip_tag in ((None, "raw"), (0.995, "p995")):
                configs.append(
                    {
                        "label": f"kent/{drag_curve}/{season} [{clip_tag}]",
                        "method": "kent",
                        "drag_curve": drag_curve,
                        "porosity": porosity,
                        "hmax_clip_quantile": clip_q,
                    }
                )

    rows: list[RoughnessSummaryRow] = []
    primary_ds: xr.Dataset | None = None

    for cfg in configs:
        label = str(cfg.pop("label"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ds_r = compute_roughness(ds_morph, **cfg)
        wnames = tuple(sorted({w.category.__name__ for w in caught}))

        if label == "kent/guan2003/leaf_on [p995]":
            primary_ds = ds_r

        rows.append(
            RoughnessSummaryRow(
                label=label,
                lambda_p=_nanmean_scalar(ds_r, "lambda_p"),
                lambda_p_bldg=_nanmean_scalar(ds_r, "lambda_p_bldg"),
                lambda_p_veg=_nanmean_scalar(ds_r, "lambda_p_veg"),
                overlap_fraction=_nanmean_scalar(ds_r, "overlap_fraction"),
                nodata_fraction=_nanmean_scalar(ds_r, "nodata_fraction"),
                h_mean=_nanmean_scalar(ds_r, "h_mean"),
                h_max_raw=_nanmean_scalar(ds_r, "h_max_raw"),
                h_p995=_nanmean_scalar(ds_r, "h_p995"),
                spike_inflation_pct=_nanmean_scalar(ds_r, "spike_inflation_pct"),
                z0=_nanmean_scalar(ds_r, "z0"),
                zd=_nanmean_scalar(ds_r, "zd"),
                flags=_format_flags(ds_r, wnames),
            )
        )

    assert primary_ds is not None
    return rows, primary_ds


def _fmt(val: float, digits: int = 3) -> str:
    if not math.isfinite(val):
        return "nan"
    return f"{val:.{digits}f}"


def _print_benchmark_summary(
    morph_runs: list[MorphometryBenchmark],
    rows: list[RoughnessSummaryRow],
) -> None:
    """Print runtime/memory comparison and the physical sanity table."""
    print("\n=== Morphometry Method Benchmark (Runtime & Memory) ===")
    print(
        f"{'Method':<18} {'Time (s)':>10} {'RSS Before (MiB)':>18} "
        f"{'RSS After (MiB)':>17} {'Peak RSS (MiB)':>16}  Warnings"
    )
    print("-" * 98)
    for m in morph_runs:
        w_str = ",".join(m.warning_types) if m.warning_types else "none"
        print(
            f"{m.raster_method:<18} {m.elapsed_s:>10.3f} {m.rss_before_mib:>18.2f} "
            f"{m.rss_after_mib:>17.2f} {m.peak_rss_mib:>16.2f}  {w_str}"
        )

    print("\n=== Physical Sanity Table (Domain / Zone Mean Across Azimuths) ===")
    header = (
        f"{'Configuration':<34} {'lp':>6} {'lp_b':>6} {'lp_v':>6} "
        f"{'ovlp':>6} {'ndat':>6} {'h_mn':>7} {'h_raw':>7} {'hp995':>7} "
        f"{'spk%':>7} {'z0':>7} {'zd':>7}  Flags/Warnings"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.label:<34} "
            f"{_fmt(r.lambda_p):>6} {_fmt(r.lambda_p_bldg):>6} "
            f"{_fmt(r.lambda_p_veg):>6} {_fmt(r.overlap_fraction):>6} "
            f"{_fmt(r.nodata_fraction):>6} {_fmt(r.h_mean, 2):>7} "
            f"{_fmt(r.h_max_raw, 2):>7} {_fmt(r.h_p995, 2):>7} "
            f"{_fmt(r.spike_inflation_pct, 2):>7} {_fmt(r.z0):>7} "
            f"{_fmt(r.zd, 2):>7}  {r.flags}"
        )


def _export_and_verify(
    ds_out: xr.Dataset,
    *,
    zones: gpd.GeoDataFrame | None,
    out_dir: Path,
    stem: str,
) -> None:
    """Write NetCDF, GeoParquet 1.1.0, and SUEWS JSON, then verify reloads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    nc_path = out_dir / f"{stem}.nc"
    pq_path = out_dir / f"{stem}.parquet"
    json_path = out_dir / f"{stem}_suews.json"

    ds_out.to_netcdf(nc_path)
    to_geoparquet(ds_out, pq_path, zones=zones, schema_version="1.1.0")

    region_ids = ds_out.coords["region"].values.tolist()
    suews_payload = {str(rid): to_suews_dict(ds_out, region=rid) for rid in region_ids}
    json_path.write_text(json.dumps(suews_payload, indent=2), encoding="utf-8")

    # Reload verification
    with xr.open_dataset(nc_path) as ds_reloaded:
        if set(ds_reloaded.data_vars) != set(ds_out.data_vars):
            raise RuntimeError("NetCDF reload verification failed: data_vars mismatch.")
        if dict(ds_reloaded.sizes) != dict(ds_out.sizes):
            raise RuntimeError("NetCDF reload verification failed: sizes mismatch.")

    gdf_reloaded = gpd.read_parquet(pq_path)
    if len(gdf_reloaded) != len(region_ids):
        raise RuntimeError("GeoParquet reload verification failed: row count mismatch.")

    json_reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    if set(json_reloaded.keys()) != {str(rid) for rid in region_ids}:
        raise RuntimeError("SUEWS JSON reload verification failed: region mismatch.")

    print("\n=== Export & Reload Verification ===")
    print(f"  NetCDF (.nc)        : {nc_path} [OK, {len(ds_out.data_vars)} vars]")
    print(f"  GeoParquet 1.1.0    : {pq_path} [OK, {len(gdf_reloaded)} zone(s)]")
    print(f"  SUEWS JSON (.json)  : {json_path} [OK, {len(json_reloaded)} zone(s)]")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the city benchmark harness."""
    parser = argparse.ArgumentParser(
        description=(
            "Run CanopyAero real-world validation benchmarks across morphometry "
            "and roughness methods and verify CF-NetCDF, GeoParquet 1.1.0, and "
            "SUEWS exports."
        )
    )
    parser.add_argument(
        "--dsm",
        type=Path,
        required=True,
        help="Path to the input Digital Surface Model (GeoTIFF).",
    )
    parser.add_argument(
        "--cdsm",
        type=Path,
        default=None,
        help="Optional path to the Canopy Digital Surface Model (GeoTIFF).",
    )
    parser.add_argument(
        "--dem",
        type=Path,
        default=None,
        help="Optional path to the Digital Elevation Model (GeoTIFF).",
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=None,
        help=(
            "Optional path to vector zones (GeoPackage/Shapefile/GeoParquet). "
            "If omitted, uses --grid-size-m or runs whole-domain."
        ),
    )
    parser.add_argument(
        "--grid-size-m",
        type=float,
        default=None,
        help=("Optional square grid cell size in CRS meters when --zones is omitted."),
    )
    parser.add_argument(
        "--height-mode",
        choices=("agl", "asl"),
        default="agl",
        help="Input height convention for DSM/CDSM (default: agl).",
    )
    parser.add_argument(
        "--porosity-leaf-on",
        type=float,
        default=0.20,
        help="Leaf-on vegetation porosity P3D for Kent roughness (default: 0.20).",
    )
    parser.add_argument(
        "--porosity-leaf-off",
        type=float,
        default=0.60,
        help="Leaf-off vegetation porosity P3D for Kent roughness (default: 0.60).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmarks_external/outputs"),
        help=(
            "Output directory for NetCDF, GeoParquet, and SUEWS JSON exports "
            "(default: benchmarks_external/outputs)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the external city benchmark CLI."""
    args = build_parser().parse_args(argv)
    if not args.dsm.exists():
        raise FileNotFoundError(f"DSM file not found: {args.dsm}")

    zones_gdf = _load_or_build_zones(args.dsm, args.zones, args.grid_size_m)
    proc = psutil.Process()

    morph_ray = _run_morphometry_benchmark(
        dsm_path=args.dsm,
        cdsm_path=args.cdsm,
        dem_path=args.dem,
        zones=zones_gdf,
        height_mode=args.height_mode,
        raster_method="ray_bilinear",
        proc=proc,
    )
    morph_grad = _run_morphometry_benchmark(
        dsm_path=args.dsm,
        cdsm_path=args.cdsm,
        dem_path=args.dem,
        zones=zones_gdf,
        height_mode=args.height_mode,
        raster_method="gradient_smooth",
        proc=proc,
    )

    rows, primary_ds = _evaluate_roughness_suite(
        morph_ray.dataset,
        porosity_leaf_on=args.porosity_leaf_on,
        porosity_leaf_off=args.porosity_leaf_off,
    )

    _print_benchmark_summary([morph_ray, morph_grad], rows)
    _export_and_verify(
        primary_ds,
        zones=zones_gdf,
        out_dir=args.out_dir,
        stem=args.dsm.stem,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
