"""End-to-end integration tests for canopyaero._api and top-level public facade."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box

import canopyaero
from canopyaero.io_validate.exceptions import (
    CanopyAeroError,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
)

OPTIONAL_IO_PKGS = frozenset({"xarray", "geopandas", "pyarrow"})


def _write_geotiff(
    path: Path,
    arr: npt.NDArray[np.float32],
    transform: Affine,
    crs: CRS,
) -> Path:
    """Write a synthetic single-band GeoTIFF."""
    h, w = arr.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(arr, 1)
    return path


# ---------------------------------------------------------------------------
# Integration Test 1: Public Surface & Minimal-Core Pipeline
# ---------------------------------------------------------------------------


def test_top_level_public_surface_and_minimal_core_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 1: Verify __all__ surface and minimal-core dict -> roughness -> suews."""
    expected_exports = {
        "__version__",
        "compute_morphometry",
        "compute_vector_morphometry",
        "compute_roughness",
        "to_xarray",
        "to_geoparquet",
        "to_suews_dict",
        "CanopyAeroError",
        "GeographicCRSError",
        "HeightDatumError",
        "GridAlignmentError",
        "OverlapConflictError",
        "CanopyAeroWarning",
        "AnisotropicPixelWarning",
        "SpikeInflationWarning",
        "RoughnessSublayerWarning",
        "DomainBoundWarning",
    }
    assert expected_exports.issubset(set(canopyaero.__all__))

    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in OPTIONAL_IO_PKGS:
            raise ImportError(f"Simulated missing optional package: {name}")
        return real_import(name, *args, **kwargs)

    for pkg in list(sys.modules):
        if pkg.split(".")[0] in OPTIONAL_IO_PKGS:
            monkeypatch.delitem(sys.modules, pkg, raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    dsm = np.zeros((60, 60), dtype=np.float32)
    dsm[15:45, 15:45] = 14.0
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000060.0)

    morpho = canopyaero.compute_morphometry(
        dsm, transform=tfm, crs="EPSG:32631", azimuth_count=8, return_format="dict"
    )
    assert isinstance(morpho, dict)
    aero = canopyaero.compute_roughness(morpho, method="kent")
    assert isinstance(aero, dict)
    suews = canopyaero.to_suews_dict(aero, region=0)
    assert suews["bldgh"] is not None and suews["bldgh"] > 0.0
    assert suews["faibldg"] is not None and suews["faibldg"] > 0.0
    assert suews["sfr_bldgs"] is not None and suews["sfr_bldgs"] > 0.0
    assert suews["z0m_in"] is not None and suews["z0m_in"] > 0.0
    assert suews["zdm_in"] is not None and suews["zdm_in"] > 0.0

    with pytest.raises(ImportError, match=r'pip install "canopyaero\[io\]"'):
        canopyaero.compute_morphometry(
            dsm, transform=tfm, crs="EPSG:32631", return_format="xarray"
        )
    dummy: Any = None
    with pytest.raises(ImportError, match=r'pip install "canopyaero\[io\]"'):
        canopyaero.compute_vector_morphometry(dummy, return_format="geodataframe")


# ---------------------------------------------------------------------------
# Integration Test 2: Blueprint Example 1 (ASL GeoTIFF -> NetCDF -> SUEWS)
# ---------------------------------------------------------------------------


def test_example1_end_to_end_asl_geotiff_netcdf_suews(tmp_path: Path) -> None:
    """Test 2: Blueprint Example 1 ASL GeoTIFFs -> NetCDF -> SUEWS."""
    gpd = pytest.importorskip("geopandas")
    xr = pytest.importorskip("xarray")

    crs = CRS.from_epsg(32631)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000100.0)
    dem = np.full((100, 100), 150.0, dtype=np.float32)
    dsm = dem.copy()
    dsm[10:40, 10:40] = 166.0
    cdsm = dem.copy()
    cdsm[60:90, 60:90] = 162.0

    dsm_p = _write_geotiff(tmp_path / "dsm.tif", dsm, tfm, crs)
    cdsm_p = _write_geotiff(tmp_path / "cdsm.tif", cdsm, tfm, crs)
    dem_p = _write_geotiff(tmp_path / "dem.tif", dem, tfm, crs)

    zones = gpd.GeoDataFrame(
        geometry=[
            box(500000.0, 4000050.0, 500050.0, 4000100.0),
            box(500050.0, 4000000.0, 500100.0, 4000050.0),
        ],
        index=["north_west", "south_east"],
        crs="EPSG:32631",
    )

    morpho = canopyaero.compute_morphometry(
        dsm=dsm_p,
        cdsm=cdsm_p,
        dem=dem_p,
        zones=zones,
        height_mode="asl",
        z_bins=np.arange(0.0, 30.0, 5.0),
        azimuth_count=12,
    )
    with pytest.warns(RoughnessSublayerWarning):
        aero = canopyaero.compute_roughness(
            morpho,
            method="kent",
            kent_base="kanda",
            drag_curve="guan2003",
            porosity=0.60,
            reference_height=30.0,
        )

    assert bool(aero["rsl_warning"].values.any())
    nc_path = tmp_path / "neighborhood_aerodynamics.nc"
    aero.to_netcdf(nc_path)
    with xr.open_dataset(nc_path) as reloaded:
        reloaded.load()
        assert reloaded.attrs["Conventions"] == "CF-1.12"
        assert reloaded["lambda_f_z"].dtype == np.float32
        assert reloaded["z0"].attrs["standard_name"] == "surface_roughness_length"

    suews = canopyaero.to_suews_dict(aero, region=0)
    assert suews["bldgh"] is not None and suews["bldgh"] > 0.0
    assert suews["z0m_in"] is not None and suews["z0m_in"] > 0.0


# ---------------------------------------------------------------------------
# Integration Test 3: Blueprint Example 2 (Vector + weight_grid + GeoParquet)
# ---------------------------------------------------------------------------


def test_example2_end_to_end_vector_weight_grid_geoparquet(
    tmp_path: Path,
) -> None:
    """Test 3: Vector footprints + weight_grid -> porosity_eff + GeoParquet 1.1.0."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("xarray")

    crs = CRS.from_epsg(32631)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000100.0)
    yy, xx = np.mgrid[0:100, 0:100]
    w_arr = np.exp(-((xx - 50.0) ** 2 + (yy - 50.0) ** 2) / (2.0 * 30.0**2)).astype(
        np.float32
    )
    w_tif = _write_geotiff(tmp_path / "footprint_weights.tif", w_arr, tfm, crs)

    buildings = gpd.GeoDataFrame(
        {"height_m": [14.0, 18.0]},
        geometry=[
            box(500010.0, 4000060.0, 500040.0, 4000090.0),
            box(500060.0, 4000010.0, 500090.0, 4000040.0),
        ],
        crs="EPSG:32631",
    )
    trees = gpd.GeoDataFrame(
        {"height_m": [10.0], "porosity_3d": [0.25]},
        geometry=[box(500010.0, 4000010.0, 500030.0, 4000030.0)],
        crs="EPSG:32631",
    )
    # Zone 0 has building + tree; Zone 1 has building-only (porosity_eff = NaN)
    zones = gpd.GeoDataFrame(
        geometry=[
            box(500000.0, 4000000.0, 500050.0, 4000100.0),
            box(500050.0, 4000000.0, 500100.0, 4000100.0),
        ],
        index=["mixed_zone", "bldg_only_zone"],
        crs="EPSG:32631",
    )

    vec_morpho = canopyaero.compute_vector_morphometry(
        buildings,
        trees=trees,
        porosity_col_tree="porosity_3d",
        zones=zones,
        weight_grid=w_tif,
        azimuth_count=12,
    )
    assert np.isnan(vec_morpho["porosity_eff"].values[1])

    aero_auto = canopyaero.compute_roughness(
        vec_morpho, method="kent", reference_height=35.0
    )
    assert np.all(np.isfinite(aero_auto["z0"].values))
    assert np.all(np.isfinite(aero_auto["zd"].values))

    aero_explicit = canopyaero.compute_roughness(
        vec_morpho.isel(region=[0]),
        method="kent",
        porosity=float(vec_morpho["porosity_eff"].isel(region=0)),
        reference_height=35.0,
    )
    np.testing.assert_allclose(
        aero_auto["z0"].isel(region=0).values,
        aero_explicit["z0"].isel(region=0).values,
        rtol=1e-12,
    )

    pq_path = tmp_path / "vec_aero.parquet"
    canopyaero.to_geoparquet(aero_auto, pq_path, schema_version="1.1.0")
    rel = gpd.read_parquet(pq_path, bbox=(500000.0, 4000000.0, 500050.0, 4000100.0))
    assert len(rel) >= 1


# ---------------------------------------------------------------------------
# Integration Test 4: GeoDataFrame return_format -> compute_roughness
# ---------------------------------------------------------------------------


def test_vector_geodataframe_return_format_into_compute_roughness() -> None:
    """Test 4: compute_vector_morphometry(return_format='geodataframe') -> roughness."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")

    buildings = gpd.GeoDataFrame(
        {"height_m": [15.0]},
        geometry=[box(500020.0, 4000020.0, 500060.0, 4000060.0)],
        crs="EPSG:32631",
    )
    trees = gpd.GeoDataFrame(
        {"height_m": [10.0], "porosity_3d": [0.35]},
        geometry=[box(500065.0, 4000020.0, 500085.0, 4000040.0)],
        crs="EPSG:32631",
    )
    zones = gpd.GeoDataFrame(
        geometry=[box(500000.0, 4000000.0, 500100.0, 4000100.0)],
        index=["z0"],
        crs="EPSG:32631",
    )

    xr_m = canopyaero.compute_vector_morphometry(
        buildings,
        trees=trees,
        porosity_col_tree="porosity_3d",
        zones=zones,
        azimuth_count=8,
        return_format="xarray",
    )
    gdf_m = canopyaero.compute_vector_morphometry(
        buildings,
        trees=trees,
        porosity_col_tree="porosity_3d",
        zones=zones,
        azimuth_count=8,
        return_format="geodataframe",
    )

    xr_a = canopyaero.compute_roughness(xr_m, method="kent")
    gdf_a = canopyaero.compute_roughness(gdf_m, method="kent")

    assert "z0_mean" in gdf_a.columns and "zd_mean" in gdf_a.columns
    np.testing.assert_allclose(
        np.asarray(gdf_a["z0"].iloc[0]), xr_a["z0"].values[0], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(gdf_a["zd"].iloc[0]), xr_a["zd"].values[0], rtol=1e-12
    )


# ---------------------------------------------------------------------------
# Integration Test 5: Crane Spike Unclipped vs Clipped
# ---------------------------------------------------------------------------


def test_crane_spike_end_to_end_unclipped_and_clipped() -> None:
    """Test 5: Unclipped and p99.5-clipped Kanda both emit SpikeInflationWarning."""
    pytest.importorskip("xarray")

    dsm = np.zeros((100, 100), dtype=np.float32)
    dsm[25:75, 25:75] = 12.0  # lp = 0.25
    dsm[50, 50] = 80.0  # single crane spike
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000100.0)

    m_raw = canopyaero.compute_morphometry(
        dsm, transform=tfm, crs="EPSG:32631", hmax_clip_quantile=None, azimuth_count=4
    )
    m_clip = canopyaero.compute_morphometry(
        dsm, transform=tfm, crs="EPSG:32631", hmax_clip_quantile=0.995, azimuth_count=4
    )

    with pytest.warns(SpikeInflationWarning):
        a_raw = canopyaero.compute_roughness(m_raw, method="kanda")
    with pytest.warns(SpikeInflationWarning):
        a_clip = canopyaero.compute_roughness(m_clip, method="kanda")

    assert float(a_raw["spike_inflation_pct"].values[0]) > 5.0
    np.testing.assert_allclose(
        a_raw["spike_inflation_pct"].values,
        a_clip["spike_inflation_pct"].values,
        rtol=1e-12,
    )
    assert float(a_raw["zd"].values[0, 0]) > float(a_clip["zd"].values[0, 0])

    with pytest.warns(SpikeInflationWarning):
        a_post_clip = canopyaero.compute_roughness(
            m_raw, method="kanda", hmax_clip_quantile=0.995
        )
    np.testing.assert_allclose(
        a_post_clip["zd"].values, a_clip["zd"].values, rtol=1e-12
    )

    with pytest.raises(CanopyAeroError, match="post-streaming"):
        canopyaero.compute_roughness(m_raw, method="kanda", hmax_clip_quantile=0.99)


# ---------------------------------------------------------------------------
# Integration Test 6: Input Immutability and Manual Dict
# ---------------------------------------------------------------------------


def test_compute_roughness_input_immutability_and_manual_dict() -> None:
    """Test 6: Caller containers stay untouched; manual dict works for all methods."""
    xr = pytest.importorskip("xarray")
    gpd = pytest.importorskip("geopandas")

    manual_dict: dict[str, Any] = {"lambda_p": 0.25, "lambda_f": 0.20, "h_mean": 12.0}
    orig_keys = set(manual_dict.keys())
    for m in ("kent", "macdonald", "raupach", "millward_hopkins", "kanda"):
        meth: Any = m
        out = canopyaero.compute_roughness(manual_dict, method=meth)
        assert isinstance(out, dict)
        assert set(manual_dict.keys()) == orig_keys
        assert float(out["z0"]) > 0.0 and float(out["zd"]) >= 0.0

    ds_in = xr.Dataset(
        data_vars={
            "lambda_p": (("region",), np.array([0.25])),
            "lambda_f": (("region", "azimuth"), np.array([[0.20, 0.22]])),
            "h_mean": (("region",), np.array([12.0])),
        },
        coords={"region": [0], "azimuth": [0.0, 90.0]},
    )
    ds_out = canopyaero.compute_roughness(ds_in, method="macdonald")
    assert "z0" not in ds_in.data_vars and "z0" in ds_out.data_vars

    gdf_in = gpd.GeoDataFrame(
        {
            "region": [0],
            "lambda_p": [0.25],
            "lambda_f": [[0.20, 0.22]],
            "h_mean": [12.0],
        },
        geometry=[box(0, 0, 100, 100)],
        crs="EPSG:32631",
    )
    gdf_out = canopyaero.compute_roughness(gdf_in, method="macdonald")
    assert "z0" not in gdf_in.columns and "z0" in gdf_out.columns
