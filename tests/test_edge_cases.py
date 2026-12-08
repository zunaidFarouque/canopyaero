"""Execution-verified adversarial edge-case tests across module seams."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from shapely.geometry import box

import canopyaero as ca


def _write_geotiff(
    path: Path,
    arr: np.ndarray,
    transform: Affine,
    crs: CRS,
    nodata: float | None = -9999.0,
) -> Path:
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": str(arr.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
    return path


def test_seam_gradient_smooth_z_bins_roughness_geoparquet_netcdf(
    tmp_path: Path,
) -> None:
    """gradient_smooth + z_bins -> compute_roughness -> to_geoparquet & to_netcdf."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    pytest.importorskip("pyarrow")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((20, 20), dtype=np.float32)
    dsm[4:10, 4:10] = 12.0
    cdsm = np.zeros((20, 20), dtype=np.float32)
    cdsm[12:17, 12:17] = 8.0

    zones = gpd.GeoDataFrame(
        {"zone_name": ["z1"]},
        geometry=[box(500000.0, 5000080.0, 500020.0, 5000100.0)],
        crs=crs,
    )

    with pytest.warns(UserWarning, match="gradient_smooth"):
        ds = ca.compute_morphometry(
            dsm,
            cdsm=cdsm,
            zones=zones,
            transform=transform,
            crs=crs,
            raster_method="gradient_smooth",
            z_bins=[0.0, 5.0, 10.0, 15.0],
            azimuth_count=4,
        )
    assert np.all(np.isnan(ds["lambda_f_z"].values))

    ds_r = ca.compute_roughness(ds, method="kent")
    pq_path = ca.to_geoparquet(ds_r, tmp_path / "grad.parquet")
    assert pq_path.exists()
    loaded_gdf = gpd.read_parquet(pq_path)
    assert len(loaded_gdf) == 1

    nc_path = tmp_path / "grad.nc"
    ds_r.to_netcdf(nc_path)
    assert nc_path.exists()


def test_seam_vector_no_trees_kent_and_suews() -> None:
    """Verify vector morphometry without trees -> roughness -> SUEWS dict."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    crs = CRS.from_epsg(32632)
    bldgs = gpd.GeoDataFrame(
        {"height_m": [10.0, 14.0]},
        geometry=[
            box(500002.0, 5000002.0, 500008.0, 5000008.0),
            box(500012.0, 5000012.0, 500018.0, 5000018.0),
        ],
        crs=crs,
    )
    zones = gpd.GeoDataFrame(
        {"id": ["zone_a"]},
        geometry=[box(500000.0, 5000000.0, 500025.0, 5000025.0)],
        crs=crs,
    ).set_index("id")

    ds = ca.compute_vector_morphometry(
        bldgs,
        trees=None,
        zones=zones,
        azimuth_count=4,
    )
    ds_r = ca.compute_roughness(ds, method="kent")
    suews = ca.to_suews_dict(ds_r, region="zone_a")
    assert suews["bldgh"] is not None
    assert suews["z0m_in"] is not None
    assert suews["zdm_in"] is not None
    assert suews["vegh"] == 0.0
    assert suews["faiveg"] == 0.0
    assert suews["sfr_veg"] == 0.0


def test_seam_south_up_geotiff_arbitrary_polygons_asl(tmp_path: Path) -> None:
    """South-up GeoTIFF (e > 0) + arbitrary polygons + height_mode='asl'."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    crs = CRS.from_epsg(32632)
    # South-up: row 0 is at y=5000080, row 20 is at y=5000100 (e = +1.0)
    south_up_tfm = Affine(1.0, 0.0, 500000.0, 0.0, 1.0, 5000080.0)
    dem = np.full((20, 20), 100.0, dtype=np.float32)
    dsm = np.full((20, 20), 100.0, dtype=np.float32)
    dsm[5:12, 5:12] = 112.0  # 12m AGL building

    dsm_path = _write_geotiff(tmp_path / "dsm_su.tif", dsm, south_up_tfm, crs)
    dem_path = _write_geotiff(tmp_path / "dem_su.tif", dem, south_up_tfm, crs)

    zones = gpd.GeoDataFrame(
        geometry=[
            box(500002.0, 5000082.0, 500018.0, 5000098.0),
        ],
        crs=crs,
    )
    ds = ca.compute_morphometry(
        dsm_path,
        dem=dem_path,
        zones=zones,
        height_mode="asl",
        azimuth_count=4,
        tile_size=10,
    )
    ds_r = ca.compute_roughness(ds, method="kanda")
    assert np.isfinite(ds_r["h_mean"].values[0])
    assert np.all(np.isfinite(ds_r["z0"].values[0]))
    assert float(ds_r["h_max"].values[0]) == pytest.approx(12.0, abs=1e-4)


def test_seam_single_and_multi_region_nan_outside_az1_slivers() -> None:
    """Verify single-region, all-NaN, outside-bounds, az=1, and 1x5/5x1 slivers."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((20, 20), dtype=np.float32)
    dsm[2:8, 2:8] = 10.0
    dsm[10:20, 0:10] = np.nan

    ds_single = ca.compute_morphometry(
        dsm,
        transform=transform,
        crs=crs,
        azimuth_count=1,
    )
    ds_single_r = ca.compute_roughness(ds_single, method="kent")
    assert ds_single_r["z0"].shape == (1, 1)

    zones = gpd.GeoDataFrame(
        {
            "name": ["valid", "all_nan", "outside", "sliver_1x5", "sliver_5x1"],
        },
        geometry=[
            box(500000.0, 5000090.0, 500010.0, 5000100.0),
            box(500000.0, 5000080.0, 500010.0, 5000090.0),
            box(500100.0, 5000100.0, 500110.0, 5000110.0),
            box(500002.0, 5000095.0, 500007.0, 5000096.0),  # 1x5
            box(500003.0, 5000092.0, 500004.0, 5000097.0),  # 5x1
        ],
        crs=crs,
    )
    ds_multi = ca.compute_morphometry(
        dsm,
        zones=zones,
        transform=transform,
        crs=crs,
        azimuth_count=1,
        tile_size=5,
    )
    ds_multi_r = ca.compute_roughness(ds_multi, method="kent")
    assert ds_multi_r["z0"].shape == (5, 1)
    assert np.isnan(ds_multi_r["z0"].values[1, 0])
    assert np.isnan(ds_multi_r["z0"].values[2, 0])


def test_seam_mixed_raster_input_types(tmp_path: Path) -> None:
    """Mixed RasterInput types: dsm=Path, cdsm=ndarray, dem=open DatasetReader."""
    pytest.importorskip("xarray")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dem_arr = np.full((16, 16), 50.0, dtype=np.float32)
    dsm_arr = np.full((16, 16), 50.0, dtype=np.float32)
    dsm_arr[3:8, 3:8] = 60.0
    cdsm_arr = np.full((16, 16), 50.0, dtype=np.float32)
    cdsm_arr[9:14, 9:14] = 56.0

    dsm_path = _write_geotiff(tmp_path / "dsm.tif", dsm_arr, transform, crs)
    dem_path = _write_geotiff(tmp_path / "dem.tif", dem_arr, transform, crs)

    with rasterio.open(dem_path) as dem_reader:
        ds = ca.compute_morphometry(
            dsm_path,
            cdsm=cdsm_arr,
            dem=dem_reader,
            transform=transform,
            crs=crs,
            height_mode="asl",
            azimuth_count=4,
        )
        assert np.isfinite(ds["lambda_p_bldg"].values[0])
        assert np.isfinite(ds["lambda_p_veg"].values[0])
        assert not dem_reader.closed


def test_seam_geoparquet_roundtrip_into_compute_roughness(tmp_path: Path) -> None:
    """compute_roughness() called on a GeoDataFrame loaded back from to_geoparquet()."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    pytest.importorskip("pyarrow")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((16, 16), dtype=np.float32)
    dsm[3:9, 3:9] = 12.0
    zones = gpd.GeoDataFrame(
        geometry=[box(500000.0, 5000084.0, 500016.0, 5000100.0)],
        crs=crs,
    )
    ds = ca.compute_morphometry(
        dsm, zones=zones, transform=transform, crs=crs, azimuth_count=4
    )
    pq_path = ca.to_geoparquet(ds, tmp_path / "morph.parquet")

    gdf_loaded = gpd.read_parquet(pq_path)
    gdf_rough = ca.compute_roughness(gdf_loaded, method="kent")
    assert "z0" in gdf_rough.columns
    assert "zd" in gdf_rough.columns
    assert np.isfinite(gdf_rough["z0_mean"].iloc[0])

    # Also test saving the roughness-enriched GeoDataFrame back to GeoParquet
    pq_path2 = ca.to_geoparquet(gdf_rough, tmp_path / "rough.parquet")
    assert pq_path2.exists()


def test_geoparquet_roundtrip_with_nan_zone_and_zbins(tmp_path: Path) -> None:
    """Verify GeoParquet round-trip with all-NaN zone and z_bins into roughness."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("xarray")
    pytest.importorskip("pyarrow")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((16, 16), dtype=np.float32)
    dsm[2:6, 2:6] = 10.0
    dsm[8:16, 0:16] = np.nan

    zones = gpd.GeoDataFrame(
        geometry=[
            box(500000.0, 5000092.0, 500016.0, 5000100.0),
            box(500000.0, 5000084.0, 500016.0, 5000092.0),
        ],
        crs=crs,
    )
    ds = ca.compute_morphometry(
        dsm,
        zones=zones,
        transform=transform,
        crs=crs,
        azimuth_count=4,
        z_bins=[0.0, 5.0, 10.0],
    )
    pq_path = ca.to_geoparquet(ds, tmp_path / "multi_z.parquet")
    gdf_loaded = gpd.read_parquet(pq_path)
    gdf_rough = ca.compute_roughness(
        gdf_loaded, method="kent", hmax_clip_quantile=0.995
    )
    assert np.isfinite(gdf_rough["z0_mean"].iloc[0])
    assert np.isnan(gdf_rough["z0_mean"].iloc[1])


def test_pure_core_dict_roughness_suews_pipeline() -> None:
    """Minimal-core dict -> compute_roughness -> to_suews_dict end-to-end."""
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((16, 16), dtype=np.float32)
    dsm[2:7, 2:7] = 10.0
    cdsm = np.zeros((16, 16), dtype=np.float32)
    cdsm[9:14, 9:14] = 6.0

    res_dict = ca.compute_morphometry(
        dsm,
        cdsm=cdsm,
        transform=transform,
        crs=crs,
        azimuth_count=4,
        return_format="dict",
    )
    rough_dict = ca.compute_roughness(res_dict, method="kent")
    suews = ca.to_suews_dict(rough_dict, region=0)
    assert suews["bldgh"] is not None
    assert suews["vegh"] is not None
    assert suews["z0m_in"] is not None
    assert suews["zdm_in"] is not None


def test_vector_geodataframe_zbins_roughness_geoparquet(tmp_path: Path) -> None:
    """Verify vector geodataframe with z_bins -> roughness -> GeoParquet."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyarrow")
    crs = CRS.from_epsg(32632)
    bldgs = gpd.GeoDataFrame(
        {"height_m": [12.0]},
        geometry=[box(500002.0, 5000002.0, 500008.0, 5000008.0)],
        crs=crs,
    )
    trees = gpd.GeoDataFrame(
        {"height_m": [7.0], "porosity": [0.35]},
        geometry=[box(500010.0, 5000010.0, 500015.0, 5000015.0)],
        crs=crs,
    )
    zones = gpd.GeoDataFrame(
        geometry=[box(500000.0, 5000000.0, 500020.0, 500020.0)],
        crs=crs,
    )
    gdf = ca.compute_vector_morphometry(
        bldgs,
        trees=trees,
        porosity_col_tree="porosity",
        zones=zones,
        azimuth_count=4,
        z_bins=[0.0, 5.0, 10.0, 15.0],
        return_format="geodataframe",
    )
    gdf_r = ca.compute_roughness(gdf, method="kent")
    pq_path = ca.to_geoparquet(gdf_r, tmp_path / "vec_z.parquet")
    assert pq_path.exists()


def test_tile_size_1_and_all_roughness_methods() -> None:
    """tile_size=1 boundary slivers + all 5 roughness methods."""
    pytest.importorskip("xarray")
    crs = CRS.from_epsg(32632)
    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 5000100.0)
    dsm = np.zeros((10, 10), dtype=np.float32)
    dsm[2:6, 2:6] = 10.0

    ds = ca.compute_morphometry(
        dsm,
        transform=transform,
        crs=crs,
        azimuth_count=2,
        tile_size=1,
    )
    for m in ("kent", "kanda", "macdonald", "raupach", "millward_hopkins"):
        ds_r = ca.compute_roughness(ds, method=m)  # type: ignore[arg-type]
        assert np.all(np.isfinite(ds_r["z0"].values))
        assert np.all(np.isfinite(ds_r["zd"].values))
