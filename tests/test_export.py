"""Comprehensive TDD test suite for canopyaero.export (Module 4)."""

from __future__ import annotations

import ast
import builtins
import sys
import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from canopyaero.io_validate.exceptions import CanopyAeroError, GridAlignmentError

FORBIDDEN_INTERNAL_PREFIXES = (
    "canopyaero.geometry",
    "canopyaero.roughness",
    "canopyaero._api",
    "canopyaero._version",
)
OPTIONAL_IO_PKGS = frozenset({"xarray", "geopandas", "pyarrow"})


def _is_type_checking_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    return (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (
        isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
    )


def _make_sample_export_dict() -> dict[str, Any]:
    """Create a synthetic 2-region dict with polygon touching (0.0, 0.0)."""
    p_north = Polygon([(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)])
    p_south = box(50.0, 0.0, 100.0, 50.0)
    rng = np.random.default_rng(7)
    az = np.linspace(0.0, 360.0, 36, endpoint=False, dtype=np.float64)
    z_edges = np.array([0.0, 5.0, 10.0, 15.0, 20.0], dtype=np.float64)
    return {
        "region_ids": ("north", "south"),
        "geometry_wkb": (p_north.wkb, p_south.wkb),
        "crs_wkt": "EPSG:32631",
        "azimuths": az,
        "z_bin_edges": z_edges,
        "z_mid": 0.5 * (z_edges[:-1] + z_edges[1:]),
        "z_bounds": np.column_stack((z_edges[:-1], z_edges[1:])),
        "lambda_p": np.array([0.35, 0.25], dtype=np.float64),
        "lambda_p_bldg": np.array([0.25, 0.20], dtype=np.float64),
        "lambda_p_veg": np.array([0.10, 0.05], dtype=np.float64),
        "lambda_f": rng.uniform(0.15, 0.30, size=(2, 36)),
        "lambda_f_bldg": rng.uniform(0.10, 0.20, size=(2, 36)),
        "lambda_f_veg": rng.uniform(0.05, 0.10, size=(2, 36)),
        "lambda_f_z": rng.uniform(0.005, 0.02, size=(2, 4, 36)),
        "lambda_f_z_bldg": rng.uniform(0.003, 0.015, size=(2, 4, 36)),
        "lambda_f_z_veg": rng.uniform(0.001, 0.005, size=(2, 4, 36)),
        "h_mean": np.array([14.0, 10.0], dtype=np.float64),
        "h_bldg_mean": np.array([15.0, 11.0], dtype=np.float64),
        "h_veg_mean": np.array([9.0, 7.0], dtype=np.float64),
        "h_std": np.array([4.0, 2.5], dtype=np.float64),
        "h_aw": np.array([14.0, 10.0], dtype=np.float64),
        "h_max": np.array([25.0, 18.0], dtype=np.float64),
        "h_max_raw": np.array([25.0, 18.0], dtype=np.float64),
        "h_p995": np.array([24.5, 17.5], dtype=np.float64),
        "z0": rng.uniform(0.8, 1.5, size=(2, 36)),
        "zd": rng.uniform(8.0, 12.0, size=(2, 36)),
        "overlap_fraction": np.array([0.05, 0.01], dtype=np.float64),
        "nodata_fraction": np.array([0.0, 0.02], dtype=np.float64),
        "spike_inflation_pct": np.array([2.0, 1.5], dtype=np.float64),
        "rsl_warning": np.array([True, False], dtype=np.bool_),
        "kanda_clamped": np.array([False, False], dtype=np.bool_),
        "domain_bound_flagged": np.array([False, True], dtype=np.bool_),
        "zero_element_flag": np.array([False, False], dtype=np.bool_),
    }


# ---------------------------------------------------------------------------
# Test 1: AST Import Isolation
# ---------------------------------------------------------------------------


def test_ast_import_isolation_export() -> None:
    """Test 1: Enforce strict acyclic firewall and zero top-level [io] imports."""
    export_dir = Path(__file__).resolve().parents[1] / "src" / "canopyaero" / "export"
    py_files = sorted(export_dir.glob("*.py"))
    assert [p.name for p in py_files] == [
        "__init__.py",
        "geoparquet_adapter.py",
        "suews_adapter.py",
        "xarray_adapter.py",
    ]

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(FORBIDDEN_INTERNAL_PREFIXES), (
                        f"{path.name}: forbidden internal import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                assert not mod.startswith(FORBIDDEN_INTERNAL_PREFIXES), (
                    f"{path.name}: forbidden internal import from {mod}"
                )
                if mod.startswith("canopyaero.") and not mod.startswith(
                    "canopyaero.export"
                ):
                    assert mod == "canopyaero.io_validate.exceptions", (
                        f"{path.name}: disallowed internal import {mod}"
                    )

        for stmt in tree.body:
            if _is_type_checking_guard(stmt):
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    assert alias.name.split(".")[0] not in OPTIONAL_IO_PKGS, (
                        f"{path.name}: top-level optional [io] import {alias.name}"
                    )
            elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                assert stmt.module.split(".")[0] not in OPTIONAL_IO_PKGS, (
                    f"{path.name}: top-level optional [io] import from {stmt.module}"
                )


# ---------------------------------------------------------------------------
# Test 2: Minimal-Core Missing [io] Errors and SUEWS Fallback
# ---------------------------------------------------------------------------


def test_minimal_core_missing_io_errors_and_suews_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Test 2: to_suews_dict works without [io]; to_xarray/to_geoparquet hint [io]."""
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in OPTIONAL_IO_PKGS:
            raise ImportError(f"Simulated missing optional package: {name}")
        return real_import(name, *args, **kwargs)

    for pkg in list(sys.modules):
        if pkg.split(".")[0] in OPTIONAL_IO_PKGS:
            monkeypatch.delitem(sys.modules, pkg, raising=False)
    monkeypatch.setattr(builtins, "__import__", _blocked_import)

    from canopyaero.export import to_geoparquet, to_suews_dict, to_xarray

    raw_dict: dict[str, Any] = {
        "region_ids": [0],
        "h_bldg_mean": [12.0],
        "lambda_f_bldg": [[0.20, 0.24]],
        "lambda_p_bldg": [0.30],
        "h_std": [2.5],
        "h_veg_mean": [8.0],
        "lambda_f_veg": [[0.10, 0.14]],
        "lambda_p_veg": [0.15],
        "z0": [[1.10, 1.30]],
        "zd": [[7.0, 7.4]],
    }
    suews = to_suews_dict(raw_dict, region=0, azimuth_reduction="mean")
    assert suews["bldgh"] == pytest.approx(12.0)
    assert suews["z0m_in"] == pytest.approx(1.20)

    with pytest.raises(ImportError, match=r'pip install "canopyaero\[io\]"'):
        to_xarray(raw_dict)

    dummy: Any = raw_dict
    with pytest.raises(ImportError, match=r'pip install "canopyaero\[io\]"'):
        to_geoparquet(dummy, tmp_path / "out.parquet")


# ---------------------------------------------------------------------------
# Test 3, 4, 5: xarray_adapter.py (CF-1.12, NetCDF Round-Trip, Omissions)
# ---------------------------------------------------------------------------


def test_to_xarray_cf112_metadata_and_dtypes() -> None:
    """Test 3: Verify CF-1.12 metadata, strict standard_name, dtypes, and hex WKB."""
    pytest.importorskip("xarray")
    from canopyaero.export import to_xarray

    payload = _make_sample_export_dict()
    ds = to_xarray(payload, crs="EPSG:32631")

    assert ds.attrs["Conventions"] == "CF-1.12"
    assert "canopyaero_version" in ds.attrs
    assert len(str(ds.attrs["crs_wkt"])) > 0
    assert ds["z0"].attrs["standard_name"] == "surface_roughness_length"
    assert ds["h_veg_mean"].attrs["standard_name"] == "canopy_height"

    for name in ds.data_vars:
        if str(name) not in ("z0", "h_veg_mean"):
            assert "standard_name" not in ds[name].attrs

    assert ds["z_mid"].attrs["bounds"] == "z_bounds"
    assert ds["z_mid"].attrs["positive"] == "up"
    assert ds["lambda_f_z"].dtype == np.float32
    assert ds["lambda_f_z_bldg"].dtype == np.float32
    assert ds["lambda_f_z_veg"].dtype == np.float32
    assert ds["lambda_p"].dtype == np.float64
    assert ds["lambda_f"].dtype == np.float64
    assert ds.coords["geometry_wkb"].dtype.kind == "U"


def test_to_xarray_netcdf_roundtrip_and_wkb_null_byte_safety(
    tmp_path: Path,
) -> None:
    """Test 4: NetCDF round-trip across default and scipy engines + WKB null safety."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("scipy")
    from canopyaero.export import to_xarray

    payload = _make_sample_export_dict()
    p_zero_end = Polygon([(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 0.0)])
    assert p_zero_end.wkb.endswith(b"\x00")
    payload["geometry_wkb"] = (p_zero_end.wkb, box(50.0, 0.0, 100.0, 50.0).wkb)

    ds = to_xarray(payload)
    engines: list[Literal["scipy"] | None] = [None, "scipy"]
    for idx, eng in enumerate(engines):
        nc_path = tmp_path / f"aero_{idx}.nc"
        try:
            if eng is None:
                ds.to_netcdf(nc_path)
            else:
                ds.to_netcdf(nc_path, engine=eng)
        except Exception as exc:
            if eng is None:
                pytest.skip(f"Default NetCDF engine unavailable: {exc}")
            raise

        with xr.open_dataset(nc_path, engine=eng) as reloaded:
            reloaded.load()
            assert reloaded["z0"].attrs["standard_name"] == "surface_roughness_length"
            assert reloaded["h_veg_mean"].attrs["standard_name"] == "canopy_height"
            assert reloaded["z_mid"].attrs["bounds"] == "z_bounds"
            assert str(reloaded.attrs["crs_wkt"]) == str(ds.attrs["crs_wkt"])
            assert reloaded["lambda_f_z"].dtype == np.float32
            np.testing.assert_allclose(
                reloaded["lambda_f_z"].values, ds["lambda_f_z"].values, rtol=1e-6
            )
            assert reloaded.coords["region"].values.tolist() == ["north", "south"]
            for qa in (
                "rsl_warning",
                "kanda_clamped",
                "domain_bound_flagged",
                "zero_element_flag",
            ):
                np.testing.assert_array_equal(
                    reloaded[qa].values.astype(bool), ds[qa].values
                )
                assert reloaded[qa].dtype == np.bool_
            wkb_hex = str(reloaded.coords["geometry_wkb"].values[0])
            dec_poly = shapely.from_wkb(bytes.fromhex(wkb_hex))
            assert dec_poly.equals_exact(p_zero_end, 0.0)


def test_to_xarray_optional_omissions_and_scalar_dict() -> None:
    """Test 5: None fields omitted cleanly; scalar dict promotes to 1 region."""
    pytest.importorskip("xarray")
    from canopyaero.export import to_xarray

    ds_min = to_xarray(
        {
            "region_ids": [0],
            "lambda_p": [0.25],
            "lambda_f": [0.20],
            "h_mean": [12.0],
            "z_bins": None,
            "z_mid": None,
            "porosity_eff": None,
        }
    )
    for omitted in ("z_mid", "z_bounds", "lambda_f_z", "porosity_eff", "z0", "zd"):
        assert omitted not in ds_min

    ds_scalar = to_xarray({"lambda_p": 0.25, "lambda_f": 0.20, "h_mean": 12.0})
    assert ds_scalar.sizes["region"] == 1
    assert ds_scalar.coords["region"].values.tolist() == [0]


# ---------------------------------------------------------------------------
# Test 6 & 7: geoparquet_adapter.py
# ---------------------------------------------------------------------------


def test_to_geoparquet_v110_and_v100_roundtrip_wkb_and_zones(
    tmp_path: Path,
) -> None:
    """Test 6: GeoParquet 1.1.0 & 1.0.0 round-trip + bbox re-export guard."""
    gpd = pytest.importorskip("geopandas")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("xarray")
    from rasterio.crs import CRS

    from canopyaero.export import to_geoparquet, to_xarray

    payload = _make_sample_export_dict()
    ds = to_xarray(payload, crs=CRS.from_epsg(32631))

    pq_110 = tmp_path / "out_110.parquet"
    out_p = to_geoparquet(ds, pq_110, schema_version="1.1.0", compression="zstd")
    assert out_p == pq_110 and pq_110.exists()

    meta_110 = pq.ParquetFile(pq_110).schema_arrow.metadata
    import json

    geo_110 = json.loads(meta_110[b"geo"].decode("utf-8"))
    assert geo_110["version"] == "1.1.0"
    assert "covering" in geo_110["columns"]["geometry"]

    reloaded_110 = gpd.read_parquet(pq_110)
    assert reloaded_110.crs is not None
    assert reloaded_110.crs.to_epsg() == 32631
    assert "lambda_f_mean" in reloaded_110.columns
    assert "z0_mean" in reloaded_110.columns
    np.testing.assert_allclose(
        np.asarray(reloaded_110["lambda_f"].iloc[0]),
        ds["lambda_f"].values[0],
        atol=1e-12,
    )
    prof_0 = np.asarray(
        [list(row) for row in reloaded_110["lambda_f_z_bldg"].iloc[0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(prof_0, ds["lambda_f_z_bldg"].values[0], atol=1e-6)

    # (b) Explicit zones + schema_version="1.0.0"
    zones_gdf = gpd.GeoDataFrame(
        geometry=[
            Polygon([(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]),
            box(50.0, 0.0, 100.0, 50.0),
        ],
        index=["north", "south"],
        crs="EPSG:32631",
    )
    pq_100 = tmp_path / "out_100.parquet"
    to_geoparquet(
        ds, pq_100, zones=zones_gdf, schema_version="1.0.0", compression="snappy"
    )
    meta_100 = pq.ParquetFile(pq_100).schema_arrow.metadata
    geo_100 = json.loads(meta_100[b"geo"].decode("utf-8"))
    assert geo_100["version"] == "1.0.0"
    assert "covering" not in geo_100["columns"]["geometry"]

    # (c) Re-export loaded 1.1.0 GeoDataFrame (must drop stale bbox without error)
    pq_reexport = tmp_path / "reexport_110.parquet"
    to_geoparquet(reloaded_110, pq_reexport, schema_version="1.1.0")
    assert pq_reexport.exists()


def test_to_geoparquet_zones_validation_and_crs_mismatch(tmp_path: Path) -> None:
    """Test 7: Length/WKB errors, CRS mismatch error, and permuted index alignment."""
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("xarray")
    from canopyaero.export import to_geoparquet, to_xarray

    payload = _make_sample_export_dict()
    ds = to_xarray(payload, crs="EPSG:32631")

    zones_short = gpd.GeoDataFrame(
        geometry=[box(0, 0, 10, 10)], index=["north"], crs="EPSG:32631"
    )
    with pytest.raises(CanopyAeroError):
        to_geoparquet(ds, tmp_path / "bad_len.parquet", zones=zones_short)

    zones_32632 = gpd.GeoDataFrame(
        geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)],
        index=["north", "south"],
        crs="EPSG:32632",
    )
    with pytest.raises(GridAlignmentError):
        to_geoparquet(ds, tmp_path / "bad_crs.parquet", zones=zones_32632)

    zones_perm = gpd.GeoDataFrame(
        geometry=[box(50, 0, 100, 50), box(0, 0, 50, 50)],
        index=["south", "north"],
        crs="EPSG:32631",
    )
    pq_perm = tmp_path / "perm.parquet"
    to_geoparquet(ds, pq_perm, zones=zones_perm)
    rel_perm = gpd.read_parquet(pq_perm)
    assert rel_perm["region"].tolist() == ["north", "south"]
    assert rel_perm.geometry.iloc[0].bounds == pytest.approx((0.0, 0.0, 50.0, 50.0))

    ds_no_wkb = ds.drop_vars("geometry_wkb")
    with pytest.raises(CanopyAeroError):
        to_geoparquet(ds_no_wkb, tmp_path / "no_wkb.parquet")


# ---------------------------------------------------------------------------
# Test 8: suews_adapter.py
# ---------------------------------------------------------------------------


def test_to_suews_dict_regions_reductions_and_edge_cases() -> None:
    """Test 8: SUEWS dict extraction across xarray/dict, labels, empty, and NaN."""
    pytest.importorskip("xarray")
    from canopyaero.export import to_suews_dict, to_xarray

    raw: dict[str, Any] = {
        "region_ids": ("urban_core", "flat_park", "nodata_zone"),
        "azimuths": np.array([0.0, 90.0, 180.0, 270.0]),
        "h_bldg_mean": np.array([15.0, 0.0, np.nan]),
        "lambda_f_bldg": np.array(
            [
                [0.20, 0.30, 0.20, 0.10],
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        ),
        "lambda_p_bldg": np.array([0.30, 0.0, np.nan]),
        "h_std": np.array([4.0, 0.0, np.nan]),
        "h_veg_mean": np.array([8.0, 0.0, np.nan]),
        "lambda_f_veg": np.array(
            [
                [0.10, 0.10, 0.20, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        ),
        "lambda_p_veg": np.array([0.15, 0.0, np.nan]),
        "z0": np.array(
            [
                [1.0, 1.4, 1.2, 0.8],
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        ),
        "zd": np.array(
            [
                [9.0, 9.0, 9.0, 9.0],
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        ),
    }
    ds = to_xarray(raw)

    assert to_suews_dict(ds, region=0) == to_suews_dict(ds, region="urban_core")
    assert to_suews_dict(raw, region="urban_core") == to_suews_dict(ds, region=0)

    s_mean = to_suews_dict(ds, region="urban_core", azimuth_reduction="mean")
    s_max = to_suews_dict(ds, region="urban_core", azimuth_reduction="max")
    assert s_mean["faibldg"] == pytest.approx(0.20)
    assert s_max["faibldg"] == pytest.approx(0.30)
    assert s_mean["z0m_in"] == pytest.approx(1.10)
    assert s_max["z0m_in"] == pytest.approx(1.40)

    s_no_r = to_suews_dict(ds, region=0, include_roughness=False)
    assert s_no_r["z0m_in"] is None and s_no_r["zdm_in"] is None

    s_flat = to_suews_dict(ds, region="flat_park")
    assert all(v == 0.0 for v in s_flat.values())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s_nan = to_suews_dict(ds, region="nodata_zone")
        assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert all(v is None for v in s_nan.values())

    with pytest.raises(CanopyAeroError):
        to_suews_dict(ds, region="missing_zone")
    with pytest.raises(CanopyAeroError):
        to_suews_dict(ds, region=0, azimuth_reduction="median")  # type: ignore[arg-type]
