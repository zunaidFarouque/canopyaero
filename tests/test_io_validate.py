"""Comprehensive TDD test suite for canopyaero.io_validate (Module 1)."""

from __future__ import annotations

import ast
import gc
import os
import sys
import tracemalloc
import warnings
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import psutil  # type: ignore[import-untyped]
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import WktVersion
from rasterio.env import getenv
from rasterio.windows import Window
from shapely.geometry import LineString, Point, Polygon, box

from canopyaero.io_validate import (
    ANISOTROPY_TOL,
    GDAL_CACHEMAX_BYTES,
    AnisotropicPixelWarning,
    CanopyAeroError,
    CanopyAeroWarning,
    DomainBoundWarning,
    GeographicCRSError,
    GridAlignmentError,
    HeightDatumError,
    NormalizedZones,
    OverlapConflictError,
    RasterHandle,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
    ValidatedGrid,
    bounds_to_clamped_window,
    build_valid_mask,
    compute_halo_pixels,
    compute_halo_spec,
    crs_equivalent,
    generate_tile_stream,
    normalize_raster_input,
    normalize_vector_zones,
    normalize_weight_grid,
    open_raster_inputs,
    validate_grid_alignment,
    validate_height_datum,
    validate_projected_crs,
)


def write_geotiff(
    path: Path,
    data: npt.NDArray[Any],
    transform: Affine,
    crs: CRS | None,
    *,
    nodata: float | None = None,
    tiled: bool = True,
    blockxsize: int = 256,
    blockysize: int = 256,
    mask: npt.NDArray[np.uint8] | None = None,
) -> Path:
    """Create a synthetic single-band GeoTIFF for clean-room testing."""
    height, width = data.shape
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": str(data.dtype),
        "transform": transform,
    }
    if crs is not None:
        profile["crs"] = crs
    if nodata is not None:
        profile["nodata"] = nodata
    if tiled and height >= 16 and width >= 16:
        profile["tiled"] = True
        profile["blockxsize"] = min(blockxsize, max(16, (width // 16) * 16))
        profile["blockysize"] = min(blockysize, max(16, (height // 16) * 16))
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        if mask is not None:
            dst.write_mask(mask)
    return path


# ---------------------------------------------------------------------------
# Section A: exceptions.py Unit Tests (3 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_cls",
    [
        GeographicCRSError,
        HeightDatumError,
        GridAlignmentError,
        OverlapConflictError,
    ],
)
def test_exception_hierarchy_inheritance(exc_cls: type[CanopyAeroError]) -> None:
    """Test 1: All validation exceptions subclass CanopyAeroError and ValueError."""
    assert issubclass(exc_cls, CanopyAeroError)
    assert issubclass(CanopyAeroError, ValueError)
    msg = f"custom message for {exc_cls.__name__}"
    err = exc_cls(msg)
    assert str(err) == msg


@pytest.mark.parametrize(
    "warn_cls",
    [
        AnisotropicPixelWarning,
        SpikeInflationWarning,
        RoughnessSublayerWarning,
        DomainBoundWarning,
    ],
)
def test_warning_hierarchy_inheritance(warn_cls: type[CanopyAeroWarning]) -> None:
    """Test 2: All diagnostic warnings subclass CanopyAeroWarning and UserWarning."""
    assert issubclass(warn_cls, CanopyAeroWarning)
    assert issubclass(CanopyAeroWarning, UserWarning)
    with pytest.warns(warn_cls, match="diagnostic check"):
        warnings.warn("diagnostic check", warn_cls, stacklevel=1)


def test_io_validate_zero_sibling_imports() -> None:
    """Test 3: Module 1 has zero imports from any other canopyaero submodule."""
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "canopyaero" / "io_validate"
    forbidden = {
        "canopyaero.geometry",
        "canopyaero.roughness",
        "canopyaero.export",
        "canopyaero._api",
    }
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 5
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), (
                            f"{py_file.name} imports forbidden module {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                for bad in forbidden:
                    assert not node.module.startswith(bad), (
                        f"{py_file.name} imports from forbidden module {node.module}"
                    )


# ---------------------------------------------------------------------------
# Section B: inputs.py Unit Tests (11 Tests)
# ---------------------------------------------------------------------------


def test_normalize_raster_input_none() -> None:
    """Test 4: normalize_raster_input(None) yields None cleanly."""
    with normalize_raster_input(None, name="cdsm") as handle:
        assert handle is None


def test_normalize_raster_input_path_closes_handle(tmp_path: Path) -> None:
    """Test 5: Path and str inputs open DatasetReader and close it on exit."""
    tif_path = write_geotiff(
        tmp_path / "dsm.tif",
        np.ones((10, 10), dtype=np.float32),
        Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000010.0),
        CRS.from_epsg(32631),
        tiled=False,
    )
    for src in (tif_path, str(tif_path)):
        captured_reader: Any = None
        with normalize_raster_input(src, name="dsm") as handle:
            assert isinstance(handle, RasterHandle)
            assert handle.is_in_memory is False
            assert handle.owns_handle is True
            assert handle.shape == (10, 10)
            assert handle.reader is not None
            assert handle.reader.closed is False
            captured_reader = handle.reader
        assert captured_reader.closed is True


def test_normalize_raster_input_reader_stays_open(tmp_path: Path) -> None:
    """Test 6: Caller-owned DatasetReader stays open after context exit."""
    tif_path = write_geotiff(
        tmp_path / "dem.tif",
        np.zeros((10, 10), dtype=np.float32),
        Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000010.0),
        CRS.from_epsg(32631),
        tiled=False,
    )
    src = rasterio.open(tif_path)
    try:
        with normalize_raster_input(src, name="dem") as handle:
            assert handle is not None
            assert handle.is_in_memory is False
            assert handle.owns_handle is False
            assert src.closed is False
        assert src.closed is False
    finally:
        src.close()


def test_normalize_raster_input_closed_reader_rejected(tmp_path: Path) -> None:
    """Test 7: Closed DatasetReader raises CanopyAeroError with 'closed' and name."""
    tif_path = write_geotiff(
        tmp_path / "closed.tif",
        np.zeros((10, 10), dtype=np.float32),
        Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000010.0),
        CRS.from_epsg(32631),
        tiled=False,
    )
    src = rasterio.open(tif_path)
    src.close()
    with (
        pytest.raises(CanopyAeroError, match=r"(?i)closed.*weights|weights.*closed"),
        normalize_raster_input(src, name="weights"),
    ):
        pass


def test_normalize_raster_input_ndarray_validation() -> None:
    """Test 8: Validates ndarray dimensions, dtype, transform, and CRS."""
    arr_f32 = np.ones((20, 20), dtype=np.float32)
    arr_i16 = np.ones((20, 20), dtype=np.int16)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000020.0)

    # (a) Missing transform
    with (
        pytest.raises(CanopyAeroError),
        normalize_raster_input(arr_f32, name="dsm", crs=32631),
    ):
        pass

    # (b) Missing CRS
    with (
        pytest.raises(GeographicCRSError),
        normalize_raster_input(arr_f32, name="dsm", transform=tfm),
    ):
        pass

    # (c) 3D or bool array
    with (
        pytest.raises(CanopyAeroError),
        normalize_raster_input(
            np.ones((1, 20, 20), dtype=np.float32),
            name="dsm",
            transform=tfm,
            crs=32631,
        ),
    ):
        pass
    with (
        pytest.raises(CanopyAeroError),
        normalize_raster_input(
            np.ones((20, 20), dtype=bool),
            name="dsm",
            transform=tfm,
            crs=32631,
        ),
    ):
        pass

    # (d) Valid float32 and int16 arrays
    for arr, expected_dtype in ((arr_f32, np.float32), (arr_i16, np.int16)):
        with normalize_raster_input(arr, name="dsm", transform=tfm, crs=32631) as h:
            assert h is not None
            assert h.is_in_memory is True
            assert h.owns_handle is False
            assert h.array is arr
            assert h.dtype == np.dtype(expected_dtype)
            assert h.shape == (20, 20)


def test_normalize_raster_input_conflicting_file_metadata(tmp_path: Path) -> None:
    """Test 9: Embedded file CRS is mandatory and conflicts raise GridAlignmentError."""
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000010.0)
    with_crs = write_geotiff(
        tmp_path / "with_crs.tif",
        np.ones((10, 10), dtype=np.float32),
        tfm,
        CRS.from_epsg(32631),
        tiled=False,
    )
    no_crs = write_geotiff(
        tmp_path / "no_crs.tif",
        np.ones((10, 10), dtype=np.float32),
        tfm,
        None,
        tiled=False,
    )

    with (
        pytest.raises(GridAlignmentError),
        normalize_raster_input(with_crs, name="dsm", crs="EPSG:32632"),
    ):
        pass

    with (
        pytest.raises(GeographicCRSError),
        normalize_raster_input(no_crs, name="dsm", crs="EPSG:32631"),
    ):
        pass


def test_open_raster_inputs_mixed_bundle_and_failure_cleanup(tmp_path: Path) -> None:
    """Test 10: Mixed bundle preserves file metadata and cleans up on failure."""
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000010.0)
    crs = CRS.from_epsg(32631)
    dsm_path = write_geotiff(
        tmp_path / "dsm.tif",
        np.full((10, 10), 10.0, dtype=np.float32),
        tfm,
        crs,
        nodata=-9999.0,
        tiled=False,
    )
    dem_path = write_geotiff(
        tmp_path / "dem.tif",
        np.zeros((10, 10), dtype=np.float32),
        tfm,
        crs,
        tiled=False,
    )
    cdsm_arr = np.full((10, 10), 5.0, dtype=np.float32)

    dem_reader = rasterio.open(dem_path)
    try:
        with open_raster_inputs(
            dsm_path,
            cdsm=cdsm_arr,
            dem=dem_reader,
            weights=None,
            transform=tfm,
            crs=crs,
            nodata=-1.0,
        ) as handles:
            dsm_h = handles["dsm"]
            cdsm_h = handles["cdsm"]
            dem_h = handles["dem"]
            assert dsm_h is not None and dsm_h.reader is not None
            assert dsm_h.nodata == -9999.0
            assert cdsm_h is not None and cdsm_h.nodata == -1.0
            assert dem_h is not None and dem_h.owns_handle is False
            assert handles["weights"] is None
            dsm_reader_ref = dsm_h.reader
        assert dsm_reader_ref.closed is True
        assert dem_reader.closed is False
    finally:
        dem_reader.close()

    # Failure cleanup: closed weights reader must still close dsm_path reader
    closed_weights = rasterio.open(dem_path)
    closed_weights.close()
    opened_readers: list[Any] = []
    real_open = rasterio.open

    def tracking_open(*args: Any, **kwargs: Any) -> Any:
        ds = real_open(*args, **kwargs)
        opened_readers.append(ds)
        return ds

    # Open dsm_path via monkeypatched rasterio.open to capture its reader
    mp = pytest.MonkeyPatch()
    mp.setattr(rasterio, "open", tracking_open)
    try:
        with (
            pytest.raises(CanopyAeroError),
            open_raster_inputs(
                dsm_path,
                weights=closed_weights,
                crs=crs,
            ),
        ):
            pass
    finally:
        mp.undo()

    assert len(opened_readers) == 1
    assert opened_readers[0].closed is True


def test_normalize_weight_grid_tuple_and_path(tmp_path: Path) -> None:
    """Test 11: Unpacks (ndarray, Affine) tuples and RasterInputs; rejects malformed."""
    arr = np.ones((10, 10), dtype=np.float32)
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 10.0)
    src, out_tfm, out_crs, out_nd = normalize_weight_grid(
        (arr, tfm), crs=32631, nodata=-99.0
    )
    assert src is arr
    assert out_tfm == tfm
    assert out_crs == 32631
    assert out_nd == -99.0

    w_path = tmp_path / "w.tif"
    src2, out_tfm2, out_crs2, out_nd2 = normalize_weight_grid(w_path, crs=32631)
    assert src2 == w_path
    assert out_tfm2 is None
    assert out_crs2 == 32631
    assert out_nd2 is None

    bad_input: Any = (arr, "not_affine")
    with pytest.raises(CanopyAeroError):
        normalize_weight_grid(bad_input)


def test_normalize_vector_zones_none_whole_domain_no_geopandas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test 12: zones=None synthesizes whole-domain box without geopandas."""
    monkeypatch.setitem(sys.modules, "geopandas", None)
    bounds = (500000.0, 4000000.0, 500100.0, 4000100.0)
    nz = normalize_vector_zones(
        None,
        CRS.from_epsg(32631),
        raster_bounds=bounds,
    )
    assert isinstance(nz, NormalizedZones)
    assert nz.region_ids == (0,)
    assert nz.is_whole_domain is True
    assert len(nz.geometries) == 1
    assert nz.geometries[0].bounds == pytest.approx(bounds)


def test_normalize_vector_zones_geodataframe_crs_mismatch() -> None:
    """Test 13: GeoDataFrame CRS mismatches raise without silent reprojection."""
    gpd = pytest.importorskip("geopandas")
    target = CRS.from_epsg(32631)
    polys = [
        box(500000, 4000000, 500050, 4000050),
        box(500050, 4000000, 500100, 4000050),
    ]

    gdf_4326 = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    with pytest.raises(GeographicCRSError):
        normalize_vector_zones(gdf_4326, target)

    gdf_32632 = gpd.GeoDataFrame(geometry=polys, crs="EPSG:32632")
    with pytest.raises(GridAlignmentError):
        normalize_vector_zones(gdf_32632, target)

    gdf_ok = gpd.GeoDataFrame(
        geometry=polys, index=["zone_A", "zone_B"], crs="EPSG:32631"
    )
    nz = normalize_vector_zones(gdf_ok, target)
    assert nz.region_ids == ("zone_A", "zone_B")
    assert nz.is_whole_domain is False
    assert len(nz.geometries) == 2


def test_normalize_vector_zones_3d_bowtie_and_non_areal() -> None:
    """Test 14: Forces 2D, repairs bowtie polygons, rejects Point/empty geometries."""
    target = CRS.from_epsg(32631)
    poly_3d = Polygon(
        [
            (500000.0, 4000000.0, 12.0),
            (500020.0, 4000000.0, 12.0),
            (500020.0, 4000020.0, 12.0),
            (500000.0, 4000020.0, 12.0),
        ]
    )
    bowtie = Polygon(
        [
            (500000.0, 4000000.0),
            (500020.0, 4000020.0),
            (500020.0, 4000000.0),
            (500000.0, 4000020.0),
        ]
    )
    assert not bowtie.is_valid

    nz = normalize_vector_zones([poly_3d, bowtie], target, zones_crs=target)
    assert len(nz.geometries) == 2
    assert nz.geometries[0].has_z is False
    assert nz.geometries[1].is_valid
    assert nz.geometries[1].area > 0.0

    with pytest.raises(CanopyAeroError):
        normalize_vector_zones([Point(500010, 4000010)], target, zones_crs=target)
    with pytest.raises(CanopyAeroError):
        normalize_vector_zones(
            [LineString([(500000, 4000000), (500010, 4000010)])],
            target,
            zones_crs=target,
        )
    with pytest.raises(CanopyAeroError):
        normalize_vector_zones([Polygon()], target, zones_crs=target)


# ---------------------------------------------------------------------------
# Section C: crs_datum.py Unit Tests (16 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_crs",
    [None, "", CRS(), True, "NOT_A_CRS", 99999999],
)
def test_validate_projected_crs_rejects_missing_and_invalid(bad_crs: Any) -> None:
    """Test 15: Missing, empty, bool, and invalid CRS raise GeographicCRSError."""
    with pytest.raises(GeographicCRSError):
        validate_projected_crs(bad_crs)


@pytest.mark.parametrize(
    "non_proj_crs",
    [CRS.from_epsg(4326), "OGC:CRS84", CRS.from_epsg(4978)],
)
def test_validate_projected_crs_rejects_geographic_and_geocentric(
    non_proj_crs: Any,
) -> None:
    """Test 16: Geographic and geocentric CRSs raise GeographicCRSError."""
    with pytest.raises(GeographicCRSError, match=r"(?i)projected|metric"):
        validate_projected_crs(non_proj_crs)


def test_validate_projected_crs_rejects_feet_us_and_intl() -> None:
    """Test 17: Non-metric linear units (ftUS, ft) raise GeographicCRSError."""
    crs_ft_us = CRS.from_epsg(2223)
    crs_ft_intl = CRS.from_proj4("+proj=utm +zone=31 +datum=WGS84 +units=ft +no_defs")

    with pytest.raises(GeographicCRSError, match=r"0\.3048"):
        validate_projected_crs(crs_ft_us)
    with pytest.raises(GeographicCRSError, match=r"0\.3048"):
        validate_projected_crs(crs_ft_intl)


def test_validate_projected_crs_accepts_metric_and_compound() -> None:
    """Test 18: Accepts metric 2D and compound CRSs; rejects compound geographic."""
    wkt2_utm = CRS.from_epsg(32631).to_wkt(version=WktVersion.WKT2_2019)
    for valid_crs in (32631, "EPSG:32631", wkt2_utm, CRS.from_epsg(7405)):
        res = validate_projected_crs(valid_crs)
        assert isinstance(res, CRS)

    compound_geog_wkt = (
        'COMPOUNDCRS["WGS 84 + Vert m",'
        'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",'
        'ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],'
        'CS[ellipsoidal,2],AXIS["latitude",north,ORDER[1]],AXIS["longitude",east,ORDER[2]],'
        'ANGLEUNIT["degree",0.0174532925199433]],'
        'VERTCRS["EGM96 height",VDATUM["EGM96 geoid"],'
        'CS[vertical,1],AXIS["gravity-related height",up,LENGTHUNIT["metre",1]]]]'
    )
    with pytest.raises(GeographicCRSError):
        validate_projected_crs(compound_geog_wkt)


def test_crs_equivalent_across_wkt_epsg_and_pyproj() -> None:
    """Test 19: crs_equivalent matches across EPSG, WKT2, and optional pyproj.CRS."""
    from canopyaero.io_validate import parse_crs

    c_32631 = CRS.from_epsg(32631)
    c_wkt2 = CRS.from_wkt(c_32631.to_wkt(version=WktVersion.WKT2_2019))
    c_32632 = CRS.from_epsg(32632)

    assert crs_equivalent(c_32631, c_wkt2) is True
    assert crs_equivalent(c_32631, c_32632) is False

    pyproj: Any
    try:
        import pyproj
    except ImportError:
        pyproj = None

    if pyproj is not None:
        p_32631 = parse_crs(pyproj.CRS("EPSG:32631"))
        assert crs_equivalent(c_32631, p_32631) is True


def test_validate_grid_alignment_shape_and_crs_mismatch() -> None:
    """Test 20: Shape and CRS mismatches raise GridAlignmentError with diff."""
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000020.0)
    with (
        normalize_raster_input(
            np.zeros((20, 20), dtype=np.float32), name="dsm", transform=tfm, crs=32631
        ) as dsm_h,
        normalize_raster_input(
            np.zeros((20, 21), dtype=np.float32), name="cdsm", transform=tfm, crs=32631
        ) as cdsm_h,
        normalize_raster_input(
            np.zeros((20, 20), dtype=np.float32), name="dem", transform=tfm, crs=32632
        ) as dem_h,
    ):
        assert dsm_h is not None
        with pytest.raises(GridAlignmentError, match=r"\(20, 20\).*\(20, 21\)"):
            validate_grid_alignment(dsm_h, cdsm=cdsm_h)
        with pytest.raises(GridAlignmentError, match=r"(?i)crs|32631|32632"):
            validate_grid_alignment(dsm_h, dem=dem_h)


def test_validate_grid_alignment_transform_tolerance_boundary() -> None:
    """Test 21: Affine elementwise tolerance boundary at 1e-6."""
    tfm_base = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000020.0)
    tfm_ok = Affine(1.0, 0.0, 500000.0 + 5e-7, 0.0, -1.0, 4000020.0)
    tfm_bad = Affine(1.0, 0.0, 500000.0 + 1.5e-6, 0.0, -1.0, 4000020.0)
    arr = np.zeros((20, 20), dtype=np.float32)

    with (
        normalize_raster_input(arr, name="dsm", transform=tfm_base, crs=32631) as dsm_h,
        normalize_raster_input(arr, name="cdsm", transform=tfm_ok, crs=32631) as ok_h,
        normalize_raster_input(arr, name="cdsm", transform=tfm_bad, crs=32631) as bad_h,
    ):
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h, cdsm=ok_h)
        assert isinstance(grid, ValidatedGrid)
        with pytest.raises(GridAlignmentError):
            validate_grid_alignment(dsm_h, cdsm=bad_h)


@pytest.mark.parametrize(
    "bad_tfm",
    [
        Affine(1.0, 0.01, 0.0, 0.0, -1.0, 10.0),
        Affine(1.0, 0.0, 0.0, -0.01, -1.0, 10.0),
        Affine(-1.0, 0.0, 10.0, 0.0, -1.0, 10.0),
        Affine(0.0, 0.0, 0.0, 0.0, -1.0, 10.0),
    ],
)
def test_validate_grid_alignment_rejects_rotated_sheared_and_degenerate(
    bad_tfm: Affine,
) -> None:
    """Test 22: Rejects rotated, sheared, reversed-X, or zero-scale transforms."""
    arr = np.zeros((10, 10), dtype=np.float32)
    with normalize_raster_input(arr, name="dsm", transform=bad_tfm, crs=32631) as dsm_h:
        assert dsm_h is not None
        with pytest.raises(GridAlignmentError):
            validate_grid_alignment(dsm_h)


def test_validate_grid_alignment_south_up_accepted() -> None:
    """Test 23: South-up (e > 0) rasters compute canonical north_up_transform."""
    arr = np.zeros((10, 10), dtype=np.float32)
    tfm_south = Affine(2.0, 0.0, 500000.0, 0.0, 2.0, 4000000.0)
    with normalize_raster_input(
        arr, name="dsm", transform=tfm_south, crs=32631
    ) as dsm_h:
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)
        assert grid.is_south_up is True
        assert grid.dx == pytest.approx(2.0)
        assert grid.dy == pytest.approx(2.0)
        assert grid.bounds == pytest.approx((500000.0, 4000000.0, 500020.0, 4000020.0))
        assert grid.north_up_transform == Affine(
            2.0, 0.0, 500000.0, 0.0, -2.0, 4000020.0
        )


def test_validate_grid_alignment_anisotropic_warning_threshold() -> None:
    """Test 24: Emits AnisotropicPixelWarning iff ratio > ANISOTROPY_TOL."""
    arr = np.zeros((10, 10), dtype=np.float32)

    tfm_ok = Affine(1.0, 0.0, 500000.0, 0.0, -1.0005, 4000010.0)
    with (
        normalize_raster_input(arr, name="dsm", transform=tfm_ok, crs=32631) as h_ok,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        assert h_ok is not None
        g_ok = validate_grid_alignment(h_ok)
        assert not any(issubclass(w.category, AnisotropicPixelWarning) for w in caught)
        assert g_ok.is_anisotropic is False
        assert g_ok.anisotropy_ratio <= ANISOTROPY_TOL

    for dy in (1.002, 1.05):
        tfm_aniso = Affine(1.0, 0.0, 500000.0, 0.0, -dy, 4000010.0)
        with (
            normalize_raster_input(
                arr, name="dsm", transform=tfm_aniso, crs=32631
            ) as h_aniso,
            pytest.warns(AnisotropicPixelWarning),
        ):
            assert h_aniso is not None
            g_aniso = validate_grid_alignment(h_aniso)
            assert g_aniso.is_anisotropic is True
            assert g_aniso.dx == pytest.approx(1.0)
            assert g_aniso.dy == pytest.approx(dy)
            assert g_aniso.anisotropy_ratio == pytest.approx(abs(1.0 - dy) / dy)


def test_build_valid_mask_nodata_sentinels_and_int32_precision() -> None:
    """Test 25: Native-dtype nodata masking avoids float32 sentinel collisions."""
    # (a) float32 with NaN and +inf
    a_nan = np.array([[1.0, np.nan], [np.inf, 2.0]], dtype=np.float32)
    out_a, mask_a = build_valid_mask(a_nan, nodata=None)
    assert out_a.dtype == np.float32
    assert np.array_equal(mask_a, np.array([[True, False], [False, True]]))
    assert np.isnan(out_a[0, 1]) and np.isnan(out_a[1, 0])

    # (b) float32 with non-binary-exact float64 nodata=-9999.1
    a_f32 = np.array([[10.0, -9999.1]], dtype=np.float32)
    out_b, mask_b = build_valid_mask(a_f32, nodata=-9999.1)
    assert np.array_equal(mask_b, np.array([[True, False]]))
    assert np.isnan(out_b[0, 1])

    # (c) int16 with nodata=-32768
    a_i16 = np.array([[5, -32768]], dtype=np.int16)
    out_c, mask_c = build_valid_mask(a_i16, nodata=-32768.0)
    assert np.array_equal(mask_c, np.array([[True, False]]))
    assert np.isnan(out_c[0, 1])

    # (d) int32 neighbor 2147483600 stays valid when nodata=2147483647
    a_i32 = np.array([[2147483647, 2147483600, 100]], dtype=np.int32)
    out_d, mask_d = build_valid_mask(a_i32, nodata=2147483647.0)
    assert np.array_equal(mask_d, np.array([[False, True, True]]))
    assert np.isnan(out_d[0, 0])

    # (e) gdal_mask zeroing pixel (0, 0)
    a_gm = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    gm = np.array([[0, 255], [255, 255]], dtype=np.uint8)
    out_e, mask_e = build_valid_mask(a_gm, nodata=None, gdal_mask=gm)
    assert mask_e[0, 0] is np.bool_(False)
    assert np.isnan(out_e[0, 0])


def test_validate_height_datum_asl_missing_dem_and_valid_subtraction() -> None:
    """Test 26: ASL requires DEM and subtracts cleanly without mutating inputs."""
    dsm = np.full((10, 10), 215.0, dtype=np.float32)
    cdsm = np.full((10, 10), 210.0, dtype=np.float32)
    dem = np.full((10, 10), 200.0, dtype=np.float32)

    with pytest.raises(HeightDatumError):
        validate_height_datum(dsm, cdsm, None, "asl")

    dsm_agl, cdsm_agl, valid = validate_height_datum(dsm, cdsm, dem, "asl")
    assert np.allclose(dsm_agl, 15.0)
    assert cdsm_agl is not None and np.allclose(cdsm_agl, 10.0)
    assert valid.all()
    assert np.all(dsm == 215.0)
    assert np.all(cdsm == 210.0)


def test_validate_height_datum_negative_agl_threshold_and_outlier_masking() -> None:
    """Test 27: >0.1% negative blunders (< -0.5m) raise; <=0.1% mask to NaN."""
    arr_bad = np.full((100, 100), 5.0, dtype=np.float32)
    arr_bad.flat[:11] = -0.6
    with pytest.raises(HeightDatumError):
        validate_height_datum(arr_bad, None, None, "agl")

    arr_ok = np.full((100, 100), 5.0, dtype=np.float32)
    arr_ok.flat[:10] = -2.0
    dsm_agl, _, valid = validate_height_datum(arr_ok, None, None, "agl")
    assert not valid.flat[:10].any()
    assert valid.flat[10:].all()
    assert np.isnan(dsm_agl.flat[:10]).all()


def test_validate_height_datum_agl_with_dem_emits_warning() -> None:
    """Test 28: Supplying dem in height_mode='agl' warns and does not subtract."""
    dsm = np.array([[0.0, 10.0]], dtype=np.float32)
    dem = np.array([[5.0, 5.0]], dtype=np.float32)
    with pytest.warns(CanopyAeroWarning):
        dsm_agl, _, _ = validate_height_datum(dsm, None, dem, "agl")
    assert np.allclose(dsm_agl, dsm)


def test_validate_height_datum_agl_heuristic_asl_vs_dense_urban_core() -> None:
    """Test 29: 3-gate ASL heuristic catches ASL without false positives."""
    # (a) Inland ASL plateau 150 m
    asl_plateau = np.full((100, 100), 150.0, dtype=np.float32)
    with pytest.raises(HeightDatumError):
        validate_height_datum(asl_plateau, None, None, "agl")

    # (b) Inland ASL 50 m with 0.2% low blunders at 3 m
    asl_blunder = np.full((100, 100), 50.0, dtype=np.float32)
    asl_blunder.flat[:20] = 3.0
    with pytest.raises(HeightDatumError):
        validate_height_datum(asl_blunder, None, None, "agl")

    # (c) Dense urban core AGL: 96% buildings 15-60 m, 4% streets 0.0 m
    dense_urban = np.full((100, 100), 25.0, dtype=np.float32)
    dense_urban.flat[:400] = 0.0
    dsm_c, _, _ = validate_height_datum(dense_urban, None, None, "agl")
    assert float(np.nanmin(dsm_c)) == 0.0

    # (d) Closed-canopy forest AGL: 97% canopy 18-30 m, 3% clearings 0-1.5 m
    forest = np.full((100, 100), 22.0, dtype=np.float32)
    forest.flat[:300] = 0.5
    dsm_d, _, _ = validate_height_datum(forest, None, None, "agl")
    assert float(np.nanmin(dsm_d)) == 0.5

    # (e) 100% flat podium 15.0 m with strict_agl_check=False
    podium = np.full((100, 100), 15.0, dtype=np.float32)
    dsm_e, _, _ = validate_height_datum(
        podium, None, None, "agl", strict_agl_check=False
    )
    assert np.allclose(dsm_e, 15.0)


def test_validate_height_datum_sensor_noise_clipping_exact_bounds() -> None:
    """Test 30: Clips [-0.5, 0.0) to 0.0 inclusive of -0.5; < -0.5 triggers error."""
    arr = np.zeros(1000, dtype=np.float32)
    arr[:7] = np.array([-0.5, -0.499, -0.2, -1e-6, 0.0, 0.5, 10.0], dtype=np.float32)
    cdsm = np.zeros(1000, dtype=np.float32)
    cdsm[0] = -0.3

    dsm_agl, cdsm_agl, valid = validate_height_datum(
        arr.reshape(10, 100),
        cdsm.reshape(10, 100),
        None,
        "agl",
    )
    assert valid.all()
    assert np.all(dsm_agl.flat[:5] == 0.0)
    assert dsm_agl.flat[5] == pytest.approx(0.5)
    assert dsm_agl.flat[6] == pytest.approx(10.0)
    assert cdsm_agl is not None and cdsm_agl.flat[0] == 0.0

    bad = np.zeros(1000, dtype=np.float32)
    bad[:2] = -0.501
    with pytest.raises(HeightDatumError):
        validate_height_datum(bad.reshape(10, 100), None, None, "agl")


# ---------------------------------------------------------------------------
# Section D: windowing.py Unit Tests (10 Tests)
# ---------------------------------------------------------------------------


def test_compute_halo_pixels_methods() -> None:
    """Test 31: Computes exact stencil halos for ray_bilinear and gradient_smooth."""
    assert compute_halo_pixels("ray_bilinear", ray_step_factor=1.5) == 4
    assert compute_halo_pixels("ray_bilinear", ray_step_factor=4.2) == 7
    assert compute_halo_pixels("gradient_smooth", gradient_sigma=1.0) == 5
    assert compute_halo_pixels("gradient_smooth", gradient_sigma=2.5) == 11


def test_compute_halo_spec_corner_interior_edge_and_undersized() -> None:
    """Test 32: Halo clamping and slicing across corner, interior, edge, 5x5, 0."""
    # (a) North-west corner
    rw_a, h_a, rs_a, cs_a = compute_halo_spec(Window(0, 0, 100, 100), (500, 500), 16)
    assert rw_a == Window(0, 0, 116, 116)
    assert (h_a.pad_top, h_a.pad_bottom, h_a.pad_left, h_a.pad_right) == (0, 16, 0, 16)
    assert (rs_a, cs_a) == (slice(0, 100), slice(0, 100))

    # (b) Interior
    rw_b, h_b, rs_b, cs_b = compute_halo_spec(
        Window(100, 100, 100, 100), (500, 500), 16
    )
    assert rw_b == Window(84, 84, 132, 132)
    assert (h_b.pad_top, h_b.pad_bottom, h_b.pad_left, h_b.pad_right) == (
        16,
        16,
        16,
        16,
    )
    assert (rs_b, cs_b) == (slice(16, 116), slice(16, 116))

    # (c) South-east edge
    rw_c, h_c, rs_c, cs_c = compute_halo_spec(Window(450, 460, 50, 40), (500, 500), 16)
    assert rw_c == Window(434, 444, 66, 56)
    assert (h_c.pad_top, h_c.pad_bottom, h_c.pad_left, h_c.pad_right) == (16, 0, 16, 0)
    assert (rs_c, cs_c) == (slice(16, 56), slice(16, 66))

    # (d) Undersized 5x5 raster
    rw_d, h_d, rs_d, cs_d = compute_halo_spec(Window(0, 0, 5, 5), (5, 5), 16)
    assert rw_d == Window(0, 0, 5, 5)
    assert (h_d.pad_top, h_d.pad_bottom, h_d.pad_left, h_d.pad_right) == (0, 0, 0, 0)
    assert (rs_d, cs_d) == (slice(0, 5), slice(0, 5))

    # (e) halo=0
    rw_e, h_e, rs_e, cs_e = compute_halo_spec(Window(10, 10, 20, 20), (500, 500), 0)
    assert rw_e == Window(10, 10, 20, 20)
    assert (h_e.pad_top, h_e.pad_bottom, h_e.pad_left, h_e.pad_right) == (0, 0, 0, 0)
    assert (rs_e, cs_e) == (slice(0, 20), slice(0, 20))

    # Global pixel identity check on (b)
    grid = np.arange(500 * 500).reshape(500, 500)
    r0, c0, rh, cw = (
        int(rw_b.row_off),
        int(rw_b.col_off),
        int(rw_b.height),
        int(rw_b.width),
    )
    assert np.array_equal(
        grid[r0 : r0 + rh, c0 : c0 + cw][rs_b, cs_b], grid[100:200, 100:200]
    )


@pytest.mark.parametrize(
    ("win", "halo"),
    [
        (Window(0, 0, 10, 10), -1),
        (Window(490, 0, 20, 10), 4),
        (Window(0, 0, 0, 10), 4),
        (Window(0.5, 0, 10, 10), 4),
    ],
)
def test_compute_halo_spec_invalid_arguments(win: Window, halo: int) -> None:
    """Test 33: Invalid halo or window arguments raise CanopyAeroError."""
    with pytest.raises(CanopyAeroError):
        compute_halo_spec(win, (500, 500), halo)


def test_bounds_to_clamped_window_north_up_and_south_up() -> None:
    """Test 34: Inverse-affine bounds clamping handles north-up and south-up."""
    tfm_n = Affine(2.0, 0.0, 500000.0, 0.0, -2.0, 4000200.0)
    tfm_s = Affine(2.0, 0.0, 500000.0, 0.0, 2.0, 4000000.0)
    shape = (100, 100)

    interior = (500020.0, 4000040.0, 500060.0, 4000100.0)
    assert bounds_to_clamped_window(interior, tfm_n, shape) == Window(10, 50, 20, 30)
    assert bounds_to_clamped_window(interior, tfm_s, shape) == Window(10, 20, 20, 30)

    partial = (499980.0, 4000150.0, 500050.0, 4000220.0)
    assert bounds_to_clamped_window(partial, tfm_n, shape) == Window(0, 0, 25, 25)
    assert bounds_to_clamped_window(partial, tfm_s, shape) == Window(0, 75, 25, 25)

    edge_touch = (500200.0, 4000000.0, 500250.0, 4000100.0)
    far_oob = (500500.0, 4000500.0, 500600.0, 4000600.0)
    for b in (edge_touch, far_oob):
        assert bounds_to_clamped_window(b, tfm_n, shape) is None
        assert bounds_to_clamped_window(b, tfm_s, shape) is None

    sub_pixel = (500010.2, 4000010.2, 500010.8, 4000010.8)
    assert bounds_to_clamped_window(sub_pixel, tfm_n, shape) == Window(5, 94, 1, 1)
    assert bounds_to_clamped_window(sub_pixel, tfm_s, shape) == Window(5, 5, 1, 1)


def test_generate_tile_stream_whole_domain_exact_partition() -> None:
    """Test 35: Whole-domain tile stream partitions 150x130 into 9 exact tiles."""
    ramp = np.linspace(0.0, 9.5, 150 * 130, dtype=np.float32).reshape(150, 130)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000150.0)

    with normalize_raster_input(ramp, name="dsm", transform=tfm, crs=32631) as dsm_h:
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)
        canvas = np.full((150, 130), np.nan, dtype=np.float32)
        seen = np.zeros((150, 130), dtype=np.int32)
        tiles = list(generate_tile_stream(dsm_h, grid, tile_size=64, halo_pixels=8))
        assert len(tiles) == 9
        for t in tiles:
            r0 = int(t.core_window.row_off)
            c0 = int(t.core_window.col_off)
            rh = int(t.core_window.height)
            cw = int(t.core_window.width)
            canvas[r0 : r0 + rh, c0 : c0 + cw] = t.dsm[t.row_slice, t.col_slice]
            seen[r0 : r0 + rh, c0 : c0 + cw] += 1

        assert np.all(seen == 1)
        assert np.array_equal(canvas, ramp)


def test_generate_tile_stream_south_up_orientation_and_mask_alignment(
    tmp_path: Path,
) -> None:
    """Test 36: South-up GeoTIFF flips to north-up with swapped halo padding."""
    arr = np.zeros((60, 60), dtype=np.float32)
    arr[40:60, :] = 25.0  # northernmost 20 rows in south-up storage
    tfm_south = Affine(1.0, 0.0, 500000.0, 0.0, 1.0, 4000000.0)
    crs = CRS.from_epsg(32631)
    tif = write_geotiff(tmp_path / "south.tif", arr, tfm_south, crs, tiled=False)

    north_poly = box(500000.0, 4000030.0, 500060.0, 4000060.0)
    with normalize_raster_input(tif, name="dsm") as dsm_h:
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)
        nz = normalize_vector_zones([north_poly], grid.crs, zones_crs=grid.crs)
        tiles = list(
            generate_tile_stream(
                dsm_h,
                grid,
                zones=nz,
                tile_size=40,
                halo_pixels=4,
            )
        )
        assert len(tiles) >= 1
        for t in tiles:
            assert t.window_transform.e == -1.0
            assert t.halo.pad_top == 0
            assert t.halo.pad_bottom == 4
            core_dsm = t.dsm[t.row_slice, t.col_slice]
            assert np.allclose(core_dsm[:20, :], 25.0)
            assert np.allclose(core_dsm[20:30, :], 0.0)


def test_generate_tile_stream_polygon_partial_oob_and_zero_overlap() -> None:
    """Test 37: OOB and edge zones yield 0 tiles; partial overlap conserves area."""
    arr = np.full((100, 100), 5.0, dtype=np.float32)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000100.0)
    with normalize_raster_input(arr, name="dsm", transform=tfm, crs=32631) as dsm_h:
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)
        zones = normalize_vector_zones(
            {
                "zone_0": box(500500.0, 4000000.0, 500600.0, 4000100.0),
                "zone_1": box(500100.0, 4000000.0, 500200.0, 4000100.0),
                "zone_2": box(499950.0, 4000000.0, 500020.0, 4000050.0),
            },
            grid.crs,
            zones_crs=grid.crs,
        )
        tiles = list(
            generate_tile_stream(
                dsm_h,
                grid,
                zones=zones,
                tile_size=64,
                halo_pixels=4,
                strict_agl_check=False,
            )
        )
        assert all(t.region_id == "zone_2" for t in tiles)
        total_active = sum(
            int(t.zone_mask[t.row_slice, t.col_slice].sum()) for t in tiles
        )
        assert total_active == 1000


def test_generate_tile_stream_concave_polygon_skips_empty_tiles() -> None:
    """Test 38: Concave L-shaped polygon skips empty tiles inside its bbox."""
    arr = np.zeros((200, 200), dtype=np.float32)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000200.0)
    # Thin L-shape along left column and bottom row
    l_poly = Polygon(
        [
            (500005.0, 4000005.0),
            (500195.0, 4000005.0),
            (500195.0, 4000015.0),
            (500015.0, 4000015.0),
            (500015.0, 4000195.0),
            (500005.0, 4000195.0),
        ]
    )
    with normalize_raster_input(arr, name="dsm", transform=tfm, crs=32631) as dsm_h:
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)
        nz = normalize_vector_zones([l_poly], grid.crs, zones_crs=grid.crs)
        tiles = list(
            generate_tile_stream(dsm_h, grid, zones=nz, tile_size=50, halo_pixels=4)
        )
        assert len(tiles) == 7


def test_generate_tile_stream_cdsm_nodata_preserves_valid_dsm_buildings() -> None:
    """Test 39: CDSM nodata sets cdsm=NaN without invalidating DSM buildings."""
    dsm = np.zeros((50, 50), dtype=np.float32)
    dsm[:, :25] = 20.0
    cdsm = np.full((50, 50), -9999.0, dtype=np.float32)
    cdsm[:, 25:] = 8.0
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000050.0)

    with (
        normalize_raster_input(dsm, name="dsm", transform=tfm, crs=32631) as dsm_h,
        normalize_raster_input(
            cdsm, name="cdsm", transform=tfm, crs=32631, nodata=-9999.0
        ) as cdsm_h,
    ):
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h, cdsm=cdsm_h)
        tiles = list(
            generate_tile_stream(dsm_h, grid, cdsm=cdsm_h, tile_size=64, halo_pixels=4)
        )
        assert len(tiles) == 1
        t = tiles[0]
        assert t.valid_mask.all()
        assert t.cdsm is not None
        assert np.isnan(t.cdsm[:, :25]).all()
        assert np.allclose(t.cdsm[:, 25:], 8.0)


def test_generate_tile_stream_rejects_negative_weights() -> None:
    """Test 40: Negative valid weights raise CanopyAeroError; 0.0 and nodata pass."""
    dsm = np.zeros((50, 50), dtype=np.float32)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000050.0)

    w_ok = np.zeros((50, 50), dtype=np.float32)
    w_ok[0, 0] = -9999.0
    with (
        normalize_raster_input(dsm, name="dsm", transform=tfm, crs=32631) as dsm_h,
        normalize_raster_input(
            w_ok, name="weights", transform=tfm, crs=32631, nodata=-9999.0
        ) as w_h,
    ):
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h, weights=w_h)
        tiles = list(generate_tile_stream(dsm_h, grid, weights=w_h, tile_size=64))
        assert len(tiles) == 1
        assert tiles[0].valid_mask[0, 0] is np.bool_(False)

    w_neg = np.ones((50, 50), dtype=np.float32)
    w_neg[10, 10] = -0.1
    with (
        normalize_raster_input(dsm, name="dsm", transform=tfm, crs=32631) as dsm_h,
        normalize_raster_input(
            w_neg, name="weights", transform=tfm, crs=32631, nodata=-9999.0
        ) as w_bad_h,
    ):
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h, weights=w_bad_h)
        with pytest.raises(
            CanopyAeroError, match=r"(?i)negative.*weight|weight.*negative"
        ):
            list(generate_tile_stream(dsm_h, grid, weights=w_bad_h, tile_size=64))


# ---------------------------------------------------------------------------
# Section E: Memory Hygiene, Buffer Deallocation, and GDAL_CACHEMAX (2 Tests)
# ---------------------------------------------------------------------------


def test_gdal_cachemax_set_in_bytes_and_restored_on_exit(tmp_path: Path) -> None:
    """Test 41: GDAL_CACHEMAX is set in bytes and restored after full or early exit."""
    arr = np.zeros((64, 64), dtype=np.float32)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000064.0)
    tif = write_geotiff(
        tmp_path / "cache.tif", arr, tfm, CRS.from_epsg(32631), tiled=False
    )

    outer_bytes = 64 * 1024 * 1024
    with (
        rasterio.Env(GDAL_CACHEMAX=outer_bytes),
        normalize_raster_input(tif, name="dsm") as dsm_h,
    ):
        assert dsm_h is not None
        grid = validate_grid_alignment(dsm_h)

        # Full consumption
        for _ in generate_tile_stream(dsm_h, grid, tile_size=32, gdal_cachemax_mb=256):
            assert int(getenv()["GDAL_CACHEMAX"]) == GDAL_CACHEMAX_BYTES
        assert int(getenv()["GDAL_CACHEMAX"]) == outer_bytes

        # Early break
        for _ in generate_tile_stream(dsm_h, grid, tile_size=32, gdal_cachemax_mb=256):
            assert int(getenv()["GDAL_CACHEMAX"]) == GDAL_CACHEMAX_BYTES
            break
        assert int(getenv()["GDAL_CACHEMAX"]) == outer_bytes


def test_memory_leak_and_tile_buffer_release(tmp_path: Path) -> None:
    """Test 42: Out-of-core 4-band 4094x4094 streaming releases every TileWindow."""
    height, width = 4094, 4094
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
        "blockxsize": 256,
        "blockysize": 256,
    }

    paths = {
        name: tmp_path / f"{name}.tif" for name in ("dsm", "cdsm", "dem", "weights")
    }
    fill_values = {"dsm": 215.0, "cdsm": 210.0, "dem": 200.0, "weights": 1.0}
    chunk_rows = 512
    for name, path in paths.items():
        with rasterio.open(path, "w", **profile) as dst:
            buf = np.full((chunk_rows, width), fill_values[name], dtype=np.float32)
            for r0 in range(0, height, chunk_rows):
                rows = min(chunk_rows, height - r0)
                dst.write(buf[:rows], 1, window=Window(0, r0, width, rows))
            del buf

    gc.collect()
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss
    tracemalloc.start()

    tile_count = 0
    prev_tile_ref: weakref.ReferenceType[object] | None = None
    last_core: Window | None = None
    last_read: Window | None = None

    with open_raster_inputs(
        paths["dsm"],
        cdsm=paths["cdsm"],
        dem=paths["dem"],
        weights=paths["weights"],
    ) as handles:
        assert handles["dsm"] is not None
        grid = validate_grid_alignment(
            handles["dsm"],
            cdsm=handles["cdsm"],
            dem=handles["dem"],
            weights=handles["weights"],
        )
        for tile in generate_tile_stream(
            handles["dsm"],
            grid,
            cdsm=handles["cdsm"],
            dem=handles["dem"],
            weights=handles["weights"],
            height_mode="asl",
            tile_size=1024,
            halo_pixels=16,
            gdal_cachemax_mb=256,
        ):
            if prev_tile_ref is not None:
                gc.collect()
                assert prev_tile_ref() is None, (
                    "Generator retained prior TileWindow reference"
                )

            assert int(getenv()["GDAL_CACHEMAX"]) == GDAL_CACHEMAX_BYTES
            expected_shape = (tile.read_window.height, tile.read_window.width)
            assert tile.dsm.dtype == np.float32
            assert tile.dsm.shape == expected_shape
            assert tile.cdsm is not None and tile.cdsm.dtype == np.float32
            assert tile.dem is not None and tile.dem.dtype == np.float32
            assert tile.weights is not None and tile.weights.dtype == np.float32

            core_dsm = tile.dsm[tile.row_slice, tile.col_slice]
            assert core_dsm.shape == (tile.core_window.height, tile.core_window.width)
            assert np.allclose(core_dsm, 15.0, atol=1e-5)

            last_core = tile.core_window
            last_read = tile.read_window
            prev_tile_ref = weakref.ref(tile)
            tile_count += 1
            del core_dsm, tile

    gc.collect()
    assert prev_tile_ref is not None and prev_tile_ref() is None
    current_py, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_growth_mib = (process.memory_info().rss - baseline_rss) / (1024 * 1024)

    assert tile_count == 16
    assert last_core == Window(3072, 3072, 1022, 1022)
    assert last_read == Window(3056, 3056, 1038, 1038)
    assert peak_py / (1024 * 1024) < 90.0
    assert current_py / (1024 * 1024) < 15.0
    assert rss_growth_mib < 380.0
