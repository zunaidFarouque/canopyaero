"""Comprehensive TDD test suite for canopyaero.geometry (Module 3)."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
from affine import Affine
from rasterio.crs import CRS
from shapely import affinity
from shapely.geometry import Polygon, box

from canopyaero.geometry import (
    HAS_NUMBA,
    DirectionalAccumulator,
    HeightMoments,
    RegionAccumulator,
    accumulate_raster_morphometry,
    compute_vector_morphometry_core,
    resolve_raster_overlap,
    resolve_vector_overlap_for_zone,
)
from canopyaero.io_validate.exceptions import (
    AnisotropicPixelWarning,
    CanopyAeroWarning,
    OverlapConflictError,
)
from canopyaero.io_validate.inputs import normalize_vector_zones


def _write_tif(
    path: Path,
    arr: npt.NDArray[np.float32],
    transform: Affine,
    *,
    crs: CRS | None = None,
    nodata: float | None = None,
) -> Path:
    """Write a synthetic single-band GeoTIFF in EPSG:32631."""
    use_crs = CRS.from_epsg(32631) if crs is None else crs
    h, w = arr.shape
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "float32",
        "crs": use_crs,
        "transform": transform,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)
    return path


def _make_rotated_rect(
    cx: float, cy: float, width: float, depth: float, angle_deg: float
) -> Polygon:
    """Create a Shapely rectangle centered at (cx, cy) rotated by angle_deg CCW."""
    rect = box(cx - 0.5 * width, cy - 0.5 * depth, cx + 0.5 * width, cy + 0.5 * depth)
    return affinity.rotate(rect, angle_deg, origin=(cx, cy))


def _rasterize_polys(
    polys: list[tuple[Polygon, float]],
    shape: tuple[int, int],
    transform: Affine,
) -> npt.NDArray[np.float32]:
    """Rasterize (polygon, height) pairs onto a north-up float32 grid."""
    from rasterio.features import rasterize

    if not polys:
        return np.zeros(shape, dtype=np.float32)
    out = rasterize(
        [(p, h) for p, h in polys],
        out_shape=shape,
        transform=transform,
        fill=0.0,
        dtype="float32",
    )
    return np.asarray(out, dtype=np.float32)


def _cuboid_analytical_af(
    width: float, depth: float, height: float, azimuths_deg: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Exact projected frontal area of an axis-aligned cuboid."""
    th = np.deg2rad(azimuths_deg)
    return height * (width * np.abs(np.cos(th)) + depth * np.abs(np.sin(th)))


# ---------------------------------------------------------------------------
# Test 1: AST Import Isolation
# ---------------------------------------------------------------------------


def test_ast_import_isolation() -> None:
    """Test 1: Enforce strict acyclic import firewall and zero runtime geopandas."""
    geom_dir = Path(__file__).resolve().parents[1] / "src" / "canopyaero" / "geometry"
    py_files = sorted(geom_dir.glob("*.py"))
    assert len(py_files) == 7

    forbidden_prefixes = (
        "canopyaero.roughness",
        "canopyaero.export",
        "canopyaero._api",
    )
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        type_checking_nodes: set[ast.AST] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "TYPE_CHECKING"
            ):
                for sub in ast.walk(node):
                    type_checking_nodes.add(sub)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if node not in type_checking_nodes:
                        assert alias.name.split(".")[0] != "geopandas"
                    assert not alias.name.startswith(forbidden_prefixes)
                    if alias.name.startswith("canopyaero."):
                        assert alias.name.startswith(
                            ("canopyaero.io_validate", "canopyaero.geometry")
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if node not in type_checking_nodes:
                    assert mod.split(".")[0] != "geopandas"
                assert not mod.startswith(forbidden_prefixes)
                if mod.startswith("canopyaero."):
                    assert mod.startswith(
                        ("canopyaero.io_validate", "canopyaero.geometry")
                    )


# ---------------------------------------------------------------------------
# Test 2: Numba Dispatch and Pure-NumPy Fallback Parity
# ---------------------------------------------------------------------------


def test_backend_numba_dispatch_and_parity() -> None:
    """Test 2: Verify Numba vs CANOPYAERO_DISABLE_NUMBA=1 parity."""
    if not HAS_NUMBA:
        pytest.skip("numba not installed in this environment")

    h, w = 80, 120
    dx, dy = 1.0, 2.0
    tfm = Affine(dx, 0.0, 500000.0, 0.0, -dy, 4000000.0 + h * dy)

    dsm = np.zeros((h, w), dtype=np.float32)
    dsm[20:45, 30:70] = 12.0
    dsm[10:20, 10:20] = np.nan

    cdsm = np.zeros((h, w), dtype=np.float32)
    cdsm[25:55, 40:80] = 18.0

    yy, xx = np.mgrid[0:h, 0:w]
    weights = (1.0 + 0.5 * (yy / h) + 0.25 * (xx / w)).astype(np.float32)
    z_bins = np.array([0.0, 6.0, 12.0, 18.0, 24.0], dtype=np.float64)

    with pytest.warns(AnisotropicPixelWarning):
        res_jit = accumulate_raster_morphometry(
            dsm,
            cdsm=cdsm,
            weights=weights,
            transform=tfm,
            crs=32631,
            z_bins=z_bins,
            azimuth_count=18,
            tile_size=50,
        )

    # Run identical scene in subprocess with CANOPYAERO_DISABLE_NUMBA=1
    script = """
import json, numpy as np
from affine import Affine
from canopyaero.geometry import HAS_NUMBA, accumulate_raster_morphometry
assert HAS_NUMBA is False
h, w = 80, 120
dx, dy = 1.0, 2.0
tfm = Affine(dx, 0.0, 500000.0, 0.0, -dy, 4000000.0 + h * dy)
dsm = np.zeros((h, w), dtype=np.float32)
dsm[20:45, 30:70] = 12.0
dsm[10:20, 10:20] = np.nan
cdsm = np.zeros((h, w), dtype=np.float32)
cdsm[25:55, 40:80] = 18.0
yy, xx = np.mgrid[0:h, 0:w]
weights = (1.0 + 0.5 * (yy / h) + 0.25 * (xx / w)).astype(np.float32)
z_bins = np.array([0.0, 6.0, 12.0, 18.0, 24.0], dtype=np.float64)
res = accumulate_raster_morphometry(
    dsm, cdsm=cdsm, weights=weights, transform=tfm, crs=32631,
    z_bins=z_bins, azimuth_count=18, tile_size=50,
)
print(json.dumps({
    "lf_b": res.lambda_f_bldg.tolist(),
    "lf_v": res.lambda_f_veg.tolist(),
    "lf_zb": res.lambda_f_z_bldg.tolist(),
    "lf_zv": res.lambda_f_z_veg.tolist(),
}))
"""
    env = os.environ.copy()
    env["CANOPYAERO_DISABLE_NUMBA"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    import json

    np_out = json.loads(proc.stdout.strip().splitlines()[-1])
    np.testing.assert_allclose(
        res_jit.lambda_f_bldg, np_out["lf_b"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        res_jit.lambda_f_veg, np_out["lf_v"], rtol=1e-5, atol=1e-6
    )
    assert res_jit.lambda_f_z_bldg is not None and res_jit.lambda_f_z_veg is not None
    np.testing.assert_allclose(
        res_jit.lambda_f_z_bldg, np_out["lf_zb"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        res_jit.lambda_f_z_veg, np_out["lf_zv"], rtol=1e-5, atol=1e-6
    )


# ---------------------------------------------------------------------------
# Test 3: Cardinal Windward Sign Lock
# ---------------------------------------------------------------------------


def test_cardinal_windward_sign_lock() -> None:
    """Test 3: North-half-weighted 40x40x20 m cuboid matches exact cardinal Af."""
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 200.0)
    dsm = np.zeros((200, 200), dtype=np.float32)
    dsm[80:120, 80:120] = 20.0
    weights = np.zeros((200, 200), dtype=np.float32)
    weights[:100, :] = 1.0  # y > 100 m
    w_area = float(np.sum(weights))  # 20,000 m^2

    # 0=N, 90=E, 180=S, 270=W (azimuth_count=4)
    for method in ("ray_bilinear", "gradient_smooth"):
        m: Any = method
        res = accumulate_raster_morphometry(
            dsm,
            weights=weights,
            transform=tfm,
            crs=32631,
            raster_method=m,
            azimuth_count=4,
            ray_step_factor=2.0,
        )
        af = res.lambda_f[0] * w_area
        np.testing.assert_allclose(af[0], 800.0, rtol=0.02)
        np.testing.assert_allclose(af[2], 0.0, atol=1e-6)
        np.testing.assert_allclose(af[1], 400.0, rtol=0.03)
        np.testing.assert_allclose(af[3], 400.0, rtol=0.03)

    cuboid = box(80.0, 80.0, 120.0, 120.0)
    vres = compute_vector_morphometry_core(
        [cuboid],
        bldg_heights=[20.0],
        zones=[box(0.0, 0.0, 200.0, 200.0)],
        crs=32631,
        weight_grid=(weights, tfm),
        azimuth_count=4,
    )
    v_af = vres.lambda_f[0] * w_area
    np.testing.assert_allclose(v_af, [800.0, 400.0, 0.0, 400.0], atol=1e-9)


# ---------------------------------------------------------------------------
# Test 4 & Test 5: Overlap Policies (Raster & Vector Overhang)
# ---------------------------------------------------------------------------


def test_overlap_policies_raster_overhang() -> None:
    """Test 4: Raster overlap policies, overhang vertical bins, and strict_error."""
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 160.0)
    z_bins = np.array([0.0, 12.0, 18.0, 24.0], dtype=np.float64)
    area = 160.0 * 160.0

    # (a) Coincident 40x40 building (12m) + 40x40 tree (18m)
    dsm = np.zeros((160, 160), dtype=np.float32)
    dsm[60:100, 60:100] = 12.0
    cdsm_coinc = np.zeros((160, 160), dtype=np.float32)
    cdsm_coinc[60:100, 60:100] = 18.0
    res_c = accumulate_raster_morphometry(
        dsm, cdsm=cdsm_coinc, transform=tfm, crs=32631, z_bins=z_bins, azimuth_count=4
    )
    assert res_c.lambda_p[0] <= 1.0
    np.testing.assert_allclose(res_c.lambda_f_bldg[0, 0] * area, 480.0, atol=1e-6)
    np.testing.assert_allclose(res_c.lambda_f_veg[0, 0] * area, 240.0, atol=1e-6)
    assert res_c.lambda_f_z_veg is not None
    # 100% of veg Af in [12, 18] (bin index 1)
    assert res_c.lambda_f_z_veg[0, 0, 0] == pytest.approx(0.0, abs=1e-12)
    assert res_c.lambda_f_z_veg[0, 2, 0] == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        res_c.lambda_f_z_veg[0, 1, 0] * 6.0 * area, 240.0, atol=1e-6
    )

    # (b) 60x60 enclosing tree (18m) around 40x40 building (12m)
    cdsm_enc = np.zeros((160, 160), dtype=np.float32)
    cdsm_enc[50:110, 50:110] = 18.0
    res_e = accumulate_raster_morphometry(
        dsm, cdsm=cdsm_enc, transform=tfm, crs=32631, azimuth_count=4
    )
    np.testing.assert_allclose(res_e.lambda_f_veg[0, 0] * area, 1080.0, atol=1e-6)

    # (c) Half-straddling tree: y in [80, 120] (top half on ground, bottom half on roof)
    cdsm_half = np.zeros((160, 160), dtype=np.float32)
    cdsm_half[40:80, 60:100] = 18.0
    res_h = accumulate_raster_morphometry(
        dsm, cdsm=cdsm_half, transform=tfm, crs=32631, azimuth_count=4
    )
    # North wind (idx 0): 40*18 = 720 on ground; South wind (idx 2): 40*(18-12) = 240
    np.testing.assert_allclose(res_h.lambda_f_veg[0, 0] * area, 720.0, atol=1e-6)
    np.testing.assert_allclose(res_h.lambda_f_veg[0, 2] * area, 240.0, atol=1e-6)

    # (d) max_height policy
    ov_mh = resolve_raster_overlap(
        dsm,
        cdsm_coinc,
        np.ones((160, 160), dtype=bool),
        np.ones((160, 160), dtype=bool),
        slice(0, 160),
        slice(0, 160),
        overlap_policy="max_height",
    )
    assert ov_mh.has_overhang is False
    assert np.all(ov_mh.h_bldg_top == 0.0)

    # (e) strict_error policy
    with pytest.raises(OverlapConflictError, match="zone_overlap"):
        resolve_raster_overlap(
            dsm,
            cdsm_coinc,
            np.ones((160, 160), dtype=bool),
            np.ones((160, 160), dtype=bool),
            slice(0, 160),
            slice(0, 160),
            overlap_policy="strict_error",
            region_id="zone_overlap",
        )


def test_overlap_policies_vector_overhang() -> None:
    """Test 5: Exact 2.5D vector overhang totals and overlap policies."""
    zone = box(0.0, 0.0, 160.0, 160.0)
    area = 160.0 * 160.0
    bldg = box(60.0, 60.0, 100.0, 100.0)

    # Coincident
    r_c = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[bldg],
        tree_heights=[18.0],
        zones=[zone],
        crs=32631,
        azimuth_count=4,
    )
    assert r_c.lambda_p[0] <= 1.0
    np.testing.assert_allclose(r_c.lambda_f_bldg[0, 0] * area, 480.0, atol=1e-12)
    np.testing.assert_allclose(r_c.lambda_f_veg[0, 0] * area, 240.0, atol=1e-12)

    # Enclosing 60x60 tree
    r_e = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[box(50.0, 50.0, 110.0, 110.0)],
        tree_heights=[18.0],
        zones=[zone],
        crs=32631,
        azimuth_count=4,
    )
    np.testing.assert_allclose(r_e.lambda_f_veg[0, 0] * area, 1080.0, atol=1e-12)

    # Roof-mounted 20x20 tree
    r_r = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[box(70.0, 70.0, 90.0, 90.0)],
        tree_heights=[18.0],
        zones=[zone],
        crs=32631,
        azimuth_count=4,
    )
    np.testing.assert_allclose(r_r.lambda_f_veg[0, 0] * area, 120.0, atol=1e-12)

    # Half-straddling tree: y in [80, 120]
    r_h = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[box(60.0, 80.0, 100.0, 120.0)],
        tree_heights=[18.0],
        zones=[zone],
        crs=32631,
        azimuth_count=4,
    )
    np.testing.assert_allclose(r_h.lambda_f_veg[0, 0] * area, 720.0, atol=1e-12)
    np.testing.assert_allclose(r_h.lambda_f_veg[0, 2] * area, 240.0, atol=1e-12)

    # Self-overlapping tree crowns + max_height + strict_error
    r_so = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[box(10.0, 10.0, 30.0, 30.0), box(20.0, 10.0, 40.0, 30.0)],
        tree_heights=[10.0, 15.0],
        zones=[zone],
        crs=32631,
        azimuth_count=4,
    )
    assert r_so.lambda_p[0] <= 1.0

    r_mh = compute_vector_morphometry_core(
        [bldg],
        bldg_heights=[12.0],
        trees=[bldg],
        tree_heights=[18.0],
        zones=[zone],
        crs=32631,
        overlap_policy="max_height",
        azimuth_count=4,
    )
    assert r_mh.lambda_p_bldg[0] == 0.0
    np.testing.assert_allclose(r_mh.lambda_f_veg[0, 0] * area, 720.0, atol=1e-12)

    with pytest.raises(OverlapConflictError):
        resolve_vector_overlap_for_zone(
            [(bldg, 12.0)],
            [(bldg, 18.0, None)],
            overlap_policy="strict_error",
            zone_area=area,
            region_id="v_ov",
        )


# ---------------------------------------------------------------------------
# Test 6: Unoccluded Two-Cuboid Sum
# ---------------------------------------------------------------------------


def test_unoccluded_two_cuboid_sum() -> None:
    """Test 6: Two aligned 40x40x20 m cuboids sum to 1600 m^2 (not 800 m^2 horizon)."""
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 200.0)
    dsm = np.zeros((200, 200), dtype=np.float32)
    dsm[20:60, 80:120] = 20.0
    dsm[100:140, 80:120] = 20.0
    area = 200.0 * 200.0

    res_ray = accumulate_raster_morphometry(
        dsm, transform=tfm, crs=32631, raster_method="ray_bilinear", azimuth_count=4
    )
    np.testing.assert_allclose(res_ray.lambda_f[0, 0] * area, 1600.0, atol=1e-6)
    np.testing.assert_allclose(res_ray.lambda_f[0, 2] * area, 1600.0, atol=1e-6)

    res_grad = accumulate_raster_morphometry(
        dsm, transform=tfm, crs=32631, raster_method="gradient_smooth", azimuth_count=4
    )
    np.testing.assert_allclose(res_grad.lambda_f[0, 0] * area, 1600.0, atol=1e-3)

    b1 = box(80.0, 140.0, 120.0, 180.0)
    b2 = box(80.0, 60.0, 120.0, 100.0)
    res_vec = compute_vector_morphometry_core(
        [b1, b2],
        bldg_heights=[20.0, 20.0],
        zones=[box(0.0, 0.0, 200.0, 200.0)],
        crs=32631,
        azimuth_count=4,
    )
    np.testing.assert_allclose(res_vec.lambda_f[0, 0] * area, 1600.0, atol=1e-6)
    np.testing.assert_allclose(res_vec.lambda_f[0, 2] * area, 1600.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Test 7: Vector Analytical Exact Geometries
# ---------------------------------------------------------------------------


def test_vector_analytical_exact_geometries() -> None:
    """Test 7: Exact <1e-12 error on rotated, row-house, courtyard scenes."""
    zone = box(0.0, 0.0, 300.0, 300.0)
    area = 300.0 * 300.0
    az = np.linspace(0.0, 360.0, 36, endpoint=False)

    # (a) Axis-aligned 40x40x20
    r_a = compute_vector_morphometry_core(
        [box(130, 130, 170, 170)], bldg_heights=[20.0], zones=[zone], crs=32631
    )
    np.testing.assert_allclose(
        r_a.lambda_f[0] * area, _cuboid_analytical_af(40, 40, 20, az), rtol=1e-12
    )

    # (b) 45-deg rotated 40x40x20
    r_b = compute_vector_morphometry_core(
        [_make_rotated_rect(150, 150, 40, 40, 45.0)],
        bldg_heights=[20.0],
        zones=[zone],
        crs=32631,
    )
    np.testing.assert_allclose(
        r_b.lambda_f[0] * area,
        _cuboid_analytical_af(40, 40, 20, az - 45.0),
        rtol=1e-12,
    )

    # (c) 30-deg rotated 5x5 row-house array (20x10x15)
    rows = [
        _make_rotated_rect(50 + i * 40, 50 + j * 40, 20, 10, 30.0)
        for i in range(5)
        for j in range(5)
    ]
    r_c = compute_vector_morphometry_core(
        rows, bldg_heights=[15.0] * 25, zones=[zone], crs=32631
    )
    np.testing.assert_allclose(
        r_c.lambda_f[0] * area,
        25.0 * _cuboid_analytical_af(20, 10, 15, az + 30.0),
        rtol=1e-12,
    )

    # (d) 50x50x15 courtyard with 20x20 interior hole
    courtyard = Polygon(
        [(100, 100), (150, 100), (150, 150), (100, 150)],
        holes=[[(115, 115), (135, 115), (135, 135), (115, 135)]],
    )
    r_d = compute_vector_morphometry_core(
        [courtyard], bldg_heights=[15.0], zones=[zone], crs=32631, azimuth_count=4
    )
    # 50*15 (outer) + 20*15 (inner hole) = 1050.0 at each cardinal
    np.testing.assert_allclose(r_d.lambda_f[0] * area, [1050.0] * 4, rtol=1e-12)


# ---------------------------------------------------------------------------
# Test 8: Vector Zone Clip Boundary Guard
# ---------------------------------------------------------------------------


def test_vector_zone_clip_boundary_guard() -> None:
    """Test 8: Artificial zone-cut edges excluded; flush whole-domain walls kept."""
    bldg = box(80.0, 80.0, 120.0, 120.0)

    # (a) Sliced in half along x = 100 by zone [0, 100] x [0, 200]
    zone_half = box(0.0, 0.0, 100.0, 200.0)
    r_half = compute_vector_morphometry_core(
        [bldg], bldg_heights=[20.0], zones=[zone_half], crs=32631, azimuth_count=4
    )
    af_half = r_half.lambda_f[0] * 20000.0
    np.testing.assert_allclose(af_half[0], 400.0, atol=1e-12)  # N
    np.testing.assert_allclose(af_half[1], 0.0, atol=1e-12)  # E (artificial cut)
    np.testing.assert_allclose(af_half[2], 400.0, atol=1e-12)  # S
    np.testing.assert_allclose(af_half[3], 800.0, atol=1e-12)  # W

    # (b) zones=None synthesizes tight bounding box flush with all 4 walls
    r_tight = compute_vector_morphometry_core(
        [bldg], bldg_heights=[20.0], zones=None, crs=32631, azimuth_count=4
    )
    af_tight = r_tight.lambda_f[0] * 1600.0
    np.testing.assert_allclose(af_tight, [800.0, 800.0, 800.0, 800.0], atol=1e-12)


# ---------------------------------------------------------------------------
# Test 9: Vector Weight Grid and Porosity
# ---------------------------------------------------------------------------


def test_vector_weight_grid_and_porosity() -> None:
    """Test 9: Weighted vector morphometry, porosity_eff, 10x scale invariance, CRS."""
    from canopyaero.io_validate.exceptions import GridAlignmentError

    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 100.0)
    yy, xx = np.mgrid[0:100, 0:100]
    w_arr = np.exp(-((xx - 50.0) ** 2 + (yy - 50.0) ** 2) / (2.0 * 30.0**2)).astype(
        np.float32
    )
    zone = box(0.0, 0.0, 100.0, 100.0)
    bldgs = [box(10, 10, 30, 30), box(60, 60, 80, 80)]
    trees = [box(10, 60, 30, 80), box(60, 10, 80, 30)]

    r1 = compute_vector_morphometry_core(
        bldgs,
        bldg_heights=[10.0, 20.0],
        trees=trees,
        tree_heights=[8.0, 12.0],
        tree_porosities=[0.2, 0.6],
        zones=[zone],
        crs=32631,
        weight_grid=(w_arr, tfm),
        azimuth_count=8,
    )
    r10 = compute_vector_morphometry_core(
        bldgs,
        bldg_heights=[10.0, 20.0],
        trees=trees,
        tree_heights=[8.0, 12.0],
        tree_porosities=[0.2, 0.6],
        zones=[zone],
        crs=32631,
        weight_grid=(w_arr * 10.0, tfm),
        azimuth_count=8,
    )
    np.testing.assert_allclose(r1.lambda_p, r10.lambda_p, rtol=1e-6)
    np.testing.assert_allclose(r1.lambda_f, r10.lambda_f, rtol=1e-6)
    np.testing.assert_allclose(r1.h_mean, r10.h_mean, rtol=1e-6)
    np.testing.assert_allclose(r1.h_mean, r1.h_aw, rtol=1e-12)
    assert r1.porosity_eff is not None and r10.porosity_eff is not None
    np.testing.assert_allclose(r1.porosity_eff, r10.porosity_eff, rtol=1e-6)
    assert 0.2 < float(r1.porosity_eff[0]) < 0.6

    # Explicit CRS mismatch on weight_grid vs vector layer
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tif = _write_tif(Path(td) / "w_32632.tif", w_arr, tfm, crs=CRS.from_epsg(32632))
        with pytest.raises(GridAlignmentError):
            compute_vector_morphometry_core(
                bldgs,
                bldg_heights=[10.0, 20.0],
                zones=[zone],
                crs=32631,
                weight_grid=tif,
            )


# ---------------------------------------------------------------------------
# Test 10: Raster Accuracy, Rotation, and Anisotropy
# ---------------------------------------------------------------------------


def test_raster_accuracy_rotation_and_anisotropy() -> None:
    """Test 10: Verify accuracy bounds on axis, 30-deg, 45-deg, anisotropic."""
    # (a) Axis-aligned 40x40x20 cuboid
    tfm_200 = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 200.0)
    dsm_a = np.zeros((200, 200), dtype=np.float32)
    dsm_a[80:120, 80:120] = 20.0
    az36 = np.linspace(0.0, 360.0, 36, endpoint=False)
    ref_a = _cuboid_analytical_af(40, 40, 20, az36)
    area_a = 40000.0

    for method in ("ray_bilinear", "gradient_smooth"):
        m: Any = method
        r_a = accumulate_raster_morphometry(
            dsm_a, transform=tfm_200, crs=32631, raster_method=m, azimuth_count=36
        )
        rel_err = (r_a.lambda_f[0] * area_a - ref_a) / ref_a
        assert np.all(rel_err >= -0.041) and np.all(rel_err <= 1e-6)

    # (b) 30-deg rotated 5x5 arrays (20x20x15 at s=2.0 and sigma=1.0)
    tfm_300 = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 300.0)
    polys_b = [
        (_make_rotated_rect(60 + i * 45, 60 + j * 45, 20, 20, 30.0), 15.0)
        for i in range(5)
        for j in range(5)
    ]
    dsm_b = _rasterize_polys(polys_b, (300, 300), tfm_300)
    ref_b = 25.0 * _cuboid_analytical_af(20, 20, 15, az36 + 30.0)
    area_b = 90000.0
    for method in ("ray_bilinear", "gradient_smooth"):
        m2: Any = method
        r_b = accumulate_raster_morphometry(
            dsm_b,
            transform=tfm_300,
            crs=32631,
            raster_method=m2,
            ray_step_factor=2.0,
            gradient_sigma=0.9,
            azimuth_count=36,
        )
        rel_err_b = (r_b.lambda_f[0] * area_b - ref_b) / ref_b
        assert np.all(rel_err_b >= -0.058) and np.all(rel_err_b <= 0.135)

    # (c) 0-deg vs 45-deg rotated 40x40x20 roses at 5-deg spacing (72 azimuths)
    dsm_45 = _rasterize_polys(
        [(_make_rotated_rect(100, 100, 40, 40, 45.0), 20.0)], (200, 200), tfm_200
    )
    r0_ray = accumulate_raster_morphometry(
        dsm_a,
        transform=tfm_200,
        crs=32631,
        raster_method="ray_bilinear",
        azimuth_count=72,
    )
    r45_ray = accumulate_raster_morphometry(
        dsm_45,
        transform=tfm_200,
        crs=32631,
        raster_method="ray_bilinear",
        azimuth_count=72,
    )
    shifted_ray = np.roll(r45_ray.lambda_f[0], 9)  # 9 * 5 deg = 45 deg
    assert np.max(np.abs(shifted_ray - r0_ray.lambda_f[0]) / r0_ray.lambda_f[0]) < 0.03
    np.testing.assert_allclose(
        r0_ray.lambda_f[0], np.roll(r0_ray.lambda_f[0], 18), rtol=0.02
    )

    # (d) Anisotropic dx=1.0, dy=2.0 40x40x20 m cuboid
    tfm_aniso = Affine(1.0, 0.0, 0.0, 0.0, -2.0, 200.0)
    dsm_aniso = np.zeros((100, 200), dtype=np.float32)
    dsm_aniso[40:60, 80:120] = 20.0  # 40 m x 40 m x 20 m
    with pytest.warns(CanopyAeroWarning):
        r_an = accumulate_raster_morphometry(
            dsm_aniso, transform=tfm_aniso, crs=32631, azimuth_count=36
        )
    af_an = r_an.lambda_f[0] * (100 * 200 * 2.0)
    np.testing.assert_allclose(af_an[0], 800.0, rtol=1e-6)
    np.testing.assert_allclose(af_an[9], 800.0, rtol=1e-6)
    rel_err_an = (af_an - ref_a) / ref_a
    assert np.all(rel_err_an >= -0.041) and np.all(rel_err_an <= 1e-6)


# ---------------------------------------------------------------------------
# Test 11: Vertical Profile Closure
# ---------------------------------------------------------------------------


def test_vertical_profile_closure() -> None:
    """Test 11: sum(a_F * dz) == lambda_f for buildings/veg; gradient warning."""
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 120.0)
    dsm = np.zeros((120, 120), dtype=np.float32)
    dsm[20:60, 20:60] = 12.0
    dsm[70:100, 70:100] = 22.0
    cdsm = np.zeros((120, 120), dtype=np.float32)
    cdsm[20:60, 20:60] = 18.0
    cdsm[70:100, 20:50] = 9.0
    weights = np.full((120, 120), 2.5, dtype=np.float32)
    z_bins = np.array([0.0, 3.0, 7.5, 12.0, 18.0, 25.0, 50.0], dtype=np.float64)
    dz = np.diff(z_bins)

    res_ray = accumulate_raster_morphometry(
        dsm,
        cdsm=cdsm,
        weights=weights,
        transform=tfm,
        crs=32631,
        z_bins=z_bins,
        azimuth_count=8,
    )
    assert res_ray.lambda_f_z_bldg is not None and res_ray.lambda_f_z_veg is not None
    assert res_ray.lambda_f_z is not None
    np.testing.assert_allclose(
        np.sum(res_ray.lambda_f_z_bldg[0] * dz[:, None], axis=0),
        res_ray.lambda_f_bldg[0],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.sum(res_ray.lambda_f_z_veg[0] * dz[:, None], axis=0),
        res_ray.lambda_f_veg[0],
        rtol=1e-6,
        atol=1e-6,
    )

    res_vec = compute_vector_morphometry_core(
        [box(20, 60, 60, 100), box(70, 20, 100, 50)],
        bldg_heights=[12.0, 22.0],
        trees=[box(20, 60, 60, 100), box(20, 20, 50, 50)],
        tree_heights=[18.0, 9.0],
        zones=[box(0, 0, 120, 120)],
        crs=32631,
        z_bins=z_bins,
        azimuth_count=8,
    )
    assert res_vec.lambda_f_z_bldg is not None and res_vec.lambda_f_z_veg is not None
    np.testing.assert_allclose(
        np.sum(res_vec.lambda_f_z_bldg[0] * dz[:, None], axis=0),
        res_vec.lambda_f_bldg[0],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.sum(res_vec.lambda_f_z_veg[0] * dz[:, None], axis=0),
        res_vec.lambda_f_veg[0],
        rtol=1e-6,
        atol=1e-6,
    )

    with pytest.warns(CanopyAeroWarning):
        res_grad = accumulate_raster_morphometry(
            dsm,
            transform=tfm,
            crs=32631,
            raster_method="gradient_smooth",
            z_bins=z_bins,
            azimuth_count=4,
        )
    assert res_grad.lambda_f_z is not None and np.isnan(res_grad.lambda_f_z).all()

    res_grad_none = accumulate_raster_morphometry(
        dsm, transform=tfm, crs=32631, raster_method="gradient_smooth", azimuth_count=4
    )
    assert res_grad_none.lambda_f_z is None


# ---------------------------------------------------------------------------
# Test 12: Tile-Seam Invariance 2x2 (and South-Up)
# ---------------------------------------------------------------------------


def test_tile_seam_invariance_2x2(tmp_path: Path) -> None:
    """Test 12: Monolithic vs 2x2 tiled + south-up agree within atol=1e-5."""
    h, w = 200, 200
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000200.0)
    b1 = _make_rotated_rect(500100.0, 4000100.0, 40.0, 30.0, 30.0)
    t1 = _make_rotated_rect(500105.0, 4000105.0, 36.0, 36.0, 15.0)
    dsm = _rasterize_polys([(b1, 14.0)], (h, w), tfm)
    cdsm = _rasterize_polys([(t1, 20.0)], (h, w), tfm)
    dsm[95:105, 95:105] = np.nan  # NaN hole across row=100, col=100 seam
    yy, xx = np.mgrid[0:h, 0:w]
    weights = (1.0 + 0.3 * (yy / h)).astype(np.float32)
    z_bins = np.array([0.0, 10.0, 20.0, 30.0], dtype=np.float64)

    for method in ("ray_bilinear", "gradient_smooth"):
        m: Any = method
        zb = z_bins if m == "ray_bilinear" else None
        mono = accumulate_raster_morphometry(
            dsm,
            cdsm=cdsm,
            weights=weights,
            transform=tfm,
            crs=32631,
            raster_method=m,
            z_bins=zb,
            tile_size=256,
            azimuth_count=12,
        )
        tiled = accumulate_raster_morphometry(
            dsm,
            cdsm=cdsm,
            weights=weights,
            transform=tfm,
            crs=32631,
            raster_method=m,
            z_bins=zb,
            tile_size=100,
            azimuth_count=12,
        )
        np.testing.assert_allclose(mono.lambda_p, tiled.lambda_p, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(mono.h_mean, tiled.h_mean, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(mono.lambda_f, tiled.lambda_f, rtol=1e-5, atol=1e-5)
        if zb is not None:
            assert mono.lambda_f_z is not None and tiled.lambda_f_z is not None
            np.testing.assert_allclose(
                mono.lambda_f_z, tiled.lambda_f_z, rtol=1e-5, atol=1e-5
            )

    # South-up GeoTIFF equivalence
    tfm_south = Affine(1.0, 0.0, 500000.0, 0.0, 1.0, 4000000.0)
    dsm_s = _write_tif(tmp_path / "dsm_s.tif", dsm[::-1, :], tfm_south)
    cdsm_s = _write_tif(tmp_path / "cdsm_s.tif", cdsm[::-1, :], tfm_south)
    w_s = _write_tif(tmp_path / "w_s.tif", weights[::-1, :], tfm_south)
    res_south = accumulate_raster_morphometry(
        dsm_s, cdsm=cdsm_s, weights=w_s, z_bins=z_bins, tile_size=100, azimuth_count=12
    )
    res_north = accumulate_raster_morphometry(
        dsm,
        cdsm=cdsm,
        weights=weights,
        transform=tfm,
        crs=32631,
        z_bins=z_bins,
        tile_size=100,
        azimuth_count=12,
    )
    np.testing.assert_allclose(
        res_south.lambda_f, res_north.lambda_f, rtol=1e-5, atol=1e-5
    )


# ---------------------------------------------------------------------------
# Test 13: Nodata Cliff Guard (Patch 1 Applied)
# ---------------------------------------------------------------------------


def test_nodata_cliff_guard() -> None:
    """Test 13: Zero phantom cliffs around NaN holes (with strict_agl_check=False)."""
    tfm = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 100.0)
    # (a) Uniform 20 m roof slab with 20x20 NaN hole (Patch 1: strict_agl_check=False)
    slab = np.full((100, 100), 20.0, dtype=np.float32)
    slab[40:60, 40:60] = np.nan
    for method in ("ray_bilinear", "gradient_smooth"):
        m: Any = method
        res = accumulate_raster_morphometry(
            slab,
            transform=tfm,
            crs=32631,
            raster_method=m,
            azimuth_count=36,
            strict_agl_check=False,
        )
        np.testing.assert_allclose(res.lambda_f[0], 0.0, atol=1e-10)

    # (b) 20 m building bordered immediately upwind by a NaN band
    b_clean = np.zeros((100, 100), dtype=np.float32)
    b_clean[40:80, 40:80] = 20.0
    b_nan = b_clean.copy()
    b_nan[30:40, 40:80] = np.nan
    r_clean = accumulate_raster_morphometry(
        b_clean, transform=tfm, crs=32631, azimuth_count=4
    )
    r_nan = accumulate_raster_morphometry(
        b_nan, transform=tfm, crs=32631, azimuth_count=4
    )
    # North wind (idx 0) across NaN band does not inflate beyond clean baseline
    assert r_nan.lambda_f[0, 0] <= r_clean.lambda_f[0, 0] + 1e-6


# ---------------------------------------------------------------------------
# Test 14: Streaming Moments, Quantile, and Zero-Overlap Zone Accounting
# ---------------------------------------------------------------------------


def test_streaming_moments_and_crane_spike_quantile() -> None:
    """Test 14: Parallel Chan merge, 0.1m quantile sketch, spikes, and zero-overlap."""
    rng = np.random.default_rng(12345)
    n_tiles = 16
    per_tile = 6250  # 100,000 total
    all_h: list[npt.NDArray[np.float64]] = []
    all_w: list[npt.NDArray[np.float64]] = []

    acc = RegionAccumulator(region_id="city")
    for idx in range(n_tiles):
        h_tile = np.clip(rng.normal(12.0, 3.0, size=per_tile), 2.0, 40.0)
        w_tile = rng.uniform(0.5, 2.5, size=per_tile)
        if idx == 5:
            h_tile[0] = 150.0  # crane spike
        if idx == 11:
            h_tile[0] = 620.0  # supertall tail spike >= 500 m
        all_h.append(h_tile)
        all_w.append(w_tile)
        acc.update_weighted_batch(h_tile, w_tile)

    h_cat = np.concatenate(all_h)
    w_cat = np.concatenate(all_w)
    ref_mean = float(np.sum(w_cat * h_cat) / np.sum(w_cat))
    ref_std = float(np.sqrt(np.sum(w_cat * (h_cat - ref_mean) ** 2) / np.sum(w_cat)))

    # Weighted exact quantile
    order = np.argsort(h_cat)
    cw = np.cumsum(w_cat[order])
    target = 0.995 * float(np.sum(w_cat))
    ref_p995 = float(h_cat[order[np.searchsorted(cw, target)]])

    acc.w_dom_sum = float(np.sum(w_cat))
    acc.w_area_sum = acc.w_dom_sum
    acc.valid_pixels = len(h_cat)
    mom: HeightMoments = acc.finalize(hmax_clip_quantile=0.995)

    np.testing.assert_allclose(mom.h_mean, ref_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mom.h_aw, ref_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mom.h_std, ref_std, rtol=1e-12, atol=1e-12)
    assert mom.h_max_raw == 620.0
    assert abs(mom.h_p995 - ref_p995) < 0.1
    assert abs(mom.h_max - ref_p995) < 0.1
    assert mom.h_max < 25.0
    assert mom.zero_element_flag is False

    # Empty ground + completely out-of-bounds zero-overlap zone (Patch 3)
    tfm = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4000050.0)
    flat = np.zeros((50, 50), dtype=np.float32)
    nz = normalize_vector_zones(
        {
            "flat_zone": box(500000.0, 4000000.0, 500050.0, 4000050.0),
            "oob_zone": box(501000.0, 4001000.0, 501050.0, 4001050.0),
        },
        CRS.from_epsg(32631),
        zones_crs=32631,
    )
    res_z = accumulate_raster_morphometry(
        flat,
        transform=tfm,
        crs=32631,
        zones=nz.geometries,
        zones_crs=32631,
        azimuth_count=4,
    )
    assert len(res_z.region_ids) == 2
    assert res_z.zero_element_flag.tolist() == [True, True]
    assert res_z.h_mean[0] == 0.0
    assert res_z.nodata_fraction[1] == 1.0
    assert np.isnan(res_z.h_mean[1])
    assert isinstance(
        DirectionalAccumulator.create(1, np.zeros(4)), DirectionalAccumulator
    )
