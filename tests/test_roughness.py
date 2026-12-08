"""Comprehensive TDD test suite for canopyaero.roughness (Module 2)."""

from __future__ import annotations

import ast
import warnings
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from canopyaero.io_validate.exceptions import (
    DomainBoundWarning,
    RoughnessSublayerWarning,
    SpikeInflationWarning,
)
from canopyaero.roughness import (
    DRAG_CURVES_KENT_2017B,
    KANDA_2013,
    MACDONALD_SQUARE,
    MACDONALD_STAGGERED,
    MILLWARD_HOPKINS_2011,
    RAUPACH_1994,
    RoughnessResult,
    aggregate_multiclass_vegetation,
    compute_cdv,
    convert_p2d_to_p3d,
    solve_kanda,
    solve_kent,
    solve_macdonald,
    solve_millward_hopkins,
    solve_raupach,
    solve_roughness,
)
from canopyaero.roughness.constants import align_and_broadcast

FORBIDDEN_TOP_LEVEL = {
    "geopandas",
    "xarray",
    "numba",
    "qgis",
    "PyQt5",
    "PyQt6",
    "umep",
}
FORBIDDEN_INTERNAL = {
    "canopyaero.geometry",
    "canopyaero.export",
    "canopyaero._api",
}
ALLOWED_EXTERNAL_INTERNAL = {"canopyaero.io_validate.exceptions"}


# ---------------------------------------------------------------------------
# Section 4.1: Architecture, Clean-Room Isolation, and Module Layout (2 Tests)
# ---------------------------------------------------------------------------


def test_ast_import_isolation_strict() -> None:
    """Test 1: Enforce strict acyclic import firewall via AST inspection."""
    roughness_dir = (
        Path(__file__).resolve().parents[1] / "src" / "canopyaero" / "roughness"
    )
    py_files = sorted(roughness_dir.glob("*.py"))
    assert len(py_files) == 8

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_TOP_LEVEL, (
                        f"{path.name}: forbidden import {alias.name}"
                    )
                    assert not any(
                        alias.name.startswith(p) for p in FORBIDDEN_INTERNAL
                    ), f"{path.name}: forbidden internal import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                top = mod.split(".")[0]
                assert top not in FORBIDDEN_TOP_LEVEL, (
                    f"{path.name}: forbidden import from {mod}"
                )
                assert not any(mod.startswith(p) for p in FORBIDDEN_INTERNAL), (
                    f"{path.name}: forbidden internal import from {mod}"
                )
                if top == "canopyaero" and not mod.startswith("canopyaero.roughness"):
                    assert mod in ALLOWED_EXTERNAL_INTERNAL, (
                        f"{path.name}: disallowed internal import {mod}"
                    )


def test_exact_eight_module_files() -> None:
    """Test 2: Verify roughness package contains exactly the 8 blueprint files."""
    roughness_dir = (
        Path(__file__).resolve().parents[1] / "src" / "canopyaero" / "roughness"
    )
    expected = {
        "__init__.py",
        "constants.py",
        "drag_curves.py",
        "macdonald.py",
        "raupach.py",
        "millward_hopkins.py",
        "kanda.py",
        "kent.py",
    }
    actual = {p.name for p in roughness_dir.glob("*.py")}
    assert actual == expected


# ---------------------------------------------------------------------------
# Section 4.2: constants.py Unit Tests (4 Tests)
# ---------------------------------------------------------------------------


def test_constants_frozen_immutability() -> None:
    """Test 3: All frozen constant dataclasses reject attribute mutation."""
    presets: list[tuple[Any, str]] = [
        (MACDONALD_STAGGERED, "alpha"),
        (MACDONALD_SQUARE, "beta"),
        (RAUPACH_1994, "cd1"),
        (MILLWARD_HOPKINS_2011, "lp_threshold"),
        (KANDA_2013, "c0"),
        (DRAG_CURVES_KENT_2017B, "guan2003_scale"),
    ]
    for obj, attr in presets:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, attr, 999.0)


def test_kanda_constants_primary_literature_parity() -> None:
    """Test 4: Verify authoritative Kanda (2013) constants including negative signs."""
    assert KANDA_2013.a0 == 1.29
    assert KANDA_2013.b0 == 0.36
    assert KANDA_2013.c0 == -0.17
    assert KANDA_2013.a1 == 0.71
    assert KANDA_2013.b1 == 20.21
    assert KANDA_2013.c1 == -0.77


def test_macdonald_presets_and_raupach_constants() -> None:
    """Test 5: Verify Macdonald staggered/square presets and Raupach (1994) values."""
    assert (MACDONALD_STAGGERED.alpha, MACDONALD_STAGGERED.beta) == (4.43, 1.0)
    assert (MACDONALD_SQUARE.alpha, MACDONALD_SQUARE.beta) == (3.59, 0.55)
    assert MACDONALD_STAGGERED.cd_b == 1.2
    assert MACDONALD_STAGGERED.kappa == 0.40
    assert RAUPACH_1994.cd1 == 7.5
    assert RAUPACH_1994.cs == 0.003
    assert RAUPACH_1994.cr == 0.3
    assert RAUPACH_1994.ustar_max == 0.3
    assert RAUPACH_1994.psi_h == 0.193


def test_align_and_broadcast_1d_against_2d() -> None:
    """Test 6: Verify 1D-to-2D alignment, shape-mismatch rejection, and scalars."""
    arr_1d = np.array([0.1, 0.2, 0.3, 0.4])
    arr_2d = np.ones((4, 12))
    is_scalar, (b1, b2), nan_mask = align_and_broadcast(arr_1d, arr_2d)
    assert is_scalar is False
    assert b1.shape == (4, 12) and b1.dtype == np.float64
    assert b2.shape == (4, 12) and b2.dtype == np.float64
    assert nan_mask.shape == (4, 12) and not nan_mask.any()
    np.testing.assert_allclose(b1[:, 0], arr_1d)
    np.testing.assert_allclose(b1[:, 11], arr_1d)

    with pytest.raises(ValueError, match="Cannot align 1D"):
        align_and_broadcast(np.array([0.1, 0.2, 0.3]), arr_2d)

    with pytest.raises(ValueError, match="at most 2D"):
        align_and_broadcast(np.zeros((2, 3, 4)), 1.0)

    is_sc, (s1, s2), nm_sc = align_and_broadcast(0.25, 10)
    assert is_sc is True
    assert s1.ndim == 0 and s2.ndim == 0
    assert not nm_sc.any()


# ---------------------------------------------------------------------------
# Section 4.3: drag_curves.py Unit Tests (4 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("p3d", "exp_g00", "exp_g03"),
    [
        (0.00, 0.803000, 1.080000),
        (0.20, 0.850760, 1.020396),
        (0.40, 0.798440, 0.872446),
        (0.60, 0.646040, 0.649378),
        (0.85, 0.3148025, 0.273921),
        (1.00, 0.041000, 0.000000),
    ],
)
def test_guan2003_and_guan2000_golden_table(
    p3d: float, exp_g00: float, exp_g03: float
) -> None:
    """Test 7: Verify Guan (2000) and Guan (2003) C_Dv against Table 3.5."""
    cdv_03 = compute_cdv(p3d, drag_curve="guan2003")
    np.testing.assert_allclose(cdv_03, exp_g03, rtol=1e-6, atol=5e-7)

    if p3d > 0.85:
        with pytest.warns(DomainBoundWarning):
            cdv_00 = compute_cdv(p3d, drag_curve="guan2000")
    else:
        cdv_00 = compute_cdv(p3d, drag_curve="guan2000")
    np.testing.assert_allclose(cdv_00, exp_g00, rtol=1e-6, atol=5e-7)


def test_guan2000_nonmonotonic_peak_and_domain_warning() -> None:
    """Test 8: Guan (2000) peaks at P3D=0.195444 and warns strictly for P3D > 0.85."""
    p3d_peak = 0.489 / (2.0 * 1.251)
    np.testing.assert_allclose(p3d_peak, 0.195443645, rtol=1e-6, atol=1e-9)
    cdv_peak = compute_cdv(p3d_peak, drag_curve="guan2000")
    np.testing.assert_allclose(cdv_peak, 0.850786, rtol=1e-6, atol=1e-9)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_cdv(0.85, drag_curve="guan2000")
        assert not any(issubclass(w.category, DomainBoundWarning) for w in caught)

    for p_oob in (0.8501, 1.00):
        with pytest.warns(DomainBoundWarning):
            compute_cdv(p_oob, drag_curve="guan2000")


def test_p2d_to_p3d_guan2003_and_grant_nickling1998() -> None:
    """Test 9: Verify P2D->P3D conversions for gamma=0.40 and 0.36, plus guards."""
    p2d = np.array([0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
    exp_040 = np.array([0.0, 0.398107, 0.525306, 0.693145, 0.815193, 0.914610, 1.0])
    exp_036 = np.array([0.0, 0.436516, 0.560236, 0.719021, 0.832021, 0.922810, 1.0])

    np.testing.assert_allclose(
        convert_p2d_to_p3d(p2d, gamma=0.40), exp_040, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        convert_p2d_to_p3d(p2d, gamma=0.36), exp_036, rtol=1e-6, atol=1e-9
    )

    with pytest.raises(ValueError, match="positive"):
        convert_p2d_to_p3d(0.5, gamma=0.0)

    out_nan = convert_p2d_to_p3d(np.array([0.2, np.nan]))
    assert isinstance(out_nan, np.ndarray)
    np.testing.assert_allclose(out_nan[0], 0.525306, rtol=1e-6, atol=1e-9)
    assert np.isnan(out_nan[1])


def test_multiclass_porosity_dict_aggregation() -> None:
    """Test 10: Multi-class dict porosity aggregation with mixed 1D/2D inputs."""
    lp_veg = {"evergreen": np.array([0.10, 0.05]), "deciduous": np.array([0.10, 0.15])}
    lf_veg = {
        "evergreen": np.array([[0.08, 0.10], [0.04, 0.06]]),
        "deciduous": np.array([[0.06, 0.08], [0.12, 0.10]]),
    }
    porosity = {"evergreen": 0.20, "deciduous": 0.60}

    summary = aggregate_multiclass_vegetation(
        lp_veg, lf_veg, porosity, drag_curve="guan2003"
    )
    cdv_ev = 1.08 * (1.0 - 0.20**1.8)
    cdv_de = 1.08 * (1.0 - 0.60**1.8)

    exp_lp_eff = np.array(
        [
            [0.80 * 0.10 + 0.40 * 0.10, 0.80 * 0.10 + 0.40 * 0.10],
            [0.80 * 0.05 + 0.40 * 0.15, 0.80 * 0.05 + 0.40 * 0.15],
        ]
    )
    exp_lf_eff = (cdv_ev / 1.2) * lf_veg["evergreen"] + (cdv_de / 1.2) * lf_veg[
        "deciduous"
    ]
    exp_p_eff = np.array(
        [
            [(0.20 * 0.10 + 0.60 * 0.10) / 0.20] * 2,
            [(0.20 * 0.05 + 0.60 * 0.15) / 0.20] * 2,
        ]
    )
    exp_cdv_eff = (cdv_ev * lf_veg["evergreen"] + cdv_de * lf_veg["deciduous"]) / (
        lf_veg["evergreen"] + lf_veg["deciduous"]
    )

    np.testing.assert_allclose(
        summary.lambda_p_veg_eff, exp_lp_eff, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        summary.lambda_f_veg_eff, exp_lf_eff, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(summary.porosity_eff, exp_p_eff, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(summary.cd_veg_eff, exp_cdv_eff, rtol=1e-6, atol=1e-9)

    with pytest.raises(KeyError):
        aggregate_multiclass_vegetation(lp_veg, lf_veg, {"evergreen": 0.20})


# ---------------------------------------------------------------------------
# Section 4.4: macdonald.py Unit Tests (2 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lp", "lf", "alpha", "beta", "exp_zd", "exp_z0"),
    [
        (0.10, 0.10, 4.43, 1.00, 2.2446369, 1.2141819),
        (0.25, 0.20, 4.43, 1.00, 4.8303596, 1.0375131),
        (0.50, 0.30, 4.43, 1.00, 7.6244283, 0.3433062),
        (0.25, 0.20, 3.59, 0.55, 4.5513658, 0.6610251),
    ],
)
def test_macdonald_golden_reference_table(
    lp: float, lf: float, alpha: float, beta: float, exp_zd: float, exp_z0: float
) -> None:
    """Test 11: Verify Macdonald et al. (1998) against Table 3.1."""
    zd, z0 = solve_macdonald(lp, lf, 10.0, alpha=alpha, beta=beta, cd_b=1.2, kappa=0.40)
    np.testing.assert_allclose(zd, exp_zd, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0, exp_z0, rtol=1e-6, atol=1e-9)


def test_macdonald_zero_and_unity_analytical_guards() -> None:
    """Test 12: Verify zero/unity analytical boundary guards for Macdonald."""
    with pytest.warns(DomainBoundWarning):
        zd0, z00 = solve_macdonald(0.0, 0.0, 10.0)
    assert zd0 == 0.0 and z00 == 0.0

    zd_nf, z0_nf = solve_macdonald(0.25, 0.0, 10.0)
    np.testing.assert_allclose(zd_nf, 4.830360, rtol=1e-6, atol=1e-9)
    assert z0_nf == 0.0

    with pytest.warns(DomainBoundWarning):
        zd1, z01 = solve_macdonald(1.0, 0.30, 10.0)
    assert zd1 == 10.0 and z01 == 0.0

    zd_nh, z0_nh = solve_macdonald(0.25, 0.20, 0.0)
    assert zd_nh == 0.0 and z0_nh == 0.0


# ---------------------------------------------------------------------------
# Section 4.5: raupach.py Unit Tests (3 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lf", "exp_zd", "exp_z0"),
    [
        (0.05, 3.3098963, 0.4115624),
        (0.25, 5.5807143, 1.2798570),
        (0.60, 6.8326236, 1.0126496),
    ],
)
def test_raupach_golden_reference_table(
    lf: float, exp_zd: float, exp_z0: float
) -> None:
    """Test 13: Verify Raupach (1994) against Table 3.2 (including +psi_h sign)."""
    zd, z0 = solve_raupach(lf, 10.0)
    np.testing.assert_allclose(zd, exp_zd, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0, exp_z0, rtol=1e-6, atol=1e-9)


def test_raupach_ustar_cap_continuity_at_029() -> None:
    """Test 14: Confirm smooth peak z0/H = 0.134248 across lambda_f = 0.29 cap."""
    _, z0_lo = solve_raupach(0.289999, 1.0)
    _, z0_at = solve_raupach(0.290000, 1.0)
    _, z0_hi = solve_raupach(0.290001, 1.0)
    np.testing.assert_allclose(z0_at, 0.134248, rtol=1e-6, atol=5e-7)
    assert abs(float(z0_at) - float(z0_lo)) < 1e-5
    assert abs(float(z0_hi) - float(z0_at)) < 1e-5


def test_raupach_zero_and_tiny_lf_stability() -> None:
    """Test 15: Verify exact (0, 0) guards and small-lf Taylor stability."""
    with pytest.warns(DomainBoundWarning):
        zd0, z00 = solve_raupach(0.0, 10.0)
    assert zd0 == 0.0 and z00 == 0.0

    zd_h0, z0_h0 = solve_raupach(0.2, 0.0)
    assert zd_h0 == 0.0 and z0_h0 == 0.0

    for tiny_lf in (1e-10, 1e-15):
        zd_t, z0_t = solve_raupach(tiny_lf, 10.0)
        assert np.isfinite(zd_t) and zd_t >= 0.0
        assert np.isfinite(z0_t) and z0_t >= 0.0


# ---------------------------------------------------------------------------
# Section 4.6: millward_hopkins.py Unit Tests (2 Tests)
# ---------------------------------------------------------------------------


def test_millward_hopkins_continuity_across_019() -> None:
    """Test 16: Verify Table 3.3 continuity across lambda_p = 0.19 splice."""
    zd_u_lo, z0_u_lo = solve_millward_hopkins(0.189999, 0.20, 15.0, h_std=0.0)
    zd_u_hi, z0_u_hi = solve_millward_hopkins(0.190001, 0.20, 15.0, h_std=0.0)
    np.testing.assert_allclose(zd_u_lo, 11.282216, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(z0_u_lo, 0.365585, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(zd_u_hi, 11.289265, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(z0_u_hi, 0.364089, rtol=1e-6, atol=5e-7)
    assert abs(float(zd_u_hi) - float(zd_u_lo)) / float(zd_u_hi) < 0.001

    zd_h_lo, z0_h_lo = solve_millward_hopkins(0.189999, 0.20, 15.0, h_std=5.0)
    zd_h_hi, z0_h_hi = solve_millward_hopkins(0.190001, 0.20, 15.0, h_std=5.0)
    np.testing.assert_allclose(zd_h_lo, 15.179091, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0_h_lo, 0.871494, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(zd_h_hi, 15.186153, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0_h_hi, 0.869998, rtol=1e-6, atol=1e-9)


def test_millward_hopkins_high_density_and_guards() -> None:
    """Test 17: Verify Table 3.3 high-density points, ultra-sparse floor, and guards."""
    zd_uh, z0_uh = solve_millward_hopkins(0.45, 0.30, 15.0, h_std=0.0)
    np.testing.assert_allclose(zd_uh, 13.266543, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0_uh, 0.108253, rtol=1e-6, atol=1e-9)

    zd_hh, z0_hh = solve_millward_hopkins(0.45, 0.30, 15.0, h_std=5.0)
    np.testing.assert_allclose(zd_hh, 18.187315, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0_hh, 0.610622, rtol=1e-6, atol=1e-9)

    zd_sp, z0_sp = solve_millward_hopkins(1e-5, 1e-5, 10.0, h_std=2.0)
    assert float(zd_sp) >= 0.0 and float(z0_sp) >= 0.0

    with pytest.warns(DomainBoundWarning):
        assert solve_millward_hopkins(0.0, 0.2, 10.0) == (0.0, 0.0)
    with pytest.warns(DomainBoundWarning):
        zd_lp1, z0_lp1 = solve_millward_hopkins(1.0, 0.2, 10.0)
        assert float(zd_lp1) >= 0.0 and z0_lp1 == 0.0
    assert solve_millward_hopkins(0.25, 0.0, 10.0)[1] == 0.0
    assert solve_millward_hopkins(0.25, 0.2, 0.0) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Section 4.7: kanda.py Unit Tests (4 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hav", "hstd", "hmax", "lp", "lf", "hmax_raw", "exp_zd", "exp_z0", "warn_cls"),
    [
        (20.0, 0.0, 20.0, 0.25, 0.20, None, 15.663114, 1.473269, None),
        (15.0, 6.0, 40.0, 0.30, 0.25, None, 19.257697, 1.304498, None),
        (15.0, 6.0, 40.0, 0.70, 0.30, None, 25.521375, 0.181950, DomainBoundWarning),
        (20.0, 0.0, 20.0, 0.70, 0.30, None, 20.000000, 0.082856, DomainBoundWarning),
        (12.0, 2.0, 16.0, 0.25, 0.20, 80.0, 11.261680, 0.887700, SpikeInflationWarning),
        (
            12.068,
            2.149273,
            12.0,
            0.25,
            0.20,
            80.0,
            9.397868,
            0.896208,
            SpikeInflationWarning,
        ),
    ],
)
def test_kanda_golden_reference_table(
    hav: float,
    hstd: float,
    hmax: float,
    lp: float,
    lf: float,
    hmax_raw: float | None,
    exp_zd: float,
    exp_z0: float,
    warn_cls: type[Warning] | None,
) -> None:
    """Test 18: Verify all 6 rows of Table 3.4 for Kanda et al. (2013)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        zd, z0, _ = solve_kanda(lp, lf, hav, hstd, hmax, h_max_raw=hmax_raw)
    if warn_cls is not None:
        assert any(issubclass(w.category, warn_cls) for w in caught)
    else:
        assert not caught
    np.testing.assert_allclose(zd, exp_zd, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(z0, exp_z0, rtol=1e-5, atol=1e-6)


def test_kanda_regression_against_kent2017b_sign_drop_erratum() -> None:
    """Test 19: Regression guard against Kent (2017b) dropped-minus-sign erratum."""
    lp_sweep = np.linspace(0.05, 0.90, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainBoundWarning)
        zd_sw, z0_sw, _ = solve_kanda(lp_sweep, 0.25, 15.0, 6.0, 40.0)
    assert isinstance(zd_sw, np.ndarray) and isinstance(z0_sw, np.ndarray)
    assert np.all(zd_sw > 0.0)
    assert np.all(z0_sw > 0.0)

    zd_30, z0_30, _ = solve_kanda(0.30, 0.25, 15.0, 6.0, 40.0)
    np.testing.assert_allclose(zd_30, 19.257697, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(z0_30, 1.304498, rtol=1e-6, atol=1e-9)
    assert abs(float(zd_30) - 15.866197) > 3.0
    assert abs(float(z0_30) - 1.569813) > 0.2


def test_kanda_clamping_and_warnings() -> None:
    """Test 20: Verify X > 1.0 and zd/Hmax > 1.0 clamping and warning emission."""
    with pytest.warns(DomainBoundWarning):
        zd_x, _, diag_x = solve_kanda(0.30, 0.25, 15.0, 10.0, 20.0)
    assert diag_x.kanda_clamped is True
    assert diag_x.domain_bound_flagged is True
    assert float(zd_x) <= 20.0

    with pytest.warns((DomainBoundWarning, RoughnessSublayerWarning)) as caught:
        zd_u, _, diag_u = solve_kanda(0.70, 0.30, 20.0, 0.0, 20.0)
    cats = {w.category for w in caught}
    assert DomainBoundWarning in cats
    assert RoughnessSublayerWarning in cats
    assert diag_u.kanda_clamped is True
    assert diag_u.domain_bound_flagged is True
    assert diag_u.rsl_ratio_flagged is True
    assert zd_u == 20.0


def test_kanda_crane_spike_inflation_warning() -> None:
    """Test 21: Verify SpikeInflationWarning > 5% vs. benign <= 5% shift."""
    with warnings.catch_warnings(record=True) as caught_a:
        warnings.simplefilter("always")
        _, _, d_a = solve_kanda(0.25, 0.20, 12.0, 2.0, 16.0, h_max_raw=80.0)
    assert any(issubclass(w.category, SpikeInflationWarning) for w in caught_a)
    np.testing.assert_allclose(d_a.spike_inflation_pct, 14.793530, rtol=1e-6, atol=1e-9)

    with warnings.catch_warnings(record=True) as caught_b:
        warnings.simplefilter("always")
        _, _, d_b = solve_kanda(0.25, 0.20, 12.068, 2.149273, 12.0, h_max_raw=80.0)
    assert any(issubclass(w.category, SpikeInflationWarning) for w in caught_b)
    np.testing.assert_allclose(d_b.spike_inflation_pct, 39.624716, rtol=1e-5, atol=1e-6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, d_ok = solve_kanda(0.25, 0.20, 12.0, 2.0, 16.0, h_max_raw=16.5)
        assert not any(issubclass(w.category, SpikeInflationWarning) for w in caught)
    assert float(d_ok.spike_inflation_pct) <= 5.0


# ---------------------------------------------------------------------------
# Section 4.8: kent.py Unit Tests (3 Tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("drag_curve", "p3d", "exp_lp", "exp_lf", "mac_zd", "mac_z0", "kan_zd", "kan_z0"),
    [
        ("guan2003", 0.00, 0.35, 0.288000, 8.594945, 1.148767, 18.272647, 1.067814),
        ("guan2003", 0.20, 0.32, 0.282040, 8.087274, 1.324286, 17.739446, 1.173274),
        ("guan2003", 0.40, 0.29, 0.267245, 7.544509, 1.482715, 17.173208, 1.255924),
        ("guan2003", 0.60, 0.26, 0.244938, 6.964503, 1.614598, 16.568117, 1.312280),
        ("guan2003", 1.00, 0.20, 0.180000, 5.683563, 1.714310, 15.207949, 1.299640),
        ("guan2000", 0.00, 0.35, 0.260300, 8.594945, 1.060109, 18.272647, 0.985404),
        ("guan2000", 0.20, 0.32, 0.265076, 8.087274, 1.263316, 17.739446, 1.119256),
        ("guan2000", 0.40, 0.29, 0.259844, 7.544509, 1.452191, 17.173208, 1.230069),
        ("guan2000", 0.60, 0.26, 0.244604, 6.964503, 1.612978, 16.568117, 1.310963),
        ("guan2000", 1.00, 0.20, 0.184100, 5.683563, 1.744896, 15.207949, 1.322827),
    ],
)
def test_kent_golden_table_macdonald_and_kanda(
    drag_curve: str,
    p3d: float,
    exp_lp: float,
    exp_lf: float,
    mac_zd: float,
    mac_z0: float,
    kan_zd: float,
    kan_z0: float,
) -> None:
    """Test 22: Verify all 10 rows of Table 3.6 across Macdonald and Kanda bases."""
    dc: Any = drag_curve
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainBoundWarning)
        res_mac = solve_kent(
            0.20,
            0.15,
            0.18,
            0.12,
            14.0,
            h_std=5.0,
            h_max=35.0,
            porosity=p3d,
            kent_base="macdonald",
            drag_curve=dc,
        )
        res_kan = solve_kent(
            0.20,
            0.15,
            0.18,
            0.12,
            14.0,
            h_std=5.0,
            h_max=35.0,
            porosity=p3d,
            kent_base="kanda",
            drag_curve=dc,
        )

    np.testing.assert_allclose(res_mac.lambda_p_eff, exp_lp, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(res_mac.lambda_f_eff, exp_lf, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(res_mac.zd, mac_zd, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(res_mac.z0, mac_z0, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(res_kan.zd, kan_zd, rtol=1e-6, atol=5e-7)
    np.testing.assert_allclose(res_kan.z0, kan_z0, rtol=1e-6, atol=5e-7)


def test_kent_bit_for_bit_limit_reductions() -> None:
    """Test 23: Verify exact bit-for-bit reductions for zero/solid/transparent veg."""
    # (a) Zero vegetation
    mac_zd, mac_z0 = solve_macdonald(0.20, 0.18, 14.0)
    k_mac = solve_kent(0.20, 0.0, 0.18, 0.0, 14.0, porosity=0.4, kent_base="macdonald")
    assert k_mac.zd == mac_zd and k_mac.z0 == mac_z0

    kan_zd, kan_z0, _ = solve_kanda(0.20, 0.18, 14.0, 5.0, 35.0)
    k_kan = solve_kent(
        0.20, 0.0, 0.18, 0.0, 14.0, h_std=5.0, h_max=35.0, kent_base="kanda"
    )
    assert k_kan.zd == kan_zd and k_kan.z0 == kan_z0

    # (b) Solid-equivalent vegetation (P3D=0.0, cd_veg_override=1.2)
    mac_sum_zd, mac_sum_z0 = solve_macdonald(0.35, 0.30, 14.0)
    k_sol_m = solve_kent(
        0.20,
        0.15,
        0.18,
        0.12,
        14.0,
        porosity=0.0,
        cd_veg_override=1.2,
        kent_base="macdonald",
    )
    assert k_sol_m.zd == mac_sum_zd and k_sol_m.z0 == mac_sum_z0

    kan_sum_zd, kan_sum_z0, _ = solve_kanda(0.35, 0.30, 14.0, 5.0, 35.0)
    k_sol_k = solve_kent(
        0.20,
        0.15,
        0.18,
        0.12,
        14.0,
        h_std=5.0,
        h_max=35.0,
        porosity=0.0,
        cd_veg_override=1.2,
        kent_base="kanda",
    )
    assert k_sol_k.zd == kan_sum_zd and k_sol_k.z0 == kan_sum_z0

    # (c) Fully transparent vegetation (P3D=1.0, guan2003), even with separate h_veg
    k_trans = solve_kent(
        0.20,
        0.15,
        0.18,
        0.12,
        14.0,
        h_veg=8.0,
        h_std=5.0,
        h_std_veg=2.0,
        h_max=35.0,
        h_max_veg=15.0,
        porosity=1.0,
        drag_curve="guan2003",
        kent_base="kanda",
    )
    assert k_trans.lambda_p_eff == 0.20
    assert k_trans.lambda_f_eff == 0.18
    assert k_trans.zd == kan_zd and k_trans.z0 == kan_z0


def test_kent_p2d_conversion_and_multiclass_integration() -> None:
    """Test 24: Verify p2d porosity conversion and multi-class dict coupling."""
    r_040 = solve_kent(
        0.20,
        0.15,
        0.18,
        0.12,
        14.0,
        h_std=5.0,
        h_max=35.0,
        porosity=0.20,
        porosity_type="p2d",
        p2d_exponent=0.40,
    )
    r_036 = solve_kent(
        0.20,
        0.15,
        0.18,
        0.12,
        14.0,
        h_std=5.0,
        h_max=35.0,
        porosity=0.20,
        porosity_type="p2d",
        p2d_exponent=0.36,
    )
    assert float(r_040.porosity_eff) != float(r_036.porosity_eff)
    np.testing.assert_allclose(r_040.porosity_eff, 0.20**0.40, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(r_036.porosity_eff, 0.20**0.36, rtol=1e-6, atol=1e-9)

    for base in ("kanda", "macdonald"):
        b: Any = base
        res_mc = solve_kent(
            0.20,
            {"evergreen": 0.10, "deciduous": 0.05},
            0.18,
            {"evergreen": 0.08, "deciduous": 0.04},
            14.0,
            h_std=5.0,
            h_max=35.0,
            porosity={"evergreen": 0.20, "deciduous": 0.60},
            kent_base=b,
        )
        assert np.isfinite(res_mc.zd) and float(res_mc.zd) > 0.0
        assert np.isfinite(res_mc.z0) and float(res_mc.z0) > 0.0


# ---------------------------------------------------------------------------
# Section 4.9: Dispatcher, Broadcasting, NaN Propagation, QA Flags (6 Tests)
# ---------------------------------------------------------------------------


def test_solve_roughness_unified_dispatcher_all_methods() -> None:
    """Test 25: Unified solve_roughness dispatcher matches direct solver calls."""
    r_mac = solve_roughness(0.25, 0.20, 10.0, method="macdonald")
    assert isinstance(r_mac, RoughnessResult)
    assert (r_mac.zd, r_mac.z0) == solve_macdonald(0.25, 0.20, 10.0)

    r_rau = solve_roughness(0.25, 0.20, 10.0, method="raupach")
    assert (r_rau.zd, r_rau.z0) == solve_raupach(0.20, 10.0)

    r_mh = solve_roughness(0.25, 0.20, 15.0, h_std=5.0, method="millward_hopkins")
    assert (r_mh.zd, r_mh.z0) == solve_millward_hopkins(0.25, 0.20, 15.0, 5.0)

    r_kan = solve_roughness(0.30, 0.25, 15.0, h_std=6.0, h_max=40.0, method="kanda")
    k_zd, k_z0, _ = solve_kanda(0.30, 0.25, 15.0, 6.0, 40.0)
    assert r_kan.zd == k_zd and r_kan.z0 == k_z0

    r_knt = solve_roughness(
        0.20,
        0.18,
        14.0,
        h_std=5.0,
        h_max=35.0,
        lambda_p_veg=0.15,
        lambda_f_veg=0.12,
        method="kent",
    )
    knt = solve_kent(0.20, 0.15, 0.18, 0.12, 14.0, h_std=5.0, h_max=35.0)
    assert r_knt.zd == knt.zd and r_knt.z0 == knt.z0
    assert r_knt.lambda_p_eff == knt.lambda_p_eff
    assert r_knt.lambda_f_eff == knt.lambda_f_eff


def test_broadcasting_scalar_1d_and_2d_all_solvers() -> None:
    """Test 26: Scalar, 1D (5,), and 1D+2D (5, 36) broadcasting across all solvers."""
    for m in ("macdonald", "raupach", "millward_hopkins", "kanda", "kent"):
        meth: Any = m
        res_sc = solve_roughness(0.25, 0.20, 15.0, h_std=4.0, h_max=30.0, method=meth)
        assert isinstance(res_sc.zd, float)
        assert isinstance(res_sc.z0, float)
        assert isinstance(res_sc.rsl_warning, bool)

        lp_1d = np.array([0.15, 0.20, 0.25, 0.30, 0.35])
        lf_1d = np.array([0.10, 0.15, 0.20, 0.22, 0.25])
        h_1d = np.array([10.0, 12.0, 15.0, 18.0, 20.0])
        hs_1d = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        hm_1d = np.array([20.0, 24.0, 30.0, 36.0, 40.0])
        res_1d = solve_roughness(
            lp_1d, lf_1d, h_1d, h_std=hs_1d, h_max=hm_1d, method=meth
        )
        assert isinstance(res_1d.zd, np.ndarray) and res_1d.zd.shape == (5,)
        assert res_1d.zd.dtype == np.float64

        rng = np.random.default_rng(42)
        lf_2d = rng.uniform(0.10, 0.30, size=(5, 36))
        res_2d = solve_roughness(
            lp_1d, lf_2d, h_1d, h_std=hs_1d, h_max=hm_1d, method=meth
        )
        assert isinstance(res_2d.zd, np.ndarray) and res_2d.zd.shape == (5, 36)
        assert isinstance(res_2d.z0, np.ndarray) and res_2d.z0.shape == (5, 36)
        sc_00 = solve_roughness(
            float(lp_1d[0]),
            float(lf_2d[0, 0]),
            float(h_1d[0]),
            h_std=float(hs_1d[0]),
            h_max=float(hm_1d[0]),
            method=meth,
        )
        np.testing.assert_allclose(res_2d.zd[0, 0], sc_00.zd, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res_2d.z0[0, 0], sc_00.z0, rtol=1e-12, atol=1e-12)


def test_mixed_shape_bool_mask_alignment_kent() -> None:
    """Patch test: 1D (5,) lp_veg + scalar lf_veg + 2D (5, 36) lf_bldg."""
    lp_bldg = np.full(5, 0.20)
    lp_veg = np.array([0.10, 0.15, 0.12, 0.08, 0.20])
    lf_bldg = np.full((5, 36), 0.18)
    h_mean = np.full(5, 14.0)
    h_std = np.full(5, 5.0)
    h_max = np.full(5, 35.0)

    for base in ("macdonald", "kanda"):
        b: Any = base
        with pytest.warns(DomainBoundWarning):
            res = solve_roughness(
                lp_bldg,
                lf_bldg,
                h_mean,
                h_std=h_std,
                h_max=h_max,
                lambda_p_veg=lp_veg,
                lambda_f_veg=0.0,
                porosity=0.95,
                drag_curve="guan2000",
                kent_base=b,
                method="kent",
            )
        assert isinstance(res.zd, np.ndarray) and res.zd.shape == (5, 36)
        assert isinstance(res.domain_bound_flagged, np.ndarray)
        assert res.domain_bound_flagged.shape == (5, 36)
        assert res.domain_bound_flagged.all()


def test_nan_propagation_all_solvers_no_exceptions() -> None:
    """Test 27: Elementwise NaN propagation across all solvers without exceptions."""
    shape = (3, 4)
    base_lp = np.full(shape, 0.25)
    base_lf = np.full(shape, 0.20)
    base_h = np.full(shape, 15.0)
    base_hs = np.full(shape, 4.0)
    base_hm = np.full(shape, 30.0)
    base_por = np.full(shape, 0.40)

    for idx in range(6):
        lp = base_lp.copy()
        lf = base_lf.copy()
        h = base_h.copy()
        hs = base_hs.copy()
        hm = base_hm.copy()
        por = base_por.copy()
        [lp, lf, h, hs, hm, por][idx][1, 2] = np.nan

        for m in ("macdonald", "raupach", "millward_hopkins", "kanda", "kent"):
            if m == "raupach" and idx in (0, 3, 4, 5):
                continue
            if m == "macdonald" and idx in (3, 4, 5):
                continue
            if m == "millward_hopkins" and idx in (4, 5):
                continue
            if m == "kanda" and idx == 5:
                continue
            meth: Any = m
            res = solve_roughness(
                lp,
                lf,
                h,
                h_std=hs,
                h_max=hm,
                porosity=por,
                lambda_p_veg=0.10,
                lambda_f_veg=0.10,
                method=meth,
            )
            assert isinstance(res.zd, np.ndarray) and isinstance(res.z0, np.ndarray)
            assert np.isnan(res.zd[1, 2]) and np.isnan(res.z0[1, 2])
            finite_mask = np.ones(shape, dtype=bool)
            finite_mask[1, 2] = False
            assert np.all(np.isfinite(res.zd[finite_mask]))
            assert np.all(np.isfinite(res.z0[finite_mask]))


def test_rsl_warning_triggers_and_flags() -> None:
    """Test 28: Verify RoughnessSublayerWarning and rsl_warning conditions."""
    # (a) reference_height <= 2.5 * h_mean
    with pytest.warns(RoughnessSublayerWarning):
        r_a = solve_roughness(
            0.25, 0.20, 10.0, method="macdonald", reference_height=20.0
        )
    assert r_a.rsl_warning is True

    # (b) reference_height <= zd
    with pytest.warns(RoughnessSublayerWarning):
        r_b = solve_roughness(
            0.25, 0.20, 10.0, method="macdonald", reference_height=4.0
        )
    assert r_b.rsl_warning is True

    # (c) Ultra-low FAI: h_mean > 0, lambda_f < 0.05, lambda_p > 0.15
    with pytest.warns(RoughnessSublayerWarning):
        r_c = solve_roughness(0.25, 0.03, 10.0, method="macdonald")
    assert r_c.rsl_warning is True

    # Clean inertial sublayer regime
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_ok = solve_roughness(
            0.25, 0.20, 10.0, method="macdonald", reference_height=50.0
        )
        assert not any(issubclass(w.category, RoughnessSublayerWarning) for w in caught)
    assert r_ok.rsl_warning is False


def test_zero_element_flag_per_zone() -> None:
    """Test 29: Verify zero_element_flag marks empty zones cleanly in batches."""
    with pytest.warns(DomainBoundWarning):
        res = solve_roughness(
            np.array([0.0, 0.30]),
            np.array([0.0, 0.25]),
            np.array([0.0, 15.0]),
            method="macdonald",
        )
    assert isinstance(res.zero_element_flag, np.ndarray)
    np.testing.assert_array_equal(res.zero_element_flag, np.array([True, False]))
    assert isinstance(res.zd, np.ndarray) and isinstance(res.z0, np.ndarray)
    assert res.zd[0] == 0.0 and res.z0[0] == 0.0
    assert res.zd[1] > 0.0 and res.z0[1] > 0.0
