#!/usr/bin/env python3
"""External peer-reviewed literature ground-truth validator for canopyaero.

Executes all verified cases in ``LITERATURE_BENCHMARKS`` through
``canopyaero.compute_roughness()`` and prints a structured Pass/Tolerance
summary table.

Usage:
    python benchmarks_external/validate_against_literature.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

import canopyaero
from canopyaero.io_validate.exceptions import CanopyAeroWarning

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from literature_cases import LITERATURE_BENCHMARKS  # noqa: E402


def _to_scalar(val: Any) -> float:
    """Extract a Python float from a scalar, 0D array, or single-element array."""
    arr = np.asarray(val, dtype=np.float64)
    return float(arr.reshape(-1)[0])


def compute_mho_homogeneous_peak(
    *,
    h_mean: float = 20.0,
    cd_building: float = 1.2,
    kappa: float = 0.40,
) -> tuple[float, float]:
    """Compute homogeneous Millward-Hopkins peak z0 over a dense lp=lf sweep."""
    lp_grid = np.linspace(0.01, 0.50, 491)
    morpho = {
        "lambda_p": lp_grid,
        "lambda_f": lp_grid,
        "h_mean": np.full_like(lp_grid, h_mean),
        "h_std": np.zeros_like(lp_grid),
        "h_max": np.full_like(lp_grid, h_mean),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CanopyAeroWarning)
        res = canopyaero.compute_roughness(
            morpho,
            method="millward_hopkins",
            cd_building=cd_building,
            kappa=kappa,
        )
    z0_arr = np.asarray(res["z0"], dtype=np.float64)
    peak_idx = int(np.nanargmax(z0_arr))
    return float(z0_arr[peak_idx]), float(lp_grid[peak_idx])


def _build_morphometry_and_kwargs(
    case: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map benchmark case dict to compute_roughness(morphometry, **kwargs)."""
    inp = case["inputs"]
    method = case["method"]

    morpho: dict[str, Any] = {
        "h_mean": inp["h_mean"],
        "h_std": inp.get("h_std", 0.0),
        "h_max": inp.get("h_max", inp["h_mean"]),
    }
    if method == "kent":
        morpho["lambda_p"] = inp["lambda_p_bldg"]
        morpho["lambda_p_bldg"] = inp["lambda_p_bldg"]
        morpho["lambda_p_veg"] = inp["lambda_p_veg"]
        morpho["lambda_f"] = inp["lambda_f_bldg"]
        morpho["lambda_f_bldg"] = inp["lambda_f_bldg"]
        morpho["lambda_f_veg"] = inp["lambda_f_veg"]
    else:
        morpho["lambda_p"] = inp["lambda_p"]
        morpho["lambda_f"] = inp["lambda_f"]

    kwargs: dict[str, Any] = {
        "method": method,
        "kappa": inp.get("kappa", 0.40),
        "cd_building": inp.get("cd_b", 1.2),
        "alpha": inp.get("alpha", 4.43),
        "beta": inp.get("beta", 1.0),
    }
    if method == "kent":
        kwargs["kent_base"] = case["kent_base"]
        kwargs["drag_curve"] = inp["drag_curve"]
        kwargs["porosity"] = inp["porosity"]
        kwargs["porosity_type"] = inp.get("porosity_type", "p3d")

    return morpho, kwargs


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run a single literature benchmark through canopyaero.compute_roughness()."""
    morpho, kwargs = _build_morphometry_and_kwargs(case)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CanopyAeroWarning)
        res = canopyaero.compute_roughness(morpho, **kwargs)

    z0_calc = _to_scalar(res["z0"])
    zd_calc = _to_scalar(res["zd"])
    lp_eff_calc = (
        _to_scalar(res["lambda_p_eff"]) if res.get("lambda_p_eff") is not None else None
    )
    lf_eff_calc = (
        _to_scalar(res["lambda_f_eff"]) if res.get("lambda_f_eff") is not None else None
    )

    checks: list[tuple[str, float, float, float, bool]] = []

    if case.get("published_z0_m") is not None:
        pub = float(case["published_z0_m"])
        tol = float(case["atol_z0_m"])
        checks.append(("z0 (m)", pub, z0_calc, tol, abs(z0_calc - pub) <= tol))

    if case.get("published_zd_m") is not None:
        pub = float(case["published_zd_m"])
        tol = float(case["atol_zd_m"])
        checks.append(("zd (m)", pub, zd_calc, tol, abs(zd_calc - pub) <= tol))

    if case.get("published_lambda_p_eff") is not None and lp_eff_calc is not None:
        pub = float(case["published_lambda_p_eff"])
        tol = float(case.get("atol_eff", 0.01))
        checks.append(("lp_eff", pub, lp_eff_calc, tol, abs(lp_eff_calc - pub) <= tol))

    if case.get("published_lambda_f_eff") is not None and lf_eff_calc is not None:
        pub = float(case["published_lambda_f_eff"])
        tol = float(case.get("atol_eff", 0.01))
        checks.append(("lf_eff", pub, lf_eff_calc, tol, abs(lf_eff_calc - pub) <= tol))

    if case.get("published_ratio_vs_homog_peak") is not None:
        pub_ratio = float(case["published_ratio_vs_homog_peak"])
        tol_ratio = float(case["atol_ratio"])
        hav = float(case["inputs"]["h_mean"])
        ref_homog, peak_lp = compute_mho_homogeneous_peak(
            h_mean=hav,
            cd_building=float(case["inputs"].get("cd_b", 1.2)),
            kappa=float(case["inputs"].get("kappa", 0.40)),
        )
        # Verify dynamic sweep agrees with documented homogeneous peak (~0.547 m)
        assert abs(ref_homog - float(case["homog_peak_reference_z0_m"])) <= 0.005, (
            f"Unexpected Mho homog peak {ref_homog:.4f} m at lp={peak_lp:.3f}"
        )
        calc_ratio = z0_calc / ref_homog
        checks.append(
            (
                "z0_ratio",
                pub_ratio,
                calc_ratio,
                tol_ratio,
                abs(calc_ratio - pub_ratio) <= tol_ratio,
            )
        )
        checks.append(("zd>Hav", hav, zd_calc, 0.0, zd_calc > hav))

    all_passed = bool(checks) and all(c[4] for c in checks)
    return {
        "case_id": case["case_id"],
        "method": (
            f"{case['method']}/{case['kent_base']}"
            if case["method"] == "kent"
            else case["method"]
        ),
        "match_type": case["expected_match_type"],
        "checks": checks,
        "passed": all_passed,
    }


def main() -> int:
    """Execute all benchmarks, print summary table, and return exit code."""
    results = [evaluate_case(c) for c in LITERATURE_BENCHMARKS]

    header = (
        f"{'Case ID':<32} | {'Solver':<16} | {'Metric':<9} | "
        f"{'Published':>9} | {'canopyaero':>10} | {'Delta':>8} | "
        f"{'Tol':>6} | {'Status'}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    n_pass = 0
    n_total = 0
    for r in results:
        for metric, pub, calc, tol, ok in r["checks"]:
            n_total += 1
            if ok:
                n_pass += 1
            delta = calc - pub
            status = "PASS" if ok else "FAIL"
            tol_str = ">Hav" if metric == "zd>Hav" else f"±{tol:.3f}"
            print(
                f"{r['case_id']:<32} | {r['method']:<16} | {metric:<9} | "
                f"{pub:>9.3f} | {calc:>10.3f} | {delta:>+8.3f} | "
                f"{tol_str:>6} | {status}"
            )

    print(sep)
    print(
        f"Summary: {n_pass}/{n_total} individual metric checks passed "
        f"across {len(results)} literature cases."
    )
    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
