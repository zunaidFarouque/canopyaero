"""Pytest suite for the independent peer-reviewed literature validation pack."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

from canopyaero.io_validate.exceptions import CanopyAeroWarning
from canopyaero.roughness.constants import KandaConstants
from canopyaero.roughness.kent import solve_kent

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from literature_cases import LITERATURE_BENCHMARKS  # noqa: E402
from validate_against_literature import evaluate_case  # noqa: E402


@pytest.mark.parametrize("case", LITERATURE_BENCHMARKS, ids=lambda c: c["case_id"])
def test_literature_benchmark_case(case: dict[str, Any]) -> None:
    """Verify canopyaero matches published peer-reviewed targets within tolerance."""
    res = evaluate_case(case)
    assert res["passed"], f"{case['case_id']} failed: {res['checks']}"


@pytest.mark.parametrize(
    "case_id",
    ["KENT17B_PA_LON_KAN", "KENT17B_PA_LOFF_KAN"],
)
def test_kent17b_printed_erratum_negative_control(case_id: str) -> None:
    """Verify Kent (2017b) printed positive c0/c1 errata fail published Pa targets."""
    case = next(c for c in LITERATURE_BENCHMARKS if c["case_id"] == case_id)
    inp = case["inputs"]
    pub_z0 = float(case["published_z0_m"])

    erratum_constants = KandaConstants(c0=0.17, c1=0.77)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CanopyAeroWarning)
        res = solve_kent(
            lambda_p_bldg=inp["lambda_p_bldg"],
            lambda_p_veg=inp["lambda_p_veg"],
            lambda_f_bldg=inp["lambda_f_bldg"],
            lambda_f_veg=inp["lambda_f_veg"],
            h_mean=inp["h_mean"],
            h_std=inp["h_std"],
            h_max=inp["h_max"],
            porosity=inp["porosity"],
            kent_base=case["kent_base"],
            drag_curve=inp["drag_curve"],
            alpha=inp["alpha"],
            beta=inp["beta"],
            cd_b=inp["cd_b"],
            kappa=inp["kappa"],
            kanda_constants=erratum_constants,
        )

    rel_err = abs(float(res.z0) - pub_z0) / pub_z0
    assert rel_err > 0.18, (
        f"Expected >18% failure under printed erratum constants for {case_id}, "
        f"got z0={float(res.z0):.3f} m vs published {pub_z0:.2f} m "
        f"({rel_err * 100:.1f}%)"
    )
