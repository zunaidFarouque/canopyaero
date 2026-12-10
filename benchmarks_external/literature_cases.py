"""Independent peer-reviewed literature ground-truth benchmark cases for canopyaero.

All inputs and published targets are extracted exclusively from primary peer-reviewed
journal articles (Kent et al., 2017a, BLM 164:183-213; Kent et al., 2017b, JWEIA
169:168-176). Zero UMEP source code or proprietary city rasters were referenced.
"""

from __future__ import annotations

from typing import Any

LITERATURE_BENCHMARKS: list[dict[str, Any]] = [
    {
        "case_id": "KENT17B_PA_BLDG_MAC",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), "
            "Buildings Only"
        ),
        "method": "macdonald",
        "inputs": {
            "lambda_p": 0.00,
            "lambda_f": 0.00,
            "h_mean": 5.75,
            "h_std": 2.39,
            "h_max": 16.50,
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.00,
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "integer / 0 d.p. ('0 m')",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.01,
        "atol_zd_m": None,
        "notes": (
            "Verifies exact zero-element boundary guard against published 0 m "
            "roughness."
        ),
    },
    {
        "case_id": "KENT17B_PA_BLDG_KAN",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), "
            "Buildings Only"
        ),
        "method": "kanda",
        "inputs": {
            "lambda_p": 0.00,
            "lambda_f": 0.00,
            "h_mean": 5.75,
            "h_std": 2.39,
            "h_max": 16.50,
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.00,
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "integer / 0 d.p. ('0 m')",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.01,
        "atol_zd_m": None,
        "notes": (
            "Verifies Kanda zero-element guard (prevents spurious "
            "c0*(X^2-X)*Hmax > 0 at lp=0)."
        ),
    },
    {
        "case_id": "KENT17B_PA_LON_MAC",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), Leaf-On"
        ),
        "method": "kent",
        "kent_base": "macdonald",
        "inputs": {
            "lambda_p_bldg": 0.00,
            # Exact inversion: published lp_v_lon (0.59) / (1 - 0.20)
            "lambda_p_veg": 0.7375,
            "lambda_f_bldg": 0.00,
            "lambda_f_veg": 0.41,
            "h_mean": 11.30,
            "h_std": 4.67,
            "h_max": 29.00,
            "porosity": 0.20,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.18,
        "published_lambda_p_eff": 0.60,
        "published_lambda_f_eff": 0.29,
        "published_precision": "2 d.p. (±0.005 rounding on Table 1 inputs)",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.02,
        "atol_zd_m": None,
        "atol_eff": 0.011,
        "notes": (
            "canopyaero gives z0=0.189 m (or 0.174 m at lp_eff=0.60); delta "
            "reflects Table 1 2 d.p. rounding."
        ),
    },
    {
        "case_id": "KENT17B_PA_LON_KAN",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), Leaf-On"
        ),
        "method": "kent",
        "kent_base": "kanda",
        "inputs": {
            "lambda_p_bldg": 0.00,
            "lambda_p_veg": 0.7375,
            "lambda_f_bldg": 0.00,
            "lambda_f_veg": 0.41,
            "h_mean": 11.30,
            "h_std": 4.67,
            "h_max": 29.00,
            "porosity": 0.20,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.32,
        "published_lambda_p_eff": 0.60,
        "published_lambda_f_eff": 0.29,
        "published_precision": "2 d.p.",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.02,
        "atol_zd_m": None,
        "atol_eff": 0.011,
        "notes": (
            "canopyaero gives z0=0.326 m; rejects Kent 2017b printed erratum "
            "c1=+0.77 (0.397 m)."
        ),
    },
    {
        "case_id": "KENT17B_PA_LOFF_MAC",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), Leaf-Off"
        ),
        "method": "kent",
        "kent_base": "macdonald",
        "inputs": {
            "lambda_p_bldg": 0.00,
            "lambda_p_veg": 0.7375,
            "lambda_f_bldg": 0.00,
            "lambda_f_veg": 0.41,
            "h_mean": 11.30,
            "h_std": 4.67,
            "h_max": 29.00,
            "porosity": 0.60,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.99,
        "published_lambda_p_eff": 0.30,
        "published_lambda_f_eff": 0.22,
        "published_precision": "2 d.p.",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.02,
        "atol_zd_m": None,
        "atol_eff": 0.01,
        "notes": (
            "canopyaero gives z0=1.006 m (or 0.980 m at lp_eff=0.30); confirms "
            "5.5x seasonal z0 jump."
        ),
    },
    {
        "case_id": "KENT17B_PA_LOFF_KAN",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) & Section 3 (pp. 172-173) — Urban Park (Pa), Leaf-Off"
        ),
        "method": "kent",
        "kent_base": "kanda",
        "inputs": {
            "lambda_p_bldg": 0.00,
            "lambda_p_veg": 0.7375,
            "lambda_f_bldg": 0.00,
            "lambda_f_veg": 0.41,
            "h_mean": 11.30,
            "h_std": 4.67,
            "h_max": 29.00,
            "porosity": 0.60,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 0.92,
        "published_lambda_p_eff": 0.30,
        "published_lambda_f_eff": 0.22,
        "published_precision": "2 d.p.",
        "expected_match_type": "exact_formula",
        "atol_z0_m": 0.02,
        "atol_zd_m": None,
        "atol_eff": 0.01,
        "notes": (
            "canopyaero gives z0=0.922 m; rejects Kent 2017b printed erratum "
            "c1=+0.77 (1.111 m)."
        ),
    },
    {
        "case_id": "KENT17B_CCHV_LON_EFF",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) — City Centre High Vegetation (CC_hv), Leaf-On"
        ),
        "method": "kent",
        "kent_base": "kanda",
        "inputs": {
            "lambda_p_bldg": 0.27,
            # Exact inversion: published lp_v_lon (0.21) / (1 - 0.20)
            "lambda_p_veg": 0.2625,
            "lambda_f_bldg": 0.23,
            "lambda_f_veg": 0.26,
            "h_mean": 14.90,
            "h_std": 7.99,
            "h_max": 46.60,
            "porosity": 0.20,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": None,
        "published_lambda_p_eff": 0.48,
        "published_lambda_f_eff": 0.42,
        "published_precision": (
            "2 d.p. (Table 1 effective morphometry; Table 2 zd/z0 omitted in "
            "retrieved text)"
        ),
        "expected_match_type": "exact_formula",
        "atol_z0_m": None,
        "atol_zd_m": None,
        "atol_eff": 0.01,
        "notes": (
            "Verifies joint bldg+veg coupling: lp_eff=0.480, lf_eff=0.414 "
            "(vs. guan2003 0.451)."
        ),
    },
    {
        "case_id": "KENT17B_SBHV_LON_EFF",
        "source_citation": (
            "Kent et al. (2017b), J. Wind Eng. Ind. Aerodyn. 169:168-176, "
            "Table 1 (p. 172) — Suburban High Vegetation (SB_hv), Leaf-On"
        ),
        "method": "kent",
        "kent_base": "kanda",
        "inputs": {
            "lambda_p_bldg": 0.18,
            # Exact inversion: published lp_v_lon (0.29) / (1 - 0.20)
            "lambda_p_veg": 0.3625,
            "lambda_f_bldg": 0.12,
            "lambda_f_veg": 0.29,
            "h_mean": 10.80,
            "h_std": 5.37,
            "h_max": 33.30,
            "porosity": 0.20,
            "drag_curve": "guan2000",
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": None,
        "published_lambda_p_eff": 0.47,
        "published_lambda_f_eff": 0.33,
        "published_precision": (
            "2 d.p. (Table 1 effective morphometry; Table 2 zd/z0 omitted in "
            "retrieved text)"
        ),
        "expected_match_type": "exact_formula",
        "atol_z0_m": None,
        "atol_zd_m": None,
        "atol_eff": 0.01,
        "notes": (
            "Verifies suburban high-veg coupling: lp_eff=0.470, lf_eff=0.326 "
            "(vs. guan2003 0.367)."
        ),
    },
    {
        "case_id": "KENT17A_FIG1B_RAUPACH_PEAK",
        "source_citation": (
            "Kent et al. (2017a), Boundary-Layer Meteorol. 164(2):183-213, "
            "Fig. 1b caption & Sec. 3.2 (pp. 190-191) — Homogeneous Peak z0"
        ),
        "method": "raupach",
        "inputs": {
            "lambda_p": 0.290,
            "lambda_f": 0.290,
            "h_mean": 20.0,
            "h_std": 0.0,
            "h_max": 20.0,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 3.00,  # Published text: "0.15 Hav" for Hav = 20 m
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "0.05 Hav text-summary increment (±0.50 m)",
        "expected_match_type": "qualitative_or_anemometric",
        "atol_z0_m": 0.50,
        "atol_zd_m": None,
        "notes": (
            "canopyaero gives 2.685 m (0.1342 Hav); confirms +psi_h sign "
            "(erroneous -psi_h yields 1.824 m)."
        ),
    },
    {
        "case_id": "KENT17A_FIG1B_MAC_SQ_PEAK",
        "source_citation": (
            "Kent et al. (2017a), Boundary-Layer Meteorol. 164(2):183-213, "
            "Fig. 1b caption & Sec. 3.2 (pp. 190-191) — Homogeneous "
            "Square-Array Peak z0"
        ),
        "method": "macdonald",
        "inputs": {
            "lambda_p": 0.197,
            "lambda_f": 0.197,
            "h_mean": 20.0,
            "h_std": 0.0,
            "h_max": 20.0,
            "alpha": 3.59,
            "beta": 0.55,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 2.00,  # Published text: "0.10 Hav" for Hav = 20 m
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "0.05 Hav text-summary increment (±0.50 m)",
        "expected_match_type": "qualitative_or_anemometric",
        "atol_z0_m": 0.50,
        "atol_zd_m": None,
        "notes": (
            "canopyaero square preset peaks at 1.714 m (0.0857 Hav); staggered "
            "peaks at 2.710 m (0.1355 Hav)."
        ),
    },
    {
        "case_id": "KENT17A_FIG1B_KANDA_HOMOG_PEAK",
        "source_citation": (
            "Kent et al. (2017a), Boundary-Layer Meteorol. 164(2):183-213, "
            "Fig. 1b caption & Sec. 3.2 (pp. 190-191) — Homogeneous Kanda Peak z0"
        ),
        "method": "kanda",
        "inputs": {
            "lambda_p": 0.164,
            "lambda_f": 0.164,
            "h_mean": 20.0,
            "h_std": 0.0,
            "h_max": 20.0,
            "alpha": 4.43,
            "beta": 1.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": 2.00,  # Published text: "0.10 Hav" for Hav = 20 m
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "0.05 Hav text-summary increment (±0.50 m)",
        "expected_match_type": "qualitative_or_anemometric",
        "atol_z0_m": 0.50,
        "atol_zd_m": None,
        "notes": (
            "canopyaero gives 1.924 m (0.0962 Hav), matching 0.10 Hav within 3.8%."
        ),
    },
    {
        "case_id": "KENT17A_FIG1D_MHO_KSSW_HETERO",
        "source_citation": (
            "Kent et al. (2017a), Boundary-Layer Meteorol. 164(2):183-213, "
            "Fig. 1c-d caption & Sec. 3.2 (pp. 189-191) — Heterogeneous London "
            "KSSW Array"
        ),
        "method": "millward_hopkins",
        "inputs": {
            "lambda_p": 0.333,
            "lambda_f": 0.333,
            "h_mean": 20.0,
            "h_std": 11.0,
            "h_max": 117.0,
            "cd_b": 1.2,
            "kappa": 0.40,
        },
        "published_zd_m": None,
        "published_z0_m": None,
        "published_ratio_vs_homog_peak": 4.0,
        "homog_peak_reference_z0_m": 0.547,
        "published_lambda_p_eff": None,
        "published_lambda_f_eff": None,
        "published_precision": "factor-of-four peak ratio & zd > Hav regime bound",
        "expected_match_type": "qualitative_or_anemometric",
        "atol_ratio": 0.25,
        "notes": (
            "canopyaero yields zd=26.94 m (>Hav) and z0=2.194 m (4.01x homog "
            "peak) under bulk Af*."
        ),
    },
]
