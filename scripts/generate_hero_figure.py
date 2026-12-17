"""Generate the publication-grade hero graphic for canopyaero's README and PyPI page.

Uses 100% programmatic synthetic urban geometry (MIT-clean, zero external rasters)
and computes all plotted curves directly through canopyaero's public API.

Usage:
    python scripts/generate_hero_figure.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from affine import Affine
from matplotlib.colors import LinearSegmentedColormap

from canopyaero import compute_morphometry, compute_roughness


def _get(container: Any, *keys: str) -> np.ndarray:
    """Safely extract a NumPy array from either a dict or xarray.Dataset."""
    for key in keys:
        if key in container:
            return np.asarray(container[key], dtype=np.float64)
    raise KeyError(f"None of {keys} found in result container.")


def build_synthetic_urban_scene(
    size: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Affine]:
    """Create a 200x200 m (1 m) 30°-rotated urban neighborhood with overhanging trees."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    cx, cy = size / 2.0, size / 2.0

    # Rotate local coordinates by 30 degrees to showcase oblique street-grid handling
    theta = np.deg2rad(30.0)
    xr = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
    yr = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)

    dsm = np.zeros((size, size), dtype=np.float32)
    cdsm = np.zeros((size, size), dtype=np.float32)

    # Programmatic staggered blocks with heterogeneous heights (10 m to 34 m)
    rng = np.random.default_rng(42)
    block_centers_x = np.arange(-72, 80, 36)
    block_centers_y = np.arange(-72, 80, 32)
    heights = [11.0, 14.0, 18.0, 24.0, 32.0, 12.0, 20.0, 15.0, 28.0]

    idx = 0
    for bx in block_centers_x:
        for by in block_centers_y:
            w = 18.0 if (idx % 2 == 0) else 22.0
            h_len = 14.0 if (idx % 3 == 0) else 16.0
            in_bldg = (np.abs(xr - bx) <= w / 2.0) & (np.abs(yr - by) <= h_len / 2.0)
            b_height = heights[idx % len(heights)] + float(rng.uniform(-1.5, 1.5))
            dsm[in_bldg] = np.float32(b_height)
            idx += 1

    # Add street trees and courtyard/roof-overhanging mature crowns (12 m to 20 m)
    tree_specs = [
        (-54, -40, 9.0, 16.0),
        (-18, -42, 10.5, 18.5),
        (18, -38, 8.5, 15.0),
        (54, -40, 9.5, 17.0),
        (-52, -8, 10.0, 18.0),
        (-16, -6, 11.0, 19.5),
        (20, -10, 9.0, 16.5),
        (52, -6, 10.0, 17.5),
        (-54, 24, 9.5, 17.0),
        (-18, 26, 10.5, 19.0),
        (18, 22, 8.5, 15.5),
        (54, 26, 9.5, 16.5),
        (-36, 56, 11.0, 18.5),
        (4, 54, 10.0, 17.5),
        (40, 56, 9.5, 16.0),
        (-36, -66, 9.5, 16.5),
        (4, -64, 10.5, 18.0),
        (40, -66, 9.0, 15.5),
    ]
    for tx, ty, rad, th in tree_specs:
        dist = np.hypot(xr - tx, yr - ty)
        in_tree = dist <= rad
        crown_h = th * np.sqrt(np.maximum(0.0, 1.0 - 0.35 * (dist / rad) ** 2))
        cdsm[in_tree] = np.maximum(cdsm[in_tree], crown_h[in_tree].astype(np.float32))

    # Synthetic 2D elliptical flux-footprint weight grid (prevailing SW wind)
    wx = (x - (cx - 10.0)) * np.cos(np.deg2rad(35)) + (y - (cy + 8.0)) * np.sin(np.deg2rad(35))
    wy = -(x - (cx - 10.0)) * np.sin(np.deg2rad(35)) + (y - (cy + 8.0)) * np.cos(np.deg2rad(35))
    weights = np.exp(-0.5 * ((wx / 52.0) ** 2 + (wy / 34.0) ** 2)).astype(np.float32)

    transform = Affine(1.0, 0.0, 500000.0, 0.0, -1.0, 4500000.0)
    return dsm, cdsm, weights, transform


def main() -> None:
    dsm, cdsm, weights, transform = build_synthetic_urban_scene(size=200)
    z_bins = np.arange(0.0, 40.0, 2.0)

    # 1. Run canopyaero morphometry engine (native-grid wide-step bilinear ray sweep)
    morpho = compute_morphometry(
        dsm=dsm,
        cdsm=cdsm,
        weights=weights,
        transform=transform,
        crs="EPSG:32631",
        height_mode="agl",
        overlap_policy="building_precedence",
        raster_method="ray_bilinear",
        min_element_height=2.0,
        azimuth_count=36,
        z_bins=z_bins,
        return_format="dict",
    )

    azimuths_deg = _get(morpho, "azimuth", "azimuths")
    lf_total = _get(morpho, "lambda_f")[0]
    lf_bldg = _get(morpho, "lambda_f_bldg")[0]
    afz_bldg = np.nanmean(_get(morpho, "lambda_f_z_bldg")[0], axis=-1)
    afz_veg = np.nanmean(_get(morpho, "lambda_f_z_veg")[0], axis=-1)
    z_mid = 0.5 * (z_bins[:-1] + z_bins[1:])

    # 2. Sweep seasonal 3D canopy porosity within guan2000's valid [0, 0.85] domain
    p3d_grid = np.linspace(0.10, 0.85, 25)
    z0_g03, zd_g03, z0_g00 = [], [], []
    for p in p3d_grid:
        res_03 = compute_roughness(
            morpho,
            method="kent",
            kent_base="kanda",
            drag_curve="guan2003",
            porosity=float(p),
        )
        res_00 = compute_roughness(
            morpho,
            method="kent",
            kent_base="kanda",
            drag_curve="guan2000",
            porosity=float(p),
        )
        z0_g03.append(float(np.nanmean(_get(res_03, "z0"))))
        zd_g03.append(float(np.nanmean(_get(res_03, "zd"))))
        z0_g00.append(float(np.nanmean(_get(res_00, "z0"))))

    # 3. Publication-grade styling (BLM / GMD aesthetic)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.2,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.9,
        }
    )

    c_bldg = "#1E4E79"   # Deep slate blue
    c_veg = "#2E8B57"    # Sea/forest green
    c_accent = "#D97706" # Muted amber (Guan 2000 contrast)
    c_dark = "#0F172A"   # Slate ink
    c_muted = "#64748B"  # Subtle gray

    fig = plt.figure(figsize=(15.2, 4.85), dpi=250, facecolor="white")
    gs = gridspec.GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1.05, 1.0, 0.95, 1.25],
        wspace=0.35,
        left=0.045,
        right=0.955,
        top=0.75,
        bottom=0.21,
    )

    # --- Panel (a): Urban Surface Input ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#F8FAFC")
    bldg_cmap = LinearSegmentedColormap.from_list("bldg", ["#CBD5E1", "#3B82F6", "#1E3A5F"])
    dsm_masked = np.ma.masked_where(dsm < 2.0, dsm)
    cdsm_masked = np.ma.masked_where(cdsm < 2.0, cdsm)

    ax0.imshow(dsm_masked, cmap=bldg_cmap, vmin=0, vmax=35, origin="upper", extent=[0, 200, 0, 200])
    ax0.imshow(cdsm_masked, cmap="Greens", vmin=0, vmax=24, alpha=0.68, origin="upper", extent=[0, 200, 0, 200])
    ax0.contour(
        np.linspace(0, 200, 200),
        np.linspace(200, 0, 200),
        weights,
        levels=[0.25, 0.55, 0.85],
        colors="#0F172A",
        linestyles="--",
        linewidths=0.9,
        alpha=0.75,
    )
    ax0.set_xlabel("Easting (m)")
    ax0.set_ylabel("Northing (m)")
    ax0.set_xticks([0, 100, 200])
    ax0.set_yticks([0, 100, 200])

    p_b = mpatches.Patch(color=c_bldg, label="Buildings (DSM)")
    p_v = mpatches.Patch(color=c_veg, alpha=0.75, label="Canopy (CDSM)")
    p_w = mlines.Line2D([], [], color=c_dark, ls="--", lw=1.0, alpha=0.8, label="Footprint weights")
    ax0.legend(
        handles=[p_b, p_v, p_w],
        loc="lower left",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CBD5E1",
        handlelength=1.4,
    )

    # --- Panel (b): 360° Directional Frontal Area Rose ---
    ax1 = fig.add_subplot(gs[0, 1], projection="polar")
    # Slightly shrink and center the polar circle so "N" sits cleanly below the aligned title row
    pos1 = ax1.get_position()
    ax1.set_position([pos1.x0, pos1.y0 + 0.015, pos1.width, pos1.height * 0.86])

    ax1.set_theta_zero_location("N")
    ax1.set_theta_direction(-1)
    th_rad = np.deg2rad(np.append(azimuths_deg, azimuths_deg[0]))
    lf_t_closed = np.append(lf_total, lf_total[0])
    lf_b_closed = np.append(lf_bldg, lf_bldg[0])

    ax1.fill(th_rad, lf_t_closed, color=c_veg, alpha=0.22)
    ax1.plot(th_rad, lf_t_closed, color=c_veg, lw=1.8, label="Total $\\lambda_f(\\theta)$")
    ax1.fill(th_rad, lf_b_closed, color=c_bldg, alpha=0.30)
    ax1.plot(th_rad, lf_b_closed, color=c_bldg, lw=1.8, label="Buildings $\\lambda_{f,b}(\\theta)$")

    ax1.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax1.set_xticklabels(["N", "E", "S", "W"], fontweight="bold", color=c_dark)
    ax1.set_yticks([0.2, 0.4, 0.6])
    ax1.set_rlabel_position(135)
    ax1.grid(color="#CBD5E1", lw=0.7)
    ax1.tick_params(axis="y", labelsize=8, colors=c_muted)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
    )

    # --- Panel (c): Vertical Frontal Area Density Profile ---
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.barh(z_mid, afz_bldg, height=1.8, color=c_bldg, alpha=0.85, label="Buildings $a_{F,b}(z)$")
    ax2.barh(z_mid, afz_veg, left=afz_bldg, height=1.8, color=c_veg, alpha=0.78, label="Canopy $a_{F,v}(z)$")
    ax2.set_xlabel("Frontal Area Density (m$^{-1}$)")
    ax2.set_ylabel("Height AGL, $z$ (m)")
    ax2.set_ylim(0, 38)
    ax2.grid(axis="x", color="#E2E8F0", lw=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # --- Panel (d): Seasonal Porous Roughness (Kent 2017b + Kanda 2013) ---
    ax3 = fig.add_subplot(gs[0, 3])
    ax3.axvspan(0.15, 0.25, color="#DCFCE7", alpha=0.75, zorder=0)
    ax3.axvspan(0.55, 0.65, color="#FEF3C7", alpha=0.75, zorder=0)
    ax3.text(0.20, 0.96, "Leaf-on", transform=ax3.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#166534", fontweight="bold")
    ax3.text(0.60, 0.96, "Leaf-off", transform=ax3.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#92400E", fontweight="bold")

    l1 = ax3.plot(p3d_grid, z0_g03, color=c_bldg, lw=2.2, label="$z_0$ (Guan 2003, default)")
    l2 = ax3.plot(p3d_grid, z0_g00, color=c_accent, lw=1.9, ls="--", label="$z_0$ (Guan 2000)")
    ax3.set_xlabel("3D Canopy Porosity, $P_{3D}$")
    ax3.set_ylabel("Roughness Length, $z_0$ (m)", color=c_bldg)
    ax3.tick_params(axis="y", colors=c_bldg)
    ax3.set_xlim(0.10, 0.85)
    # Give clean bottom room for the legend and top room for Leaf-on/Leaf-off badges
    z0_min, z0_max = min(min(z0_g03), min(z0_g00)), max(max(z0_g03), max(z0_g00))
    z0_span = z0_max - z0_min
    ax3.set_ylim(z0_min - 0.48 * z0_span, z0_max + 0.14 * z0_span)
    ax3.grid(color="#E2E8F0", lw=0.8)
    ax3.spines["top"].set_visible(False)

    ax3_r = ax3.twinx()
    l3 = ax3_r.plot(p3d_grid, zd_g03, color=c_veg, lw=1.9, ls=":", label="$z_d$ (Displacement)")
    ax3_r.set_ylabel("Displacement Height, $z_d$ (m)", color=c_veg)
    ax3_r.tick_params(axis="y", colors=c_veg)
    zd_min, zd_max = min(zd_g03), max(zd_g03)
    zd_span = zd_max - zd_min
    ax3_r.set_ylim(zd_min - 0.52 * zd_span, zd_max + 0.24 * zd_span)
    ax3_r.spines["top"].set_visible(False)

    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax3.legend(
        lines,
        labels,
        loc="lower center",
        fontsize=7.8,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CBD5E1",
        borderpad=0.35,
        labelspacing=0.25,
    )

    # --- Lock All 4 Panel Titles to the Exact Same Horizontal Baseline ---
    title_y = 0.795
    panel_titles = [
        (ax0, "(a) 30° Urban DSM + CDSM"),
        (ax1, "(b) 360° Frontal Area $\\lambda_f(\\theta)$"),
        (ax2, "(c) Vertical Profile $a_F(z)$"),
        (ax3, "(d) Porous Roughness (Kent + Kanda)"),
    ]
    for ax, title in panel_titles:
        pos = ax.get_position()
        fig.text(pos.x0, title_y, title, fontsize=11, fontweight="bold", color=c_dark, va="bottom", ha="left")

    # --- Highlighted Top Hero Banner ---
    banner = mpatches.FancyBboxPatch(
        (0.004, 0.878),
        0.992,
        0.114,
        boxstyle="square,pad=0.0",
        transform=fig.transFigure,
        facecolor="#0F172A",
        edgecolor="#0F172A",
        zorder=5,
    )
    fig.patches.append(banner)

    # Subtle accent bar on the left edge of the banner
    fig.patches.append(
        mpatches.Rectangle(
            (0.004, 0.878),
            0.007,
            0.114,
            transform=fig.transFigure,
            facecolor="#2E8B57",
            edgecolor="none",
            zorder=6,
        )
    )

    fig.text(
        0.025,
        0.935,
        "canopyaero",
        fontsize=18.5,
        fontweight="bold",
        color="white",
        va="center",
        zorder=7,
    )
    fig.text(
        0.155,
        0.935,
        "|   Headless Urban Aerodynamic Morphometry & Porous-Vegetation Roughness",
        fontsize=11.5,
        color="#CBD5E1",
        va="center",
        zorder=7,
    )
    fig.text(
        0.975,
        0.935,
        "Pure Python  •  MIT License",
        fontsize=9.5,
        fontweight="bold",
        color="#94A3B8",
        ha="right",
        va="center",
        zorder=7,
    )

    # --- Bottom Pipeline Strip ---
    fig.text(
        0.50,
        0.045,
        "Inputs: 1 m GeoTIFF (DSM/CDSM/DEM) or 2.5D Polygons + 2D Footprint Weights   →   "
        "Out-of-Core Streaming (<1 GiB RAM)   →   Exports: CF-1.12 NetCDF  •  GeoParquet 1.1  •  SUEWS",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.9),
    )

    # Subtle outer frame for clean rendering on both GitHub Light and Dark Mode
    fig.patches.append(
        mpatches.Rectangle(
            (0.004, 0.008),
            0.992,
            0.984,
            transform=fig.transFigure,
            fill=False,
            edgecolor="#CBD5E1",
            linewidth=1.2,
            zorder=10,
        )
    )

    out_path = Path("docs/assets/canopyaero_overview.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved hero graphic to {out_path.resolve()}")


if __name__ == "__main__":
    main()