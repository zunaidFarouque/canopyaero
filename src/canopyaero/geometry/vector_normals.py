"""Exact analytical 2.5D polygon-edge normal projection for buildings and trees."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import shapely
from affine import Affine
from rasterio.crs import CRS
from rasterio.enums import WktVersion
from rasterio.features import geometry_mask
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

from canopyaero.geometry.moments import HeightMoments, RegionAccumulator
from canopyaero.geometry.overlap import (
    OverlapPolicy,
    resolve_vector_overlap_for_zone,
)
from canopyaero.io_validate.crs_datum import (
    build_valid_mask,
    crs_equivalent,
    validate_projected_crs,
)
from canopyaero.io_validate.exceptions import (
    CanopyAeroError,
    GridAlignmentError,
    HeightDatumError,
)
from canopyaero.io_validate.inputs import (
    CRSInput,
    RegionID,
    WeightGridInput,
    normalize_raster_input,
    normalize_vector_zones,
    normalize_weight_grid,
)
from canopyaero.io_validate.windowing import bounds_to_clamped_window

if TYPE_CHECKING:
    import geopandas as gpd

_EDGE_TOL_M: float = 1e-7
_MIN_SEG_LEN_M: float = 1e-9


@dataclass(frozen=True)
class VectorMorphometryBundle:
    """Output bundle returned by ``compute_vector_normals_for_zones``."""

    region_ids: tuple[RegionID, ...]
    geometry_wkb: tuple[bytes, ...]
    crs_wkt: str
    moments: tuple[HeightMoments, ...]
    lambda_f: npt.NDArray[np.float64]
    lambda_f_bldg: npt.NDArray[np.float64]
    lambda_f_veg: npt.NDArray[np.float64]
    lambda_f_z: npt.NDArray[np.float64] | None
    lambda_f_z_bldg: npt.NDArray[np.float64] | None
    lambda_f_z_veg: npt.NDArray[np.float64] | None
    porosity_eff: npt.NDArray[np.float64] | None


def project_oriented_ring_edges(
    coords: npt.NDArray[np.float64],
    is_physical: npt.NDArray[np.bool_],
    edge_weights: npt.NDArray[np.float64],
    h_lo: float,
    h_hi: float,
    sin_theta: npt.NDArray[np.float64],
    cos_theta: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64] | None,
    out_af: npt.NDArray[np.float64],
    out_af_z: npt.NDArray[np.float64] | None,
) -> None:
    """Analytically project physical edges of an oriented ring into accumulators."""
    if h_hi <= h_lo or coords.shape[0] < 2:
        return
    dx_e = np.diff(coords[:, 0])
    dy_e = np.diff(coords[:, 1])
    lengths = np.hypot(dx_e, dy_e)
    active = is_physical & (lengths > _MIN_SEG_LEN_M) & (edge_weights > 0.0)
    if not np.any(active):
        return

    dx_a = dx_e[active]
    dy_a = dy_e[active]
    ew_a = edge_weights[active]

    proj = np.maximum(
        0.0, dy_a[:, None] * sin_theta[None, :] - dx_a[:, None] * cos_theta[None, :]
    )
    edge_proj_sum = np.sum(proj * ew_a[:, None], axis=0)
    out_af += edge_proj_sum * (h_hi - h_lo)

    if z_bin_edges is not None and out_af_z is not None:
        for k in range(len(z_bin_edges) - 1):
            z0 = float(z_bin_edges[k])
            z1 = float(z_bin_edges[k + 1])
            dz_ov = max(0.0, min(h_hi, z1) - max(h_lo, z0))
            if dz_ov > 0.0:
                out_af_z[k, :] += edge_proj_sum * (dz_ov / (z1 - z0))


def _extract_geoms_and_heights(
    layer: gpd.GeoDataFrame | Sequence[BaseGeometry],
    heights_arg: npt.ArrayLike | None,
    height_col: str,
    crs_arg: CRSInput | None,
    porosity_arg: npt.ArrayLike | None = None,
    porosity_col: str | None = None,
    *,
    layer_name: str,
) -> tuple[list[Polygon], list[float], list[float | None], CRS]:
    """Extract 2D valid Polygons, sanitized heights, optional porosities, and CRS."""
    is_gdf = hasattr(layer, "geometry") and hasattr(layer, "crs")
    if is_gdf:
        gdf: Any = layer
        layer_crs = validate_projected_crs(gdf.crs)
        if crs_arg is not None and not crs_equivalent(
            layer_crs, validate_projected_crs(crs_arg)
        ):
            raise GridAlignmentError(
                f"Caller CRS conflicts with {layer_name} GeoDataFrame CRS."
            )
        raw_geoms = list(gdf.geometry)
        h_vals = (
            np.asarray(heights_arg, dtype=np.float64)
            if heights_arg is not None
            else np.asarray(gdf[height_col], dtype=np.float64)
        )
        if porosity_arg is not None:
            p_vals: npt.NDArray[np.float64] | None = np.asarray(
                porosity_arg, dtype=np.float64
            )
        elif porosity_col is not None:
            p_vals = np.asarray(gdf[porosity_col], dtype=np.float64)
        else:
            p_vals = None
    else:
        layer_crs = validate_projected_crs(crs_arg)
        raw_geoms = list(layer)
        if heights_arg is None:
            raise CanopyAeroError(
                f"{layer_name} heights array is required for raw geometry sequences."
            )
        h_vals = np.asarray(heights_arg, dtype=np.float64)
        p_vals = (
            np.asarray(porosity_arg, dtype=np.float64)
            if porosity_arg is not None
            else None
        )

    if len(raw_geoms) != h_vals.shape[0]:
        raise CanopyAeroError(
            f"{layer_name} geometry count ({len(raw_geoms)}) does not match "
            f"heights length ({h_vals.shape[0]})."
        )
    if p_vals is not None and p_vals.shape[0] != len(raw_geoms):
        raise CanopyAeroError(
            f"{layer_name} porosity length ({p_vals.shape[0]}) does not match "
            f"geometry count ({len(raw_geoms)})."
        )

    # Height datum hygiene on finite heights
    finite_h = np.isfinite(h_vals)
    if np.any(finite_h):
        neg_bad = finite_h & (h_vals < -0.5)
        if np.any(neg_bad):
            frac = float(np.count_nonzero(neg_bad)) / float(np.count_nonzero(finite_h))
            if frac > 0.001:
                raise HeightDatumError(
                    f"{layer_name} has {frac:.3%} features with height < -0.5 m."
                )
        h_vals = np.where(finite_h & (h_vals >= -0.5) & (h_vals < 0.0), 0.0, h_vals)

    if p_vals is not None:
        finite_p = np.isfinite(p_vals)
        if np.any(finite_p & ((p_vals < 0.0) | (p_vals > 1.0))):
            raise CanopyAeroError(f"{layer_name} porosities must lie in [0.0, 1.0].")

    polys: list[Polygon] = []
    heights_out: list[float] = []
    pors_out: list[float | None] = []

    for idx, raw_g in enumerate(raw_geoms):
        hv = float(h_vals[idx])
        if not math.isfinite(hv) or hv < 0.0:
            continue
        pv: float | None = None
        if p_vals is not None:
            raw_pv = float(p_vals[idx])
            pv = raw_pv if math.isfinite(raw_pv) else None
        g2d = shapely.force_2d(raw_g)
        if g2d.is_empty:
            continue
        if not g2d.is_valid:
            g2d = shapely.make_valid(g2d)
        parts = _split_to_polygons(g2d)
        for p in parts:
            polys.append(p)
            heights_out.append(hv)
            pors_out.append(pv)

    return polys, heights_out, pors_out, layer_crs


def _split_to_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Extract strictly areal Polygons (area > 1e-9 m^2)."""
    if geom.is_empty or geom.area <= 1e-9:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > 1e-9]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_split_to_polygons(g))
        return out
    return []


def _bilinear_sample_weight_grid(
    w_arr: npt.NDArray[np.float32],
    w_valid: npt.NDArray[np.bool_],
    xs: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    transform: Affine,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Sample 2D weight_grid bilinearly at map coordinates (xs, ys)."""
    ny, nx = w_arr.shape
    if ny < 2 or nx < 2:
        return np.zeros_like(xs), np.zeros(xs.shape, dtype=bool)
    a, _, c, _, e, f = transform[:6]
    cc = (xs - c) / a - 0.5
    rr = (ys - f) / e - 0.5
    in_b = (rr >= 0.0) & (rr <= ny - 1.0) & (cc >= 0.0) & (cc <= nx - 1.0)
    r0 = np.clip(np.floor(rr).astype(np.int64), 0, ny - 2)
    c0 = np.clip(np.floor(cc).astype(np.int64), 0, nx - 2)
    ok = (
        in_b
        & w_valid[r0, c0]
        & w_valid[r0, c0 + 1]
        & w_valid[r0 + 1, c0]
        & w_valid[r0 + 1, c0 + 1]
    )
    dr = rr - r0
    dc = cc - c0
    vals = (
        (1.0 - dr) * (1.0 - dc) * w_arr[r0, c0]
        + (1.0 - dr) * dc * w_arr[r0, c0 + 1]
        + dr * (1.0 - dc) * w_arr[r0 + 1, c0]
        + dr * dc * w_arr[r0 + 1, c0 + 1]
    )
    return np.where(ok, vals, 0.0), ok


def _sample_piece_weight(
    poly: Polygon,
    w_arr: npt.NDArray[np.float32] | None,
    w_valid: npt.NDArray[np.bool_] | None,
    w_transform: Affine | None,
) -> float:
    """Compute average spatial weight for one planar polygon piece."""
    if w_arr is None or w_valid is None or w_transform is None:
        return 1.0
    dx_w = abs(float(w_transform.a))
    dy_w = abs(float(w_transform.e))
    ny, nx = w_arr.shape
    if poly.area > 4.0 * dx_w * dy_w:
        win = bounds_to_clamped_window(poly.bounds, w_transform, (ny, nx))
        if win is not None:
            r0, c0 = int(win.row_off), int(win.col_off)
            rh, cw = int(win.height), int(win.width)
            sub_tfm = Affine(
                w_transform.a,
                0.0,
                w_transform.c + c0 * w_transform.a,
                0.0,
                w_transform.e,
                w_transform.f + r0 * w_transform.e,
            )
            pmask = np.asarray(
                geometry_mask(
                    [poly], out_shape=(rh, cw), transform=sub_tfm, invert=True
                ),
                dtype=bool,
            )
            sub_v = w_valid[r0 : r0 + rh, c0 : c0 + cw] & pmask
            if np.any(sub_v):
                return float(np.mean(w_arr[r0 : r0 + rh, c0 : c0 + cw][sub_v]))
    rpt = poly.representative_point()
    vals, ok = _bilinear_sample_weight_grid(
        w_arr,
        w_valid,
        np.array([rpt.x], dtype=np.float64),
        np.array([rpt.y], dtype=np.float64),
        w_transform,
    )
    return float(vals[0]) if ok[0] else 0.0


def _edge_weights_for_coords(
    coords: npt.NDArray[np.float64],
    w_arr: npt.NDArray[np.float32] | None,
    w_valid: npt.NDArray[np.bool_] | None,
    w_transform: Affine | None,
) -> npt.NDArray[np.float64]:
    """Compute 1D composite midpoint quadrature weights along directed ring segments."""
    n_edges = coords.shape[0] - 1
    if w_arr is None or w_valid is None or w_transform is None:
        return np.ones(n_edges, dtype=np.float64)
    min_d = min(abs(float(w_transform.a)), abs(float(w_transform.e)))
    out = np.zeros(n_edges, dtype=np.float64)
    for i in range(n_edges):
        x1, y1 = float(coords[i, 0]), float(coords[i, 1])
        x2, y2 = float(coords[i + 1, 0]), float(coords[i + 1, 1])
        elen = math.hypot(x2 - x1, y2 - y1)
        if elen <= _MIN_SEG_LEN_M:
            continue
        n_sub = max(1, int(math.ceil(elen / min_d)))
        ts = (np.arange(n_sub, dtype=np.float64) + 0.5) / float(n_sub)
        xs = x1 + ts * (x2 - x1)
        ys = y1 + ts * (y2 - y1)
        ws, ok = _bilinear_sample_weight_grid(w_arr, w_valid, xs, ys, w_transform)
        out[i] = float(np.mean(np.where(ok, ws, 0.0)))
    return out


def _extract_linestrings(geom: BaseGeometry) -> list[LineString]:
    """Extract LineString segments from Shapely difference/intersection outputs."""
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > _MIN_SEG_LEN_M else []
    if isinstance(geom, MultiLineString):
        return [ls for ls in geom.geoms if ls.length > _MIN_SEG_LEN_M]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def _project_polygon_walls(
    poly: Polygon,
    orig_boundary: BaseGeometry,
    h_lo: float,
    h_hi: float,
    sin_theta: npt.NDArray[np.float64],
    cos_theta: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64] | None,
    out_af: npt.NDArray[np.float64],
    out_af_z: npt.NDArray[np.float64] | None,
    w_arr: npt.NDArray[np.float32] | None,
    w_valid: npt.NDArray[np.bool_] | None,
    w_transform: Affine | None,
) -> None:
    """Project physical exterior and interior walls of one Polygon."""
    poly_ccw = orient(poly, sign=1.0)
    for ring in (poly_ccw.exterior, *poly_ccw.interiors):
        coords = np.asarray(ring.coords, dtype=np.float64)
        if coords.shape[0] < 2:
            continue
        mid_pts = shapely.points(
            0.5 * (coords[:-1, 0] + coords[1:, 0]),
            0.5 * (coords[:-1, 1] + coords[1:, 1]),
        )
        is_phys = np.asarray(
            shapely.distance(mid_pts, orig_boundary) <= _EDGE_TOL_M, dtype=bool
        )
        ew = _edge_weights_for_coords(coords, w_arr, w_valid, w_transform)
        project_oriented_ring_edges(
            coords,
            is_phys,
            ew,
            h_lo,
            h_hi,
            sin_theta,
            cos_theta,
            z_bin_edges,
            out_af,
            out_af_z,
        )


def _project_tree_overhang_walls(
    tree_poly: Polygon,
    orig_tree_boundary: BaseGeometry,
    ht: float,
    bldg_pieces: list[tuple[Polygon, float]],
    bldg_tree: STRtree | None,
    sin_theta: npt.NDArray[np.float64],
    cos_theta: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64] | None,
    out_af: npt.NDArray[np.float64],
    out_af_z: npt.NDArray[np.float64] | None,
    w_arr: npt.NDArray[np.float32] | None,
    w_valid: npt.NDArray[np.bool_] | None,
    w_transform: Affine | None,
) -> None:
    """Project physical tree edges split in 1D against overlapping buildings."""
    poly_ccw = orient(tree_poly, sign=1.0)
    for ring in (poly_ccw.exterior, *poly_ccw.interiors):
        coords = np.asarray(ring.coords, dtype=np.float64)
        if coords.shape[0] < 2:
            continue
        mid_pts = shapely.points(
            0.5 * (coords[:-1, 0] + coords[1:, 0]),
            0.5 * (coords[:-1, 1] + coords[1:, 1]),
        )
        is_phys = np.asarray(
            shapely.distance(mid_pts, orig_tree_boundary) <= _EDGE_TOL_M, dtype=bool
        )
        for i in range(coords.shape[0] - 1):
            if not is_phys[i]:
                continue
            seg = LineString([coords[i, :2], coords[i + 1, :2]])
            if seg.length <= _MIN_SEG_LEN_M:
                continue
            if bldg_tree is None:
                seg_coords = np.asarray(seg.coords, dtype=np.float64)
                ew = _edge_weights_for_coords(seg_coords, w_arr, w_valid, w_transform)
                project_oriented_ring_edges(
                    seg_coords,
                    np.ones(seg_coords.shape[0] - 1, dtype=bool),
                    ew,
                    0.0,
                    ht,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    out_af,
                    out_af_z,
                )
                continue

            rem_seg: BaseGeometry = seg
            hits = bldg_tree.query(seg, predicate="intersects")
            for b_idx in hits:
                b_poly, hb = bldg_pieces[int(b_idx)]
                inter_seg = seg.intersection(b_poly)
                for ls in _extract_linestrings(inter_seg):
                    if ht > hb:
                        ls_coords = np.asarray(ls.coords, dtype=np.float64)
                        ew = _edge_weights_for_coords(
                            ls_coords, w_arr, w_valid, w_transform
                        )
                        project_oriented_ring_edges(
                            ls_coords,
                            np.ones(ls_coords.shape[0] - 1, dtype=bool),
                            ew,
                            hb,
                            ht,
                            sin_theta,
                            cos_theta,
                            z_bin_edges,
                            out_af,
                            out_af_z,
                        )
                rem_seg = rem_seg.difference(b_poly)
            for ls_out in _extract_linestrings(rem_seg):
                ls_coords = np.asarray(ls_out.coords, dtype=np.float64)
                ew = _edge_weights_for_coords(ls_coords, w_arr, w_valid, w_transform)
                project_oriented_ring_edges(
                    ls_coords,
                    np.ones(ls_coords.shape[0] - 1, dtype=bool),
                    ew,
                    0.0,
                    ht,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    out_af,
                    out_af_z,
                )


def compute_vector_normals_for_zones(
    buildings: gpd.GeoDataFrame | Sequence[BaseGeometry],
    *,
    azimuths_deg: npt.NDArray[np.float64],
    trees: gpd.GeoDataFrame | Sequence[BaseGeometry] | None = None,
    bldg_heights: npt.ArrayLike | None = None,
    tree_heights: npt.ArrayLike | None = None,
    tree_porosities: npt.ArrayLike | None = None,
    height_col_bldg: str = "height_m",
    height_col_tree: str = "height_m",
    porosity_col_tree: str | None = None,
    zones: (
        gpd.GeoDataFrame
        | Sequence[BaseGeometry]
        | Mapping[RegionID, BaseGeometry]
        | None
    ) = None,
    crs: CRSInput | None = None,
    zones_crs: CRSInput | None = None,
    weight_grid: WeightGridInput | None = None,
    overlap_policy: OverlapPolicy = "building_precedence",
    min_element_height: float = 2.0,
    hmax_clip_quantile: float | None = None,
    z_bin_edges: npt.NDArray[np.float64] | None = None,
) -> VectorMorphometryBundle:
    """Compute exact 0.00%-staircasing analytical morphometrics for 2.5D vectors."""
    b_polys, b_hs, _, target_crs = _extract_geoms_and_heights(
        buildings, bldg_heights, height_col_bldg, crs, layer_name="buildings"
    )
    t_polys: list[Polygon] = []
    t_hs: list[float] = []
    t_pors: list[float | None] = []
    if trees is not None:
        t_polys, t_hs, t_pors, t_crs = _extract_geoms_and_heights(
            trees,
            tree_heights,
            height_col_tree,
            crs,
            porosity_arg=tree_porosities,
            porosity_col=porosity_col_tree,
            layer_name="trees",
        )
        if not crs_equivalent(target_crs, t_crs):
            raise GridAlignmentError("Trees CRS does not match buildings CRS.")

    # Optional weight_grid loading
    w_arr: npt.NDArray[np.float32] | None = None
    w_valid: npt.NDArray[np.bool_] | None = None
    w_transform: Affine | None = None
    w_bounds: tuple[float, float, float, float] | None = None

    if weight_grid is not None:
        w_src, w_tfm, w_crs_in, w_nd = normalize_weight_grid(
            weight_grid, crs=target_crs
        )
        with normalize_raster_input(
            w_src, name="weight_grid", transform=w_tfm, crs=w_crs_in, nodata=w_nd
        ) as wh:
            if wh is not None:
                if not crs_equivalent(target_crs, wh.crs):
                    raise GridAlignmentError(
                        "weight_grid CRS does not match vector layer CRS."
                    )
                w_transform = wh.transform
                w_bounds = wh.bounds
                if wh.is_in_memory:
                    assert wh.array is not None
                    raw_w = wh.array
                else:
                    assert wh.reader is not None
                    raw_w = wh.reader.read(wh.band)
                w_arr, w_valid = build_valid_mask(raw_w, wh.nodata)
                if wh.transform.e > 0.0:
                    w_arr = np.ascontiguousarray(w_arr[::-1, :])
                    w_valid = np.ascontiguousarray(w_valid[::-1, :])
                    w_transform = Affine(
                        wh.transform.a,
                        0.0,
                        wh.transform.c,
                        0.0,
                        -wh.transform.e,
                        wh.transform.f + wh.shape[0] * wh.transform.e,
                    )
                if np.any(w_valid) and np.any(w_arr[w_valid] < 0.0):
                    raise CanopyAeroError(
                        "weight_grid contains negative valid weights."
                    )

    # Resolve evaluation zones
    if zones is None:
        all_geoms = b_polys + t_polys
        if all_geoms:
            minx = min(g.bounds[0] for g in all_geoms)
            miny = min(g.bounds[1] for g in all_geoms)
            maxx = max(g.bounds[2] for g in all_geoms)
            maxy = max(g.bounds[3] for g in all_geoms)
            dom_bounds = (minx, miny, maxx, maxy)
        elif w_bounds is not None:
            dom_bounds = w_bounds
        else:
            raise CanopyAeroError(
                "Cannot synthesize whole-domain zone: no geometries or weight_grid."
            )
        norm_zones = normalize_vector_zones(None, target_crs, raster_bounds=dom_bounds)
    else:
        norm_zones = normalize_vector_zones(zones, target_crs, zones_crs=zones_crs)

    # Filter active elements >= min_element_height
    b_active = [
        (p, h, p.boundary)
        for p, h in zip(b_polys, b_hs, strict=True)
        if h >= min_element_height
    ]
    t_active = [
        (p, h, por, p.boundary)
        for p, h, por in zip(t_polys, t_hs, t_pors, strict=True)
        if h >= min_element_height
    ]
    b_tree_global = STRtree([b[0] for b in b_active]) if b_active else None
    t_tree_global = STRtree([t[0] for t in t_active]) if t_active else None

    n_regions = len(norm_zones.region_ids)
    n_az = int(azimuths_deg.shape[0])
    n_z = int(z_bin_edges.shape[0]) - 1 if z_bin_edges is not None else 0

    th_rad = np.deg2rad(azimuths_deg)
    sin_theta = np.sin(th_rad)
    cos_theta = np.cos(th_rad)

    lf_bldg = np.zeros((n_regions, n_az), dtype=np.float64)
    lf_veg = np.zeros((n_regions, n_az), dtype=np.float64)
    lf_z_bldg = (
        np.zeros((n_regions, n_z, n_az), dtype=np.float64)
        if z_bin_edges is not None
        else None
    )
    lf_z_veg = (
        np.zeros((n_regions, n_z, n_az), dtype=np.float64)
        if z_bin_edges is not None
        else None
    )
    has_any_por = any(p is not None for p in t_pors)
    porosity_eff_arr = (
        np.full(n_regions, np.nan, dtype=np.float64) if has_any_por else None
    )
    moments_list: list[HeightMoments] = []

    for r_idx, (rid, z_geom) in enumerate(
        zip(norm_zones.region_ids, norm_zones.geometries, strict=True)
    ):
        # Compute zone denominator W_zone and nodata_fraction
        if w_arr is not None and w_valid is not None and w_transform is not None:
            ny_w, nx_w = w_arr.shape
            win = bounds_to_clamped_window(z_geom.bounds, w_transform, (ny_w, nx_w))
            if win is None:
                w_zone = 0.0
                nodata_frac = 1.0
            else:
                r0, c0 = int(win.row_off), int(win.col_off)
                rh, cw = int(win.height), int(win.width)
                sub_tfm = Affine(
                    w_transform.a,
                    0.0,
                    w_transform.c + c0 * w_transform.a,
                    0.0,
                    w_transform.e,
                    w_transform.f + r0 * w_transform.e,
                )
                zmask = np.asarray(
                    geometry_mask(
                        [z_geom], out_shape=(rh, cw), transform=sub_tfm, invert=True
                    ),
                    dtype=bool,
                )
                n_zpx = int(np.count_nonzero(zmask))
                valid_z = zmask & w_valid[r0 : r0 + rh, c0 : c0 + cw]
                n_vpx = int(np.count_nonzero(valid_z))
                nodata_frac = float(n_zpx - n_vpx) / float(n_zpx) if n_zpx > 0 else 1.0
                pix_area = abs(float(w_transform.a)) * abs(float(w_transform.e))
                w_zone = (
                    float(np.sum(w_arr[r0 : r0 + rh, c0 : c0 + cw][valid_z])) * pix_area
                )
        else:
            w_zone = float(z_geom.area)
            nodata_frac = 0.0

        # Clip buildings and trees to z_geom while retaining original boundary
        b_clipped: list[tuple[Polygon, float, BaseGeometry]] = []
        if b_tree_global is not None:
            for bi in b_tree_global.query(z_geom, predicate="intersects"):
                bp, bh, b_orig_bnd = b_active[int(bi)]
                inter = bp.intersection(z_geom)
                for part in _split_to_polygons(inter):
                    b_clipped.append((part, bh, b_orig_bnd))

        t_clipped: list[tuple[Polygon, float, float | None, BaseGeometry]] = []
        if t_tree_global is not None:
            for ti in t_tree_global.query(z_geom, predicate="intersects"):
                tp, th, tpor, t_orig_bnd = t_active[int(ti)]
                inter = tp.intersection(z_geom)
                for part in _split_to_polygons(inter):
                    t_clipped.append((part, th, tpor, t_orig_bnd))

        b_pieces, v_pieces, env_pieces, raw_ov_area = resolve_vector_overlap_for_zone(
            [(p, h) for p, h, _ in b_clipped],
            [(p, h, por) for p, h, por, _ in t_clipped],
            overlap_policy=overlap_policy,
            zone_area=float(z_geom.area),
            region_id=rid,
        )

        # Accumulate height moments and plan fractions via RegionAccumulator
        reg_acc = RegionAccumulator(region_id=rid)
        if w_zone > 0.0:
            reg_acc.w_dom_sum = w_zone
            reg_acc.w_area_sum = w_zone
            reg_acc.valid_pixels = 1
            reg_acc.nodata_pixels = 0

            for pc in b_pieces:
                pw = _sample_piece_weight(pc.geometry, w_arr, w_valid, w_transform)
                wa = pw * float(pc.geometry.area)
                reg_acc.w_bldg_sum += wa
                reg_acc.h_bldg_wsum += wa * pc.height_top

            for pc in v_pieces:
                pw = _sample_piece_weight(pc.geometry, w_arr, w_valid, w_transform)
                reg_acc.w_veg_plan_sum += pw * float(pc.geometry.area)

            # Raw vegetation mean over all clipped raw vegetation polygons
            for tp, th, _tpor, _ in t_clipped:
                pw = _sample_piece_weight(tp, w_arr, w_valid, w_transform)
                wa = pw * float(tp.area)
                reg_acc.w_veg_all_sum += wa
                reg_acc.h_veg_wsum += wa * th

            if porosity_eff_arr is not None:
                p_num = 0.0
                p_den = 0.0
                for pc in v_pieces:
                    if pc.porosity is not None:
                        pw = _sample_piece_weight(
                            pc.geometry, w_arr, w_valid, w_transform
                        )
                        wa = pw * float(pc.geometry.area)
                        p_num += wa * pc.porosity
                        p_den += wa
                if p_den > 0.0:
                    porosity_eff_arr[r_idx] = p_num / p_den

            if raw_ov_area > 0.0:
                reg_acc.w_overlap_sum = raw_ov_area

            if env_pieces:
                eh = np.array([pc.height_top for pc in env_pieces], dtype=np.float64)
                ew = np.array(
                    [
                        _sample_piece_weight(pc.geometry, w_arr, w_valid, w_transform)
                        * float(pc.geometry.area)
                        for pc in env_pieces
                    ],
                    dtype=np.float64,
                )
                reg_acc.update_weighted_batch(eh, ew)

        hm = reg_acc.finalize(hmax_clip_quantile=hmax_clip_quantile)
        moments_list.append(
            HeightMoments(
                region_id=hm.region_id,
                h_mean=hm.h_mean,
                h_bldg_mean=hm.h_bldg_mean,
                h_veg_mean=hm.h_veg_mean,
                h_std=hm.h_std,
                h_aw=hm.h_aw,
                h_max=hm.h_max,
                h_max_raw=hm.h_max_raw,
                h_p995=hm.h_p995,
                lambda_p=hm.lambda_p,
                lambda_p_bldg=hm.lambda_p_bldg,
                lambda_p_veg=hm.lambda_p_veg,
                overlap_fraction=hm.overlap_fraction,
                nodata_fraction=nodata_frac,
                zero_element_flag=hm.zero_element_flag,
            )
        )

        if w_zone <= 0.0:
            lf_bldg[r_idx, :] = np.nan
            lf_veg[r_idx, :] = np.nan
            if lf_z_bldg is not None and lf_z_veg is not None:
                lf_z_bldg[r_idx, :, :] = np.nan
                lf_z_veg[r_idx, :, :] = np.nan
            continue

        af_b = np.zeros(n_az, dtype=np.float64)
        af_v = np.zeros(n_az, dtype=np.float64)
        af_zb = (
            np.zeros((n_z, n_az), dtype=np.float64) if z_bin_edges is not None else None
        )
        af_zv = (
            np.zeros((n_z, n_az), dtype=np.float64) if z_bin_edges is not None else None
        )

        if overlap_policy == "max_height":
            for pc in b_pieces:
                _project_polygon_walls(
                    pc.geometry,
                    pc.geometry.boundary,
                    0.0,
                    pc.height_top,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    af_b,
                    af_zb,
                    w_arr,
                    w_valid,
                    w_transform,
                )
            for pc in v_pieces:
                _project_polygon_walls(
                    pc.geometry,
                    pc.geometry.boundary,
                    0.0,
                    pc.height_top,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    af_v,
                    af_zv,
                    w_arr,
                    w_valid,
                    w_transform,
                )
        else:
            # building_precedence (or strict_error verified clean)
            # Project original physical building walls (excluding artificial zone cuts)
            for bp, bh, b_orig_bnd in b_clipped:
                _project_polygon_walls(
                    bp,
                    b_orig_bnd,
                    0.0,
                    bh,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    af_b,
                    af_zb,
                    w_arr,
                    w_valid,
                    w_transform,
                )
            # Project physical tree walls split in 1D against disjoint buildings
            b_disjoint_pairs = [(pc.geometry, pc.height_top) for pc in b_pieces]
            b_disjoint_tree = (
                STRtree([p[0] for p in b_disjoint_pairs]) if b_disjoint_pairs else None
            )
            for tp, th, _, t_orig_bnd in t_clipped:
                _project_tree_overhang_walls(
                    tp,
                    t_orig_bnd,
                    th,
                    b_disjoint_pairs,
                    b_disjoint_tree,
                    sin_theta,
                    cos_theta,
                    z_bin_edges,
                    af_v,
                    af_zv,
                    w_arr,
                    w_valid,
                    w_transform,
                )

        lf_bldg[r_idx, :] = af_b / w_zone
        lf_veg[r_idx, :] = af_v / w_zone
        if lf_z_bldg is not None and af_zb is not None:
            lf_z_bldg[r_idx, :, :] = af_zb / w_zone
        if lf_z_veg is not None and af_zv is not None:
            lf_z_veg[r_idx, :, :] = af_zv / w_zone

    lf_tot = lf_bldg + lf_veg
    lf_z_tot = (
        lf_z_bldg + lf_z_veg if lf_z_bldg is not None and lf_z_veg is not None else None
    )
    geom_wkb = tuple(bytes(g.wkb) for g in norm_zones.geometries)
    crs_wkt = target_crs.to_wkt(version=WktVersion.WKT2_2019)

    return VectorMorphometryBundle(
        region_ids=norm_zones.region_ids,
        geometry_wkb=geom_wkb,
        crs_wkt=crs_wkt,
        moments=tuple(moments_list),
        lambda_f=lf_tot,
        lambda_f_bldg=lf_bldg,
        lambda_f_veg=lf_veg,
        lambda_f_z=lf_z_tot,
        lambda_f_z_bldg=lf_z_bldg,
        lambda_f_z_veg=lf_z_veg,
        porosity_eff=porosity_eff_arr,
    )
