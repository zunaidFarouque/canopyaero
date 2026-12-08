"""Pixel-wise and 2.5D vector building-canopy overlap resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from canopyaero.io_validate.exceptions import CanopyAeroError, OverlapConflictError
from canopyaero.io_validate.inputs import RegionID

OverlapPolicy: TypeAlias = Literal["building_precedence", "max_height", "strict_error"]

_AREAL_TOL_M2: float = 1e-9


@dataclass(frozen=True)
class OverlapArrays:
    """Resolved float32 surface slabs and disjoint plan-ownership masks for one tile."""

    h_bldg_top: npt.NDArray[np.float32]
    h_veg_base: npt.NDArray[np.float32]
    h_veg_top: npt.NDArray[np.float32]
    h_envelope: npt.NDArray[np.float32]
    bldg_plan_mask: npt.NDArray[np.bool_]
    veg_plan_mask: npt.NDArray[np.bool_]
    veg_raw_mask: npt.NDArray[np.bool_]
    overlap_mask: npt.NDArray[np.bool_]
    has_overhang: bool


@dataclass(frozen=True)
class VectorPlanPiece:
    """Disjoint resolved 2D polygon piece with vertical span and optional porosity."""

    geometry: Polygon
    height_top: float
    height_base: float
    element_type: Literal["bldg", "veg"]
    porosity: float | None = None


def resolve_raster_overlap(
    dsm: npt.NDArray[np.float32],
    cdsm: npt.NDArray[np.float32] | None,
    valid_mask: npt.NDArray[np.bool_],
    mask: npt.NDArray[np.bool_],
    row_slice: slice,
    col_slice: slice,
    *,
    overlap_policy: OverlapPolicy = "building_precedence",
    min_element_height: float = 2.0,
    region_id: RegionID = 0,
) -> OverlapArrays:
    """Resolve building and vegetation surfaces on a validated north-up tile."""
    if overlap_policy not in ("building_precedence", "max_height", "strict_error"):
        raise CanopyAeroError(f"Invalid overlap_policy {overlap_policy!r}.")
    if min_element_height <= 0.0:
        raise CanopyAeroError(
            f"min_element_height must be > 0.0; got {min_element_height}."
        )

    bldg_raw_mask = valid_mask & np.isfinite(dsm) & (dsm >= min_element_height)
    h_b_raw = np.where(bldg_raw_mask, dsm, np.float32(0.0)).astype(
        np.float32, copy=False
    )

    if cdsm is not None:
        veg_raw_mask = valid_mask & np.isfinite(cdsm) & (cdsm >= min_element_height)
        h_v_raw = np.where(veg_raw_mask, cdsm, np.float32(0.0)).astype(
            np.float32, copy=False
        )
    else:
        veg_raw_mask = np.zeros_like(bldg_raw_mask, dtype=np.bool_)
        h_v_raw = np.zeros_like(h_b_raw, dtype=np.float32)

    overlap_mask = bldg_raw_mask & veg_raw_mask

    if overlap_policy == "strict_error":
        core_mask = mask[row_slice, col_slice]
        overlap_core = overlap_mask[row_slice, col_slice] & core_mask
        if np.any(overlap_core):
            n_active = int(np.sum(core_mask))
            ov_frac = float(np.sum(overlap_core)) / float(max(n_active, 1))
            raise OverlapConflictError(
                f"Building-canopy overlap detected in region {region_id!r} "
                f"(tile overlap_fraction={ov_frac:.6f}); "
                "select 'building_precedence' or 'max_height'."
            )
        policy_eff: OverlapPolicy = "building_precedence"
    else:
        policy_eff = overlap_policy

    if policy_eff == "building_precedence":
        bldg_plan_mask = bldg_raw_mask
        veg_plan_mask = veg_raw_mask & (~bldg_raw_mask)
        h_bldg_top = h_b_raw
        overhang_mask = overlap_mask & (h_v_raw > h_b_raw)
        veg_active_slab = veg_plan_mask | overhang_mask
        h_veg_top = np.where(veg_active_slab, h_v_raw, np.float32(0.0)).astype(
            np.float32
        )
        h_veg_base = np.where(overhang_mask, h_b_raw, np.float32(0.0)).astype(
            np.float32
        )
        has_overhang = bool(np.any(overhang_mask))
    else:
        bldg_wins = h_b_raw >= h_v_raw
        bldg_plan_mask = bldg_raw_mask & bldg_wins
        veg_plan_mask = veg_raw_mask & (~bldg_wins)
        h_bldg_top = np.where(bldg_plan_mask, h_b_raw, np.float32(0.0)).astype(
            np.float32
        )
        h_veg_top = np.where(veg_plan_mask, h_v_raw, np.float32(0.0)).astype(np.float32)
        h_veg_base = np.zeros_like(h_b_raw, dtype=np.float32)
        has_overhang = False

    h_envelope = np.maximum(h_bldg_top, h_veg_top)
    return OverlapArrays(
        h_bldg_top=h_bldg_top,
        h_veg_base=h_veg_base,
        h_veg_top=h_veg_top,
        h_envelope=h_envelope,
        bldg_plan_mask=bldg_plan_mask,
        veg_plan_mask=veg_plan_mask,
        veg_raw_mask=veg_raw_mask,
        overlap_mask=overlap_mask,
        has_overhang=has_overhang,
    )


def _extract_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Extract strictly areal Polygon components (area > 1e-9 m^2)."""
    if geom.is_empty or geom.area <= _AREAL_TOL_M2:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if p.area > _AREAL_TOL_M2]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _make_layer_disjoint(
    items: list[tuple[Polygon, float, float | None]],
) -> list[tuple[Polygon, float, float | None]]:
    """Make polygons within one layer planar-disjoint ordered by descending height."""
    if len(items) <= 1:
        return [it for it in items if it[0].area > _AREAL_TOL_M2]

    sorted_items = sorted(items, key=lambda x: x[1], reverse=True)
    accepted: list[tuple[Polygon, float, float | None]] = []
    accepted_polys: list[Polygon] = []

    for poly, h, por in sorted_items:
        if poly.area <= _AREAL_TOL_M2:
            continue
        if not accepted_polys:
            accepted.append((poly, h, por))
            accepted_polys.append(poly)
            continue
        tree = STRtree(accepted_polys)
        hit_idxs = tree.query(poly, predicate="intersects")
        rem: BaseGeometry = poly
        for idx in hit_idxs:
            rem = rem.difference(accepted_polys[int(idx)])
            if rem.is_empty or rem.area <= _AREAL_TOL_M2:
                break
        for part in _extract_polygons(rem):
            accepted.append((part, h, por))
            accepted_polys.append(part)
    return accepted


def resolve_vector_overlap_for_zone(
    bldg_geoms: list[tuple[Polygon, float]],
    tree_geoms: list[tuple[Polygon, float, float | None]],
    *,
    overlap_policy: OverlapPolicy = "building_precedence",
    zone_area: float,
    region_id: RegionID = 0,
) -> tuple[
    list[VectorPlanPiece],
    list[VectorPlanPiece],
    list[VectorPlanPiece],
    float,
]:
    """Resolve clipped 2.5D building and tree polygons inside one evaluation zone."""
    if overlap_policy not in ("building_precedence", "max_height", "strict_error"):
        raise CanopyAeroError(f"Invalid overlap_policy {overlap_policy!r}.")

    disjoint_b = _make_layer_disjoint([(p, h, None) for p, h in bldg_geoms])
    disjoint_t = _make_layer_disjoint(tree_geoms)

    b_polys = [p for p, _, _ in disjoint_b]
    b_tree = STRtree(b_polys) if b_polys else None

    raw_overlap_area = 0.0
    if b_tree is not None and disjoint_t:
        for t_poly, _, _ in disjoint_t:
            for idx in b_tree.query(t_poly, predicate="intersects"):
                inter = t_poly.intersection(b_polys[int(idx)])
                if inter.area > _AREAL_TOL_M2:
                    raw_overlap_area += float(inter.area)

    if overlap_policy == "strict_error":
        if raw_overlap_area > _AREAL_TOL_M2:
            ov_frac = raw_overlap_area / float(max(zone_area, 1e-12))
            raise OverlapConflictError(
                f"Building-canopy overlap detected in region {region_id!r} "
                f"(overlap_fraction={ov_frac:.6f}); "
                "select 'building_precedence' or 'max_height'."
            )
        policy_eff: OverlapPolicy = "building_precedence"
    else:
        policy_eff = overlap_policy

    bldg_pieces: list[VectorPlanPiece] = []
    veg_pieces: list[VectorPlanPiece] = []
    env_pieces: list[VectorPlanPiece] = []

    if policy_eff == "building_precedence":
        for p, h, _ in disjoint_b:
            bldg_pieces.append(
                VectorPlanPiece(
                    geometry=p, height_top=h, height_base=0.0, element_type="bldg"
                )
            )
        # Trees own T_j \ U B_k for plan area; envelope partitions B_i and T_j
        for t_poly, ht, por in disjoint_t:
            rem: BaseGeometry = t_poly
            if b_tree is not None:
                for idx in b_tree.query(t_poly, predicate="intersects"):
                    rem = rem.difference(b_polys[int(idx)])
                    if rem.is_empty or rem.area <= _AREAL_TOL_M2:
                        break
            for part in _extract_polygons(rem):
                veg_pieces.append(
                    VectorPlanPiece(
                        geometry=part,
                        height_top=ht,
                        height_base=0.0,
                        element_type="veg",
                        porosity=por,
                    )
                )
                env_pieces.append(
                    VectorPlanPiece(
                        geometry=part,
                        height_top=ht,
                        height_base=0.0,
                        element_type="veg",
                        porosity=por,
                    )
                )
        # Envelope for buildings: max(hb, ht) on overlaps, hb on pure building
        t_polys = [p for p, _, _ in disjoint_t]
        t_tree = STRtree(t_polys) if t_polys else None
        for b_poly, hb, _ in disjoint_b:
            rem_b: BaseGeometry = b_poly
            if t_tree is not None:
                for idx in t_tree.query(b_poly, predicate="intersects"):
                    t_poly, ht, por = disjoint_t[int(idx)]
                    inter = b_poly.intersection(t_poly)
                    if inter.area > _AREAL_TOL_M2:
                        rem_b = rem_b.difference(t_poly)
                        for part in _extract_polygons(inter):
                            env_pieces.append(
                                VectorPlanPiece(
                                    geometry=part,
                                    height_top=max(hb, ht),
                                    height_base=0.0,
                                    element_type="veg" if ht > hb else "bldg",
                                    porosity=por if ht > hb else None,
                                )
                            )
            for part in _extract_polygons(rem_b):
                env_pieces.append(
                    VectorPlanPiece(
                        geometry=part,
                        height_top=hb,
                        height_base=0.0,
                        element_type="bldg",
                    )
                )
    else:  # max_height
        t_polys = [p for p, _, _ in disjoint_t]
        t_tree = STRtree(t_polys) if t_polys else None
        for b_poly, hb, _ in disjoint_b:
            rem_b2: BaseGeometry = b_poly
            if t_tree is not None:
                for idx in t_tree.query(b_poly, predicate="intersects"):
                    t_poly, ht, _ = disjoint_t[int(idx)]
                    if ht > hb:
                        rem_b2 = rem_b2.difference(t_poly)
            for part in _extract_polygons(rem_b2):
                pc = VectorPlanPiece(
                    geometry=part, height_top=hb, height_base=0.0, element_type="bldg"
                )
                bldg_pieces.append(pc)
                env_pieces.append(pc)

        for t_poly, ht, por in disjoint_t:
            rem_t2: BaseGeometry = t_poly
            if b_tree is not None:
                for idx in b_tree.query(t_poly, predicate="intersects"):
                    b_poly, hb, _ = disjoint_b[int(idx)]
                    if hb >= ht:
                        rem_t2 = rem_t2.difference(b_poly)
            for part in _extract_polygons(rem_t2):
                pc = VectorPlanPiece(
                    geometry=part,
                    height_top=ht,
                    height_base=0.0,
                    element_type="veg",
                    porosity=por,
                )
                veg_pieces.append(pc)
                env_pieces.append(pc)

    return bldg_pieces, veg_pieces, env_pieces, raw_overlap_area
