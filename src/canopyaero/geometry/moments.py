"""Out-of-core streaming regional height moments and quantile sketches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from canopyaero.geometry.overlap import OverlapArrays
from canopyaero.io_validate.inputs import RegionID


@dataclass(frozen=True)
class HeightMoments:
    """Finalized immutable regional height moments, plan fractions, and QA ratios."""

    region_id: RegionID
    h_mean: float
    h_bldg_mean: float
    h_veg_mean: float
    h_std: float
    h_aw: float
    h_max: float
    h_max_raw: float
    h_p995: float
    lambda_p: float
    lambda_p_bldg: float
    lambda_p_veg: float
    overlap_fraction: float
    nodata_fraction: float
    zero_element_flag: bool


class StreamingQuantileHistogram:
    """Memory-bounded weighted streaming quantile sketch (~40 KB per region)."""

    def __init__(self, bin_width: float = 0.1, max_binned_h: float = 500.0) -> None:
        self.bin_width: float = bin_width
        self.max_binned_h: float = max_binned_h
        self.nbins: int = int(round(max_binned_h / bin_width))
        self.bin_weights: npt.NDArray[np.float64] = np.zeros(
            self.nbins, dtype=np.float64
        )
        self.tail_heights: list[float] = []
        self.tail_weights: list[float] = []
        self.total_weight: float = 0.0
        self.h_min_raw: float = float("inf")
        self.h_max_raw: float = 0.0

    def update(
        self,
        heights: npt.NDArray[np.floating[Any]],
        weights: npt.NDArray[np.floating[Any]] | None = None,
    ) -> None:
        """Ingest a 1D batch of active element heights and non-negative weights."""
        h_arr = np.asarray(heights, dtype=np.float64).ravel()
        if h_arr.size == 0:
            return
        w_arr = (
            np.ones_like(h_arr, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).ravel()
        )
        valid = np.isfinite(h_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
        if not np.any(valid):
            return
        h_v = np.maximum(h_arr[valid], 0.0)
        w_v = w_arr[valid]

        self.total_weight += float(np.sum(w_v))
        self.h_min_raw = min(self.h_min_raw, float(np.min(h_v)))
        self.h_max_raw = max(self.h_max_raw, float(np.max(h_v)))

        in_bins = h_v < self.max_binned_h
        if np.any(in_bins):
            idx = np.clip(
                np.floor(h_v[in_bins] / self.bin_width).astype(np.int64),
                0,
                self.nbins - 1,
            )
            self.bin_weights += np.bincount(
                idx, weights=w_v[in_bins], minlength=self.nbins
            )
        if not np.all(in_bins):
            tail_mask = ~in_bins
            self.tail_heights.extend(h_v[tail_mask].tolist())
            self.tail_weights.extend(w_v[tail_mask].tolist())

    def merge(self, other: StreamingQuantileHistogram) -> None:
        """Merge another compatible histogram sketch in-place."""
        if other.total_weight <= 0.0:
            return
        self.bin_weights += other.bin_weights
        self.tail_heights.extend(other.tail_heights)
        self.tail_weights.extend(other.tail_weights)
        self.total_weight += other.total_weight
        self.h_min_raw = min(self.h_min_raw, other.h_min_raw)
        self.h_max_raw = max(self.h_max_raw, other.h_max_raw)

    def quantile(self, q: float) -> float:
        """Extract linearly interpolated weighted quantile at ``q`` in [0.0, 1.0]."""
        if self.total_weight <= 0.0:
            return 0.0
        if q <= 0.0:
            return self.h_min_raw
        if q >= 1.0:
            return self.h_max_raw

        csum = np.cumsum(self.bin_weights)
        target = q * self.total_weight
        if target <= float(csum[-1]):
            b = int(np.searchsorted(csum, target, side="left"))
            prev_c = float(csum[b - 1]) if b > 0 else 0.0
            bw = float(self.bin_weights[b])
            frac = (target - prev_c) / bw if bw > 0.0 else 0.0
            hq = (b + frac) * self.bin_width
        else:
            rem = target - float(csum[-1])
            th = np.asarray(self.tail_heights, dtype=np.float64)
            tw = np.asarray(self.tail_weights, dtype=np.float64)
            order = np.argsort(th)
            t_csum = np.cumsum(tw[order])
            ti = min(int(np.searchsorted(t_csum, rem, side="left")), len(th) - 1)
            hq = float(th[order[ti]])
        return min(max(hq, self.h_min_raw), self.h_max_raw)


@dataclass
class RegionAccumulator:
    """Out-of-core weighted parallel Welford/Chan accumulator for one region."""

    region_id: RegionID
    w_dom_sum: float = 0.0
    w_area_sum: float = 0.0
    valid_pixels: int = 0
    nodata_pixels: int = 0

    w_bldg_sum: float = 0.0
    w_veg_plan_sum: float = 0.0
    w_veg_all_sum: float = 0.0
    w_overlap_sum: float = 0.0
    w_elem_sum: float = 0.0

    h_mean_acc: float = 0.0
    h_m2_acc: float = 0.0
    h_bldg_wsum: float = 0.0
    h_veg_wsum: float = 0.0
    h_max_raw: float = 0.0

    quantile_sketch: StreamingQuantileHistogram = field(
        default_factory=StreamingQuantileHistogram
    )

    def update_tile(
        self,
        overlap: OverlapArrays,
        dsm_raw: npt.NDArray[np.float32],
        cdsm_raw: npt.NDArray[np.float32] | None,
        weights: npt.NDArray[np.float32] | None,
        zone_mask: npt.NDArray[np.bool_],
        valid_mask: npt.NDArray[np.bool_],
        row_slice: slice,
        col_slice: slice,
        dx: float,
        dy: float,
        min_element_height: float = 2.0,
    ) -> None:
        """Ingest core pixels from one TileWindow via weighted parallel Chan merge."""
        _ = dsm_raw
        z_core = zone_mask[row_slice, col_slice]
        v_core = valid_mask[row_slice, col_slice]
        active = z_core & v_core
        n_zone = int(np.count_nonzero(z_core))
        n_valid = int(np.count_nonzero(active))
        self.valid_pixels += n_valid
        self.nodata_pixels += n_zone - n_valid
        if n_valid == 0:
            return

        w_core = (
            np.ones(z_core.shape, dtype=np.float64)
            if weights is None
            else weights[row_slice, col_slice].astype(np.float64)
        )
        w_active = w_core[active]
        w_dom_b = float(np.sum(w_active))
        self.w_dom_sum += w_dom_b
        self.w_area_sum += w_dom_b * (dx * dy)

        b_mask = overlap.bldg_plan_mask[row_slice, col_slice] & active
        vp_mask = overlap.veg_plan_mask[row_slice, col_slice] & active
        ov_mask = overlap.overlap_mask[row_slice, col_slice] & active
        vr_mask = overlap.veg_raw_mask[row_slice, col_slice] & active

        if np.any(b_mask):
            wb = w_core[b_mask]
            hb = overlap.h_bldg_top[row_slice, col_slice][b_mask].astype(np.float64)
            self.w_bldg_sum += float(np.sum(wb))
            self.h_bldg_wsum += float(np.sum(wb * hb))
        if np.any(vp_mask):
            self.w_veg_plan_sum += float(np.sum(w_core[vp_mask]))
        if np.any(ov_mask):
            self.w_overlap_sum += float(np.sum(w_core[ov_mask]))
        if np.any(vr_mask) and cdsm_raw is not None:
            wv_all = w_core[vr_mask]
            hv_raw = cdsm_raw[row_slice, col_slice][vr_mask].astype(np.float64)
            self.w_veg_all_sum += float(np.sum(wv_all))
            self.h_veg_wsum += float(np.sum(wv_all * hv_raw))

        h_env_core = overlap.h_envelope[row_slice, col_slice]
        elem_mask = active & (h_env_core >= min_element_height)
        if np.any(elem_mask):
            self.update_weighted_batch(
                h_env_core[elem_mask].astype(np.float64),
                w_core[elem_mask],
            )

    def update_weighted_batch(
        self,
        heights: npt.NDArray[np.float64],
        weights: npt.NDArray[np.float64],
    ) -> None:
        """Merge a 1D batch of (height, weight) samples into Welford/Chan state."""
        h_arr = np.asarray(heights, dtype=np.float64).ravel()
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        valid = np.isfinite(h_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
        if not np.any(valid):
            return
        h_elem = h_arr[valid]
        w_elem = w_arr[valid]

        w_b = float(np.sum(w_elem))
        if w_b <= 0.0:
            return
        mean_b = float(np.sum(w_elem * h_elem) / w_b)
        m2_b = float(np.sum(w_elem * (h_elem - mean_b) ** 2))
        hmax_b = float(np.max(h_elem))

        if self.w_elem_sum == 0.0:
            self.w_elem_sum = w_b
            self.h_mean_acc = mean_b
            self.h_m2_acc = m2_b
            self.h_max_raw = hmax_b
        else:
            w_new = self.w_elem_sum + w_b
            delta = mean_b - self.h_mean_acc
            self.h_mean_acc = self.h_mean_acc + delta * (w_b / w_new)
            self.h_m2_acc = (
                self.h_m2_acc + m2_b + (delta * delta) * (self.w_elem_sum * w_b / w_new)
            )
            self.w_elem_sum = w_new
            self.h_max_raw = max(self.h_max_raw, hmax_b)

        self.quantile_sketch.update(h_elem, w_elem)

    def merge(self, other: RegionAccumulator) -> None:
        """Merge a sibling tile accumulator for the same region via Chan equations."""
        self.w_dom_sum += other.w_dom_sum
        self.w_area_sum += other.w_area_sum
        self.valid_pixels += other.valid_pixels
        self.nodata_pixels += other.nodata_pixels
        self.w_bldg_sum += other.w_bldg_sum
        self.w_veg_plan_sum += other.w_veg_plan_sum
        self.w_veg_all_sum += other.w_veg_all_sum
        self.w_overlap_sum += other.w_overlap_sum
        self.h_bldg_wsum += other.h_bldg_wsum
        self.h_veg_wsum += other.h_veg_wsum

        if other.w_elem_sum > 0.0:
            if self.w_elem_sum == 0.0:
                self.w_elem_sum = other.w_elem_sum
                self.h_mean_acc = other.h_mean_acc
                self.h_m2_acc = other.h_m2_acc
                self.h_max_raw = other.h_max_raw
            else:
                w_new = self.w_elem_sum + other.w_elem_sum
                delta = other.h_mean_acc - self.h_mean_acc
                self.h_mean_acc = self.h_mean_acc + delta * (other.w_elem_sum / w_new)
                self.h_m2_acc = (
                    self.h_m2_acc
                    + other.h_m2_acc
                    + (delta * delta) * (self.w_elem_sum * other.w_elem_sum / w_new)
                )
                self.w_elem_sum = w_new
                self.h_max_raw = max(self.h_max_raw, other.h_max_raw)
        self.quantile_sketch.merge(other.quantile_sketch)

    def finalize(self, hmax_clip_quantile: float | None = None) -> HeightMoments:
        """Finalize accumulated state into immutable ``HeightMoments``."""
        total_px = self.valid_pixels + self.nodata_pixels
        nodata_frac = (
            float(self.nodata_pixels) / float(total_px) if total_px > 0 else 1.0
        )

        if self.w_dom_sum <= 0.0:
            nan_v = float("nan")
            return HeightMoments(
                region_id=self.region_id,
                h_mean=nan_v,
                h_bldg_mean=nan_v,
                h_veg_mean=nan_v,
                h_std=nan_v,
                h_aw=nan_v,
                h_max=nan_v,
                h_max_raw=nan_v,
                h_p995=nan_v,
                lambda_p=nan_v,
                lambda_p_bldg=nan_v,
                lambda_p_veg=nan_v,
                overlap_fraction=nan_v,
                nodata_fraction=nodata_frac,
                zero_element_flag=True,
            )

        lp_bldg = min(1.0, self.w_bldg_sum / self.w_dom_sum)
        lp_veg = min(1.0, self.w_veg_plan_sum / self.w_dom_sum)
        lp_tot = min(1.0, lp_bldg + lp_veg)
        ov_frac = min(1.0, self.w_overlap_sum / self.w_dom_sum)

        if self.w_elem_sum <= 0.0:
            return HeightMoments(
                region_id=self.region_id,
                h_mean=0.0,
                h_bldg_mean=0.0,
                h_veg_mean=0.0,
                h_std=0.0,
                h_aw=0.0,
                h_max=0.0,
                h_max_raw=0.0,
                h_p995=0.0,
                lambda_p=lp_tot,
                lambda_p_bldg=lp_bldg,
                lambda_p_veg=lp_veg,
                overlap_fraction=ov_frac,
                nodata_fraction=nodata_frac,
                zero_element_flag=True,
            )

        h_mean = self.h_mean_acc
        h_std = math.sqrt(max(0.0, self.h_m2_acc / self.w_elem_sum))
        h_bldg_mean = (
            self.h_bldg_wsum / self.w_bldg_sum if self.w_bldg_sum > 0.0 else 0.0
        )
        h_veg_mean = (
            self.h_veg_wsum / self.w_veg_all_sum if self.w_veg_all_sum > 0.0 else 0.0
        )
        h_p995 = self.quantile_sketch.quantile(0.995)
        h_max = (
            self.h_max_raw
            if hmax_clip_quantile is None
            else self.quantile_sketch.quantile(hmax_clip_quantile)
        )
        return HeightMoments(
            region_id=self.region_id,
            h_mean=h_mean,
            h_bldg_mean=h_bldg_mean,
            h_veg_mean=h_veg_mean,
            h_std=h_std,
            h_aw=h_mean,
            h_max=h_max,
            h_max_raw=self.h_max_raw,
            h_p995=h_p995,
            lambda_p=lp_tot,
            lambda_p_bldg=lp_bldg,
            lambda_p_veg=lp_veg,
            overlap_fraction=ov_frac,
            nodata_fraction=nodata_frac,
            zero_element_flag=False,
        )
