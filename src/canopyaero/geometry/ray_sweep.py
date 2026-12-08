"""Numba-accelerated and pure-NumPy wide-step bilinear ray sweeping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from canopyaero.geometry._backend import HAS_NUMBA, optional_njit
from canopyaero.geometry.overlap import OverlapArrays

_DUMMY_F32_2D: npt.NDArray[np.float32] = np.empty((1, 1), dtype=np.float32)
_DUMMY_F64_1D: npt.NDArray[np.float64] = np.empty(2, dtype=np.float64)
_DUMMY_F64_2D: npt.NDArray[np.float64] = np.empty((1, 1), dtype=np.float64)


@dataclass
class DirectionalAccumulator:
    """Compact float64 streaming numerator accumulators."""

    azimuths: npt.NDArray[np.float64]
    z_bin_edges: npt.NDArray[np.float64] | None
    af_bldg: npt.NDArray[np.float64]
    af_veg: npt.NDArray[np.float64]
    af_z_bldg: npt.NDArray[np.float64] | None
    af_z_veg: npt.NDArray[np.float64] | None

    @classmethod
    def create(
        cls,
        n_regions: int,
        azimuths: npt.NDArray[np.float64],
        z_bin_edges: npt.NDArray[np.float64] | None = None,
        *,
        fill_z_nan: bool = False,
    ) -> DirectionalAccumulator:
        """Pre-allocate compact float64 directional accumulators."""
        n_az = int(azimuths.shape[0])
        af_bldg = np.zeros((n_regions, n_az), dtype=np.float64)
        af_veg = np.zeros((n_regions, n_az), dtype=np.float64)
        af_z_bldg: npt.NDArray[np.float64] | None = None
        af_z_veg: npt.NDArray[np.float64] | None = None
        if z_bin_edges is not None:
            n_z = int(z_bin_edges.shape[0]) - 1
            if fill_z_nan:
                af_z_bldg = np.full((n_regions, n_z, n_az), np.nan, dtype=np.float64)
                af_z_veg = np.full((n_regions, n_z, n_az), np.nan, dtype=np.float64)
            else:
                af_z_bldg = np.zeros((n_regions, n_z, n_az), dtype=np.float64)
                af_z_veg = np.zeros((n_regions, n_z, n_az), dtype=np.float64)
        return cls(
            azimuths=azimuths,
            z_bin_edges=z_bin_edges,
            af_bldg=af_bldg,
            af_veg=af_veg,
            af_z_bldg=af_z_bldg,
            af_z_veg=af_z_veg,
        )

    def finalize(
        self,
        region_w_area: npt.NDArray[np.float64],
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
        npt.NDArray[np.float64] | None,
    ]:
        """Normalize raw weighted frontal integrals by valid weighted plan area."""
        area = np.asarray(region_w_area, dtype=np.float64)
        valid_r = area > 0.0
        safe_area = np.where(valid_r, area, 1.0)

        lf_bldg = np.where(valid_r[:, None], self.af_bldg / safe_area[:, None], np.nan)
        lf_veg = np.where(valid_r[:, None], self.af_veg / safe_area[:, None], np.nan)
        lf_tot = lf_bldg + lf_veg

        lf_z_bldg: npt.NDArray[np.float64] | None = None
        lf_z_veg: npt.NDArray[np.float64] | None = None
        lf_z_tot: npt.NDArray[np.float64] | None = None
        if self.af_z_bldg is not None and self.af_z_veg is not None:
            lf_z_bldg = np.where(
                valid_r[:, None, None],
                self.af_z_bldg / safe_area[:, None, None],
                np.nan,
            )
            lf_z_veg = np.where(
                valid_r[:, None, None],
                self.af_z_veg / safe_area[:, None, None],
                np.nan,
            )
            lf_z_tot = lf_z_bldg + lf_z_veg

        return lf_tot, lf_bldg, lf_veg, lf_z_tot, lf_z_bldg, lf_z_veg


@optional_njit(cache=True, nogil=False)
def _sweep_tile_numba_kernel(
    h_bldg: npt.NDArray[np.float32],
    h_veg_base: npt.NDArray[np.float32],
    h_veg_top: npt.NDArray[np.float32],
    h_envelope: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    mask: npt.NDArray[np.bool_],
    weights: npt.NDArray[np.float32],
    has_weights: bool,
    has_veg: bool,
    has_overhang: bool,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    x_origin: float,
    y_origin: float,
    x_ref: float,
    y_ref: float,
    dx: float,
    dy: float,
    azimuths_deg: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64],
    has_zbins: bool,
    ray_step_factor: float,
    ray_cross_step: float,
    out_af_bldg: npt.NDArray[np.float64],
    out_af_veg: npt.NDArray[np.float64],
    out_af_z_bldg: npt.NDArray[np.float64],
    out_af_z_veg: npt.NDArray[np.float64],
) -> None:
    """Concrete-typed Numba JIT scalar ray-sweeping kernel."""
    ny, nx = h_bldg.shape
    if ny < 2 or nx < 2:
        return

    x_off = x_origin - x_ref
    y_off = y_origin - y_ref
    x_cmin = x_off + col_start * dx
    x_cmax = x_off + col_stop * dx
    y_cmax = y_off - row_start * dy
    y_cmin = y_off - row_stop * dy

    n_az = azimuths_deg.shape[0]
    n_z = z_bin_edges.shape[0] - 1 if has_zbins else 0

    pts = np.empty(17, dtype=np.float64)
    pe = np.empty(4, dtype=np.float64)
    ce = np.empty(4, dtype=np.float64)
    cvb = np.empty(4, dtype=np.float64)
    cvt = np.empty(4, dtype=np.float64)
    pw = np.empty(4, dtype=np.float64)
    cw = np.empty(4, dtype=np.float64)

    for ia in range(n_az):
        th = math.radians(azimuths_deg[ia])
        sin_th = math.sin(th)
        cos_th = math.cos(th)
        vx = -sin_th
        vy = -cos_th
        tx = cos_th
        ty = -sin_th

        ds = ray_step_factor / math.hypot(vx / dx, vy / dy)
        dt = ray_cross_step / math.hypot(tx / dx, ty / dy)

        s00 = x_cmin * vx + y_cmin * vy
        s01 = x_cmin * vx + y_cmax * vy
        s10 = x_cmax * vx + y_cmin * vy
        s11 = x_cmax * vx + y_cmax * vy
        s_min = min(min(s00, s01), min(s10, s11))
        s_max = max(max(s00, s01), max(s10, s11))

        t00 = x_cmin * tx + y_cmin * ty
        t01 = x_cmin * tx + y_cmax * ty
        t10 = x_cmax * tx + y_cmin * ty
        t11 = x_cmax * tx + y_cmax * ty
        t_min = min(min(t00, t01), min(t10, t11))
        t_max = max(max(t00, t01), max(t10, t11))

        m_start = int(math.floor(s_min / ds)) - 1
        m_stop = int(math.ceil(s_max / ds)) + 1
        j_start = int(math.floor(t_min / dt)) - 1
        j_stop = int(math.ceil(t_max / dt)) + 1

        for j in range(j_start, j_stop + 1):
            t_val = (j + 0.5) * dt
            base_x = t_val * tx
            base_y = t_val * ty

            for m in range(m_start, m_stop + 1):
                s_curr = (m + 0.5) * ds
                xc = s_curr * vx + base_x
                yc = s_curr * vy + base_y

                ic = int(math.floor((xc - x_off) / dx))
                ir = int(math.floor((y_off - yc) / dy))
                if ir < row_start or ir >= row_stop or ic < col_start or ic >= col_stop:
                    continue
                if not mask[ir, ic]:
                    continue

                cc_curr = (xc - x_off) / dx - 0.5
                rr_curr = (y_off - yc) / dy - 0.5
                if (
                    rr_curr < 0.0
                    or rr_curr > ny - 1.0
                    or cc_curr < 0.0
                    or cc_curr > nx - 1.0
                ):
                    continue

                s_prev = (m - 0.5) * ds
                xp = s_prev * vx + base_x
                yp = s_prev * vy + base_y
                cc_prev = (xp - x_off) / dx - 0.5
                rr_prev = (y_off - yp) / dy - 0.5
                if (
                    rr_prev < 0.0
                    or rr_prev > ny - 1.0
                    or cc_prev < 0.0
                    or cc_prev > nx - 1.0
                ):
                    continue

                r1 = min(int(math.floor(rr_curr)), ny - 2)
                c1 = min(int(math.floor(cc_curr)), nx - 2)
                if not (
                    valid_mask[r1, c1]
                    and valid_mask[r1, c1 + 1]
                    and valid_mask[r1 + 1, c1]
                    and valid_mask[r1 + 1, c1 + 1]
                ):
                    continue

                r0 = min(int(math.floor(rr_prev)), ny - 2)
                c0 = min(int(math.floor(cc_prev)), nx - 2)
                if not (
                    valid_mask[r0, c0]
                    and valid_mask[r0, c0 + 1]
                    and valid_mask[r0 + 1, c0]
                    and valid_mask[r0 + 1, c0 + 1]
                ):
                    continue

                dr1 = rr_curr - r1
                dc1 = cc_curr - c1
                cw[0] = (1.0 - dr1) * (1.0 - dc1)
                cw[1] = (1.0 - dr1) * dc1
                cw[2] = dr1 * (1.0 - dc1)
                cw[3] = dr1 * dc1

                dr0 = rr_prev - r0
                dc0 = cc_prev - c0
                pw[0] = (1.0 - dr0) * (1.0 - dc0)
                pw[1] = (1.0 - dr0) * dc0
                pw[2] = dr0 * (1.0 - dc0)
                pw[3] = dr0 * dc0

                w_val = float(weights[ir, ic]) if has_weights else 1.0
                if w_val <= 0.0:
                    continue

                # Building layer
                hb_prev = (
                    pw[0] * float(h_bldg[r0, c0])
                    + pw[1] * float(h_bldg[r0, c0 + 1])
                    + pw[2] * float(h_bldg[r0 + 1, c0])
                    + pw[3] * float(h_bldg[r0 + 1, c0 + 1])
                )
                hb_curr = (
                    cw[0] * float(h_bldg[r1, c1])
                    + cw[1] * float(h_bldg[r1, c1 + 1])
                    + cw[2] * float(h_bldg[r1 + 1, c1])
                    + cw[3] * float(h_bldg[r1 + 1, c1 + 1])
                )
                if hb_curr > hb_prev:
                    dh_b = hb_curr - hb_prev
                    out_af_bldg[ia] += dh_b * w_val * dt
                    if has_zbins:
                        for k in range(n_z):
                            zk = z_bin_edges[k]
                            zk1 = z_bin_edges[k + 1]
                            lo = hb_prev if hb_prev > zk else zk
                            hi = hb_curr if hb_curr < zk1 else zk1
                            if hi > lo:
                                out_af_z_bldg[k, ia] += (
                                    ((hi - lo) / (zk1 - zk)) * w_val * dt
                                )

                if not has_veg:
                    continue

                if not has_overhang:
                    hv_prev = (
                        pw[0] * float(h_veg_top[r0, c0])
                        + pw[1] * float(h_veg_top[r0, c0 + 1])
                        + pw[2] * float(h_veg_top[r0 + 1, c0])
                        + pw[3] * float(h_veg_top[r0 + 1, c0 + 1])
                    )
                    hv_curr = (
                        cw[0] * float(h_veg_top[r1, c1])
                        + cw[1] * float(h_veg_top[r1, c1 + 1])
                        + cw[2] * float(h_veg_top[r1 + 1, c1])
                        + cw[3] * float(h_veg_top[r1 + 1, c1 + 1])
                    )
                    if hv_curr > hv_prev:
                        dh_v = hv_curr - hv_prev
                        out_af_veg[ia] += dh_v * w_val * dt
                        if has_zbins:
                            for k in range(n_z):
                                zk = z_bin_edges[k]
                                zk1 = z_bin_edges[k + 1]
                                lo = hv_prev if hv_prev > zk else zk
                                hi = hv_curr if hv_curr < zk1 else zk1
                                if hi > lo:
                                    out_af_z_veg[k, ia] += (
                                        ((hi - lo) / (zk1 - zk)) * w_val * dt
                                    )
                else:
                    cvt[0] = float(h_veg_top[r1, c1])
                    cvt[1] = float(h_veg_top[r1, c1 + 1])
                    cvt[2] = float(h_veg_top[r1 + 1, c1])
                    cvt[3] = float(h_veg_top[r1 + 1, c1 + 1])
                    if (
                        cvt[0] <= 0.0
                        and cvt[1] <= 0.0
                        and cvt[2] <= 0.0
                        and cvt[3] <= 0.0
                    ):
                        continue

                    pe[0] = float(h_envelope[r0, c0])
                    pe[1] = float(h_envelope[r0, c0 + 1])
                    pe[2] = float(h_envelope[r0 + 1, c0])
                    pe[3] = float(h_envelope[r0 + 1, c0 + 1])
                    ce[0] = float(h_envelope[r1, c1])
                    ce[1] = float(h_envelope[r1, c1 + 1])
                    ce[2] = float(h_envelope[r1 + 1, c1])
                    ce[3] = float(h_envelope[r1 + 1, c1 + 1])
                    cvb[0] = float(h_veg_base[r1, c1])
                    cvb[1] = float(h_veg_base[r1, c1 + 1])
                    cvb[2] = float(h_veg_base[r1 + 1, c1])
                    cvb[3] = float(h_veg_base[r1 + 1, c1 + 1])

                    pts[0] = 0.0
                    for c in range(4):
                        pts[1 + c] = pe[c]
                        pts[5 + c] = ce[c]
                        pts[9 + c] = cvb[c]
                        pts[13 + c] = cvt[c]

                    # Inline insertion sort on 17 breakpoints
                    for i in range(1, 17):
                        key = pts[i]
                        k_idx = i - 1
                        while k_idx >= 0 and pts[k_idx] > key:
                            pts[k_idx + 1] = pts[k_idx]
                            k_idx -= 1
                        pts[k_idx + 1] = key

                    for ip in range(16):
                        za = pts[ip]
                        zb = pts[ip + 1]
                        dz_seg = zb - za
                        if dz_seg <= 1e-12:
                            continue
                        zm = 0.5 * (za + zb)

                        phi_e0 = 0.0
                        phi_e1 = 0.0
                        phi_v1 = 0.0
                        for c in range(4):
                            if pe[c] > zm:
                                phi_e0 += pw[c]
                            if ce[c] > zm:
                                phi_e1 += cw[c]
                            if cvb[c] <= zm < cvt[c]:
                                phi_v1 += cw[c]

                        de_phi = phi_e1 - phi_e0
                        if de_phi > 0.0 and phi_e1 > 0.0 and phi_v1 > 0.0:
                            dv_phi = de_phi * (phi_v1 / phi_e1)
                            out_af_veg[ia] += dv_phi * dz_seg * w_val * dt
                            if has_zbins:
                                for k in range(n_z):
                                    zk = z_bin_edges[k]
                                    zk1 = z_bin_edges[k + 1]
                                    lo = za if za > zk else zk
                                    hi = zb if zb < zk1 else zk1
                                    if hi > lo:
                                        out_af_z_veg[k, ia] += (
                                            (dv_phi * ((hi - lo) / (zk1 - zk)))
                                            * w_val
                                            * dt
                                        )


def _accumulate_z_bins_vec(
    h_lo: npt.NDArray[np.float64],
    h_hi: npt.NDArray[np.float64],
    alpha_w_dt: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64],
    out_af_z: npt.NDArray[np.float64],
    ia: int,
) -> None:
    """Accumulate vectorized vertical bin intersections for one azimuth."""
    n_z = z_bin_edges.shape[0] - 1
    for k in range(n_z):
        zk = float(z_bin_edges[k])
        zk1 = float(z_bin_edges[k + 1])
        ov = np.maximum(0.0, np.minimum(h_hi, zk1) - np.maximum(h_lo, zk))
        if np.any(ov > 0.0):
            out_af_z[k, ia] += float(np.sum(alpha_w_dt * (ov / (zk1 - zk))))


def _sweep_tile_numpy_fallback(
    h_bldg: npt.NDArray[np.float32],
    h_veg_base: npt.NDArray[np.float32],
    h_veg_top: npt.NDArray[np.float32],
    h_envelope: npt.NDArray[np.float32],
    valid_mask: npt.NDArray[np.bool_],
    mask: npt.NDArray[np.bool_],
    weights: npt.NDArray[np.float32],
    has_weights: bool,
    has_veg: bool,
    has_overhang: bool,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    x_origin: float,
    y_origin: float,
    x_ref: float,
    y_ref: float,
    dx: float,
    dy: float,
    azimuths_deg: npt.NDArray[np.float64],
    z_bin_edges: npt.NDArray[np.float64],
    has_zbins: bool,
    ray_step_factor: float,
    ray_cross_step: float,
    out_af_bldg: npt.NDArray[np.float64],
    out_af_veg: npt.NDArray[np.float64],
    out_af_z_bldg: npt.NDArray[np.float64],
    out_af_z_veg: npt.NDArray[np.float64],
    *,
    chunk_rays: int = 64,
) -> None:
    """Chunked vectorized pure-NumPy fallback implementing identical lattice math."""
    ny, nx = h_bldg.shape
    if ny < 2 or nx < 2:
        return

    x_off = x_origin - x_ref
    y_off = y_origin - y_ref
    x_cmin = x_off + col_start * dx
    x_cmax = x_off + col_stop * dx
    y_cmax = y_off - row_start * dy
    y_cmin = y_off - row_stop * dy

    n_az = int(azimuths_deg.shape[0])
    n_z = int(z_bin_edges.shape[0]) - 1 if has_zbins else 0

    for ia in range(n_az):
        th = math.radians(float(azimuths_deg[ia]))
        sin_th = math.sin(th)
        cos_th = math.cos(th)
        vx = -sin_th
        vy = -cos_th
        tx = cos_th
        ty = -sin_th

        ds = ray_step_factor / math.hypot(vx / dx, vy / dy)
        dt = ray_cross_step / math.hypot(tx / dx, ty / dy)

        s_vals = (
            x_cmin * vx + y_cmin * vy,
            x_cmin * vx + y_cmax * vy,
            x_cmax * vx + y_cmin * vy,
            x_cmax * vx + y_cmax * vy,
        )
        t_vals = (
            x_cmin * tx + y_cmin * ty,
            x_cmin * tx + y_cmax * ty,
            x_cmax * tx + y_cmin * ty,
            x_cmax * tx + y_cmax * ty,
        )
        m_start = int(math.floor(min(s_vals) / ds)) - 1
        m_stop = int(math.ceil(max(s_vals) / ds)) + 1
        j_start = int(math.floor(min(t_vals) / dt)) - 1
        j_stop = int(math.ceil(max(t_vals) / dt)) + 1

        m_vec = np.arange(m_start, m_stop + 1, dtype=np.float64)
        s_curr = (m_vec + 0.5) * ds

        for j0 in range(j_start, j_stop + 1, chunk_rays):
            j1 = min(j0 + chunk_rays, j_stop + 1)
            j_vec = np.arange(j0, j1, dtype=np.float64)
            t_vec = (j_vec + 0.5) * dt

            xc = s_curr[None, :] * vx + t_vec[:, None] * tx
            yc = s_curr[None, :] * vy + t_vec[:, None] * ty

            ic = np.floor((xc - x_off) / dx).astype(np.int64)
            ir = np.floor((y_off - yc) / dy).astype(np.int64)
            in_core = (
                (ir >= row_start)
                & (ir < row_stop)
                & (ic >= col_start)
                & (ic < col_stop)
            )
            if not np.any(in_core):
                continue

            ir_c = ir[in_core]
            ic_c = ic[in_core]
            core_ok = mask[ir_c, ic_c]
            if not np.any(core_ok):
                continue

            xc_c = xc[in_core][core_ok]
            yc_c = yc[in_core][core_ok]
            ir_f = ir_c[core_ok]
            ic_f = ic_c[core_ok]

            rr1 = (y_off - yc_c) / dy - 0.5
            cc1 = (xc_c - x_off) / dx - 0.5
            in_b1 = (rr1 >= 0.0) & (rr1 <= ny - 1.0) & (cc1 >= 0.0) & (cc1 <= nx - 1.0)
            if not np.any(in_b1):
                continue

            xp_c = xc_c - ds * vx
            yp_c = yc_c - ds * vy
            rr0 = (y_off - yp_c) / dy - 0.5
            cc0 = (xp_c - x_off) / dx - 0.5
            in_b0 = (
                in_b1
                & (rr0 >= 0.0)
                & (rr0 <= ny - 1.0)
                & (cc0 >= 0.0)
                & (cc0 <= nx - 1.0)
            )
            if not np.any(in_b0):
                continue

            rr1 = rr1[in_b0]
            cc1 = cc1[in_b0]
            rr0 = rr0[in_b0]
            cc0 = cc0[in_b0]
            ir_f = ir_f[in_b0]
            ic_f = ic_f[in_b0]

            r1 = np.minimum(np.floor(rr1).astype(np.int64), ny - 2)
            c1 = np.minimum(np.floor(cc1).astype(np.int64), nx - 2)
            r0 = np.minimum(np.floor(rr0).astype(np.int64), ny - 2)
            c0 = np.minimum(np.floor(cc0).astype(np.int64), nx - 2)

            v_ok = (
                valid_mask[r1, c1]
                & valid_mask[r1, c1 + 1]
                & valid_mask[r1 + 1, c1]
                & valid_mask[r1 + 1, c1 + 1]
                & valid_mask[r0, c0]
                & valid_mask[r0, c0 + 1]
                & valid_mask[r0 + 1, c0]
                & valid_mask[r0 + 1, c0 + 1]
            )
            if not np.any(v_ok):
                continue

            rr1, cc1, r1, c1 = rr1[v_ok], cc1[v_ok], r1[v_ok], c1[v_ok]
            rr0, cc0, r0, c0 = rr0[v_ok], cc0[v_ok], r0[v_ok], c0[v_ok]
            ir_f, ic_f = ir_f[v_ok], ic_f[v_ok]

            w_val = (
                weights[ir_f, ic_f].astype(np.float64)
                if has_weights
                else np.ones(ir_f.shape[0], dtype=np.float64)
            )
            pos_w = w_val > 0.0
            if not np.any(pos_w):
                continue
            if not np.all(pos_w):
                rr1, cc1, r1, c1 = rr1[pos_w], cc1[pos_w], r1[pos_w], c1[pos_w]
                rr0, cc0, r0, c0 = rr0[pos_w], cc0[pos_w], r0[pos_w], c0[pos_w]
                w_val = w_val[pos_w]

            dr1, dc1 = rr1 - r1, cc1 - c1
            cw0 = (1.0 - dr1) * (1.0 - dc1)
            cw1 = (1.0 - dr1) * dc1
            cw2 = dr1 * (1.0 - dc1)
            cw3 = dr1 * dc1

            dr0, dc0 = rr0 - r0, cc0 - c0
            pw0 = (1.0 - dr0) * (1.0 - dc0)
            pw1 = (1.0 - dr0) * dc0
            pw2 = dr0 * (1.0 - dc0)
            pw3 = dr0 * dc0

            # Building layer
            hb_prev = (
                pw0 * h_bldg[r0, c0]
                + pw1 * h_bldg[r0, c0 + 1]
                + pw2 * h_bldg[r0 + 1, c0]
                + pw3 * h_bldg[r0 + 1, c0 + 1]
            )
            hb_curr = (
                cw0 * h_bldg[r1, c1]
                + cw1 * h_bldg[r1, c1 + 1]
                + cw2 * h_bldg[r1 + 1, c1]
                + cw3 * h_bldg[r1 + 1, c1 + 1]
            )
            b_pos = hb_curr > hb_prev
            if np.any(b_pos):
                dh_b = hb_curr[b_pos] - hb_prev[b_pos]
                w_dt_b = w_val[b_pos] * dt
                out_af_bldg[ia] += float(np.sum(dh_b * w_dt_b))
                if has_zbins:
                    _accumulate_z_bins_vec(
                        hb_prev[b_pos],
                        hb_curr[b_pos],
                        w_dt_b,
                        z_bin_edges,
                        out_af_z_bldg,
                        ia,
                    )

            if not has_veg:
                continue

            if not has_overhang:
                hv_prev = (
                    pw0 * h_veg_top[r0, c0]
                    + pw1 * h_veg_top[r0, c0 + 1]
                    + pw2 * h_veg_top[r0 + 1, c0]
                    + pw3 * h_veg_top[r0 + 1, c0 + 1]
                )
                hv_curr = (
                    cw0 * h_veg_top[r1, c1]
                    + cw1 * h_veg_top[r1, c1 + 1]
                    + cw2 * h_veg_top[r1 + 1, c1]
                    + cw3 * h_veg_top[r1 + 1, c1 + 1]
                )
                v_pos = hv_curr > hv_prev
                if np.any(v_pos):
                    dh_v = hv_curr[v_pos] - hv_prev[v_pos]
                    w_dt_v = w_val[v_pos] * dt
                    out_af_veg[ia] += float(np.sum(dh_v * w_dt_v))
                    if has_zbins:
                        _accumulate_z_bins_vec(
                            hv_prev[v_pos],
                            hv_curr[v_pos],
                            w_dt_v,
                            z_bin_edges,
                            out_af_z_veg,
                            ia,
                        )
            else:
                cvt_0 = h_veg_top[r1, c1]
                cvt_1 = h_veg_top[r1, c1 + 1]
                cvt_2 = h_veg_top[r1 + 1, c1]
                cvt_3 = h_veg_top[r1 + 1, c1 + 1]
                has_v_any = (
                    (cvt_0 > 0.0) | (cvt_1 > 0.0) | (cvt_2 > 0.0) | (cvt_3 > 0.0)
                )
                if not np.any(has_v_any):
                    continue

                idxs = np.flatnonzero(has_v_any)
                for ii in idxs:
                    rr_i1, cc_i1 = int(r1[ii]), int(c1[ii])
                    rr_i0, cc_i0 = int(r0[ii]), int(c0[ii])
                    pe_c = (
                        float(h_envelope[rr_i0, cc_i0]),
                        float(h_envelope[rr_i0, cc_i0 + 1]),
                        float(h_envelope[rr_i0 + 1, cc_i0]),
                        float(h_envelope[rr_i0 + 1, cc_i0 + 1]),
                    )
                    ce_c = (
                        float(h_envelope[rr_i1, cc_i1]),
                        float(h_envelope[rr_i1, cc_i1 + 1]),
                        float(h_envelope[rr_i1 + 1, cc_i1]),
                        float(h_envelope[rr_i1 + 1, cc_i1 + 1]),
                    )
                    cvb_c = (
                        float(h_veg_base[rr_i1, cc_i1]),
                        float(h_veg_base[rr_i1, cc_i1 + 1]),
                        float(h_veg_base[rr_i1 + 1, cc_i1]),
                        float(h_veg_base[rr_i1 + 1, cc_i1 + 1]),
                    )
                    cvt_c = (
                        float(cvt_0[ii]),
                        float(cvt_1[ii]),
                        float(cvt_2[ii]),
                        float(cvt_3[ii]),
                    )
                    pw_c = (
                        float(pw0[ii]),
                        float(pw1[ii]),
                        float(pw2[ii]),
                        float(pw3[ii]),
                    )
                    cw_c = (
                        float(cw0[ii]),
                        float(cw1[ii]),
                        float(cw2[ii]),
                        float(cw3[ii]),
                    )
                    w_i = float(w_val[ii])
                    pts = sorted((0.0, *pe_c, *ce_c, *cvb_c, *cvt_c))
                    for ip in range(16):
                        za, zb = pts[ip], pts[ip + 1]
                        dz_seg = zb - za
                        if dz_seg <= 1e-12:
                            continue
                        zm = 0.5 * (za + zb)
                        phi_e0 = 0.0
                        phi_e1 = 0.0
                        phi_v1 = 0.0
                        for c in range(4):
                            if pe_c[c] > zm:
                                phi_e0 += pw_c[c]
                            if ce_c[c] > zm:
                                phi_e1 += cw_c[c]
                            if cvb_c[c] <= zm < cvt_c[c]:
                                phi_v1 += cw_c[c]
                        de_phi = phi_e1 - phi_e0
                        if de_phi > 0.0 and phi_e1 > 0.0 and phi_v1 > 0.0:
                            dv_phi = de_phi * (phi_v1 / phi_e1)
                            out_af_veg[ia] += dv_phi * dz_seg * w_i * dt
                            if has_zbins:
                                for k in range(n_z):
                                    zk = float(z_bin_edges[k])
                                    zk1 = float(z_bin_edges[k + 1])
                                    lo = za if za > zk else zk
                                    hi = zb if zb < zk1 else zk1
                                    if hi > lo:
                                        out_af_z_veg[k, ia] += (
                                            (dv_phi * ((hi - lo) / (zk1 - zk)))
                                            * w_i
                                            * dt
                                        )


def sweep_tile_directional(
    overlap: OverlapArrays,
    valid_mask: npt.NDArray[np.bool_],
    mask: npt.NDArray[np.bool_],
    weights: npt.NDArray[np.float32] | None,
    row_slice: slice,
    col_slice: slice,
    x_origin: float,
    y_origin: float,
    x_ref: float,
    y_ref: float,
    dx: float,
    dy: float,
    accumulator: DirectionalAccumulator,
    region_idx: int,
    *,
    ray_step_factor: float = 1.5,
    ray_cross_step: float = 1.0,
) -> None:
    """Accumulate wide-step bilinear directional frontal area from one TileWindow."""
    has_weights = weights is not None
    w_arr = weights if weights is not None else _DUMMY_F32_2D
    has_veg = bool(np.any(overlap.veg_raw_mask))
    has_zbins = (
        accumulator.z_bin_edges is not None
        and accumulator.af_z_bldg is not None
        and accumulator.af_z_veg is not None
    )
    z_edges = (
        accumulator.z_bin_edges
        if accumulator.z_bin_edges is not None
        else _DUMMY_F64_1D
    )
    out_zb = (
        accumulator.af_z_bldg[region_idx]
        if accumulator.af_z_bldg is not None
        else _DUMMY_F64_2D
    )
    out_zv = (
        accumulator.af_z_veg[region_idx]
        if accumulator.af_z_veg is not None
        else _DUMMY_F64_2D
    )

    row_start = int(row_slice.start)
    row_stop = int(row_slice.stop)
    col_start = int(col_slice.start)
    col_stop = int(col_slice.stop)

    kernel = _sweep_tile_numba_kernel if HAS_NUMBA else _sweep_tile_numpy_fallback
    kernel(
        overlap.h_bldg_top,
        overlap.h_veg_base,
        overlap.h_veg_top,
        overlap.h_envelope,
        valid_mask,
        mask,
        w_arr,
        has_weights,
        has_veg,
        overlap.has_overhang,
        row_start,
        row_stop,
        col_start,
        col_stop,
        float(x_origin),
        float(y_origin),
        float(x_ref),
        float(y_ref),
        float(dx),
        float(dy),
        accumulator.azimuths,
        z_edges,
        has_zbins,
        float(ray_step_factor),
        float(ray_cross_step),
        accumulator.af_bldg[region_idx],
        accumulator.af_veg[region_idx],
        out_zb,
        out_zv,
    )
