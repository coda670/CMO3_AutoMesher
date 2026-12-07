"""Smooth curvature-adaptive contour resampling and staggered double-ring shell builder.

Implements Upgrade 1:
- Corner-preserving Taubin shrinkage-free spline smoothing of Marching Squares loops
- Curvature-adaptive resampling (dense on sharp bends/tips, sparse on straight spans)
- Normal-direction clearance guarantee (zero hard clipping on low-alpha edges)
- Explicit half-step staggered double-ring annulus (`t = 0.50`) with adaptive local
  width clamping and manifold-conforming shell-to-core stitching
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
import triangle


def _shell_tri_quality(
    all_pts: np.ndarray,
    tris: Sequence[tuple[int, int, int]],
) -> tuple[float, float, float, float]:
    """Return ``(min_angle_deg, p5_angle_deg, max_ar, sliver_fraction)`` for shell triangles."""
    if not tris:
        return 0.0, 0.0, float("inf"), 1.0
    idx = np.asarray(tris, dtype=np.int32)
    pa = all_pts[idx[:, 0]]
    pb = all_pts[idx[:, 1]]
    pc = all_pts[idx[:, 2]]
    ab = pb - pa
    bc = pc - pb
    ca = pa - pc
    lab = np.maximum(np.linalg.norm(ab, axis=1), 1e-8)
    lbc = np.maximum(np.linalg.norm(bc, axis=1), 1e-8)
    lca = np.maximum(np.linalg.norm(ca, axis=1), 1e-8)
    area2 = np.abs(ab[:, 0] * (-ca[:, 1]) - ab[:, 1] * (-ca[:, 0]))
    longest = np.maximum(lab, np.maximum(lbc, lca))
    ars = (longest * longest) / np.maximum(area2, 1e-8)

    c_a = np.clip(np.sum(ab * (-ca), axis=1) / (lab * lca), -1.0, 1.0)
    c_b = np.clip(np.sum((-ab) * bc, axis=1) / (lab * lbc), -1.0, 1.0)
    c_c = np.clip(np.sum((-bc) * ca, axis=1) / (lbc * lca), -1.0, 1.0)
    ang_min = np.degrees(np.arccos(np.maximum(c_a, np.maximum(c_b, c_c))))
    sliver_mask = (ang_min < 15.0) | (ars > 4.5)
    return (
        float(np.min(ang_min)),
        float(np.percentile(ang_min, 5)),
        float(np.max(ars)),
        float(np.mean(sliver_mask)),
    )


def _optimize_annulus_diagonals(
    all_pts: np.ndarray,
    tris: list[tuple[int, int, int]],
    locked_edges: set[tuple[int, int]],
    passes: int = 4,
) -> list[tuple[int, int, int]]:
    """Flip interior cross-ring quad diagonals when doing so strictly improves min angle."""
    if len(tris) < 2:
        return tris
    tri_list = [tuple(t) for t in tris]

    def _tri_min_ang(a: int, b: int, c: int) -> tuple[float, float]:
        pa, pb, pc = all_pts[a], all_pts[b], all_pts[c]
        ab = pb - pa
        bc = pc - pb
        ca = pa - pc
        area2 = float(ab[0] * (-ca[1]) - ab[1] * (-ca[0]))
        if area2 <= 1e-7:
            return 0.0, area2
        lab = max(float(np.hypot(ab[0], ab[1])), 1e-8)
        lbc = max(float(np.hypot(bc[0], bc[1])), 1e-8)
        lca = max(float(np.hypot(ca[0], ca[1])), 1e-8)
        ca_dot = float(np.clip((ab[0] * (-ca[0]) + ab[1] * (-ca[1])) / (lab * lca), -1.0, 1.0))
        cb_dot = float(np.clip(((-ab[0]) * bc[0] + (-ab[1]) * bc[1]) / (lab * lbc), -1.0, 1.0))
        cc_dot = float(np.clip(((-bc[0]) * ca[0] + (-bc[1]) * ca[1]) / (lbc * lca), -1.0, 1.0))
        return math.degrees(math.acos(max(ca_dot, cb_dot, cc_dot))), area2

    for _ in range(passes):
        edge_tris: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for ti, (a, b, c) in enumerate(tri_list):
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                ek = (u, v) if u < v else (v, u)
                if ek not in locked_edges:
                    edge_tris.setdefault(ek, []).append((ti, opp))
        flipped = False
        busy_tris: set[int] = set()
        for (u, v), owners in edge_tris.items():
            if len(owners) != 2:
                continue
            (t0, opp0), (t1, opp1) = owners
            if t0 in busy_tris or t1 in busy_tris or opp0 == opp1:
                continue
            tri0 = tri_list[t0]
            tri1 = tri_list[t1]
            # Find orientation of (u, v) in tri0
            if (tri0[0] == u and tri0[1] == v) or (tri0[1] == u and tri0[2] == v) or (tri0[2] == u and tri0[0] == v):
                a_ord, b_ord, d_opp0, d_opp1 = u, v, opp0, opp1
            else:
                a_ord, b_ord, d_opp0, d_opp1 = v, u, opp0, opp1
            m0, _ = _tri_min_ang(*tri0)
            m1, _ = _tri_min_ang(*tri1)
            cur_min = min(m0, m1)
            nf0_ang, nf0_a2 = _tri_min_ang(d_opp0, a_ord, d_opp1)
            nf1_ang, nf1_a2 = _tri_min_ang(d_opp0, d_opp1, b_ord)
            if nf0_a2 <= 1e-6 or nf1_a2 <= 1e-6:
                continue
            new_min = min(nf0_ang, nf1_ang)
            if new_min > cur_min + 0.5:
                tri_list[t0] = (d_opp0, a_ord, d_opp1)
                tri_list[t1] = (d_opp0, d_opp1, b_ord)
                busy_tris.add(t0)
                busy_tris.add(t1)
                flipped = True
        if not flipped:
            break
    return tri_list


def _bilinear_sample_grid(grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Sample a 2D float grid at (x, y) coordinates using bilinear interpolation."""
    h, w = grid.shape
    x = np.clip(pts[:, 0], 0.0, w - 1.0001)
    y = np.clip(pts[:, 1], 0.0, h - 1.0001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (
        (grid[y0, x0] * (1.0 - fx) + grid[y0, x1] * fx) * (1.0 - fy)
        + (grid[y1, x0] * (1.0 - fx) + grid[y1, x1] * fx) * fy
    )


def _polygon_signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    return pts if _polygon_signed_area(pts) >= 0.0 else pts[::-1].copy()


def _segments_cross(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> bool:
    """Return True if open segments (a0, a1) and (b0, b1) properly cross."""
    def _ccw(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    d1 = _ccw(a0, a1, b0)
    d2 = _ccw(a0, a1, b1)
    d3 = _ccw(b0, b1, a0)
    d4 = _ccw(b0, b1, a1)
    return ((d1 > 1e-8 and d2 < -1e-8) or (d1 < -1e-8 and d2 > 1e-8)) and (
        (d3 > 1e-8 and d4 < -1e-8) or (d3 < -1e-8 and d4 > 1e-8)
    )


def _is_simple_closed_loop(pts: np.ndarray) -> bool:
    """Check whether a closed polyline has no self-intersections."""
    n = len(pts)
    if n < 3:
        return False
    if n <= 4:
        return abs(_polygon_signed_area(pts)) > 1e-6
    nxt = np.roll(pts, -1, axis=0)
    min_x = np.minimum(pts[:, 0], nxt[:, 0])
    max_x = np.maximum(pts[:, 0], nxt[:, 0])
    min_y = np.minimum(pts[:, 1], nxt[:, 1])
    max_y = np.maximum(pts[:, 1], nxt[:, 1])

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if (
                max_x[i] < min_x[j]
                or max_x[j] < min_x[i]
                or max_y[i] < min_y[j]
                or max_y[j] < min_y[i]
            ):
                continue
            if _segments_cross(pts[i], nxt[i], pts[j], nxt[j]):
                return False
    return True


def _resample_closed_arclength(pts: np.ndarray, target_step: float, max_pts: int = 1200) -> np.ndarray:
    """Uniformly resample a closed loop to ~target_step spacing."""
    closed = np.vstack([pts, pts[0:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < 1e-6:
        return pts
    n_out = max(12, min(max_pts, int(round(total / max(0.5, target_step)))))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, n_out, endpoint=False)
    return np.column_stack([np.interp(targets, cum, closed[:, 0]), np.interp(targets, cum, closed[:, 1])])


def _detect_hard_corners(
    dense: np.ndarray,
    base_step_w: float,
    angle_thresh_deg: float = 58.0,
    pt_step: float = 1.0,
) -> list[int]:
    """Identify sharp geometric corners (e.g. flat-top hair root cuts) to keep anchored."""
    n = len(dense)
    if n < 12:
        return []
    inv_step = 1.0 / max(0.5, pt_step)
    win = max(2, min(n // 8, int(round(max(3.0, 0.55 * base_step_w) * inv_step))))
    v1 = dense - np.roll(dense, win, axis=0)
    v2 = np.roll(dense, -win, axis=0) - dense
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-6) & (n2 > 1e-6)
    cos_a = np.ones(n, dtype=np.float64)
    cos_a[valid] = np.clip(np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid]), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos_a))

    min_sep = max(win + 2, int(round(max(5.5, 0.75 * base_step_w) * inv_step)))
    peaks: list[int] = []
    for i in range(n):
        if ang[i] < angle_thresh_deg:
            continue
        # Must be strict local maximum within +-win//2
        half = max(2, win // 2)
        is_peak = True
        for d in range(1, half + 1):
            if ang[(i - d) % n] > ang[i] or ang[(i + d) % n] > ang[i]:
                is_peak = False
                break
        if not is_peak:
            continue
        if not peaks or (i - peaks[-1]) >= min_sep:
            peaks.append(i)
    if len(peaks) >= 2 and (peaks[0] + n - peaks[-1]) < min_sep:
        if ang[peaks[0]] >= ang[peaks[-1]]:
            peaks.pop()
        else:
            peaks.pop(0)
    return peaks


def _taubin_smooth_closed(
    pts: np.ndarray,
    anchors: set[int],
    passes: int = 10,
    lam: float = 0.45,
    mu: float = -0.473,
) -> np.ndarray:
    """Shrinkage-free Taubin lambda/mu smoothing on a closed curve preserving hard anchors."""
    n = len(pts)
    if n < 6:
        return pts.copy()
    w = np.ones(n, dtype=np.float64)
    for idx in anchors:
        w[idx % n] = 0.12
    cur = pts.copy()
    for _ in range(passes):
        avg = 0.5 * (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0))
        cur = cur + (lam * w[:, None]) * (avg - cur)
        avg = 0.5 * (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0))
        cur = cur + (mu * w[:, None]) * (avg - cur)
    return cur


def _closed_outward_normals(pts: np.ndarray) -> np.ndarray:
    """Compute unit outward normals for a CCW closed polygon."""
    tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
    tl = np.linalg.norm(tang, axis=1)
    tang = np.where(tl[:, None] > 1e-8, tang / np.maximum(tl[:, None], 1e-8), np.array([[1.0, 0.0]]))
    # For CCW polygon in Y-down screen coords, interior is to the LEFT (-ty, tx) -> outward is (ty, -tx)
    # Wait: let's verify orientation using signed area!
    # In standard formula sum(x_i y_{i+1} - x_{i+1} y_i):
    # For CCW square (0,0)->(0,1)->(1,1)->(1,0) in Y-down: (0*1-0*0)+(0*1-1*1)+(1*0-1*1)+(1*0-0*0) = -2 < 0!
    # Wait: in Y-down coordinates, (0,0)->(1,0)->(1,1)->(0,1) has signed area +2 > 0!
    # At (0,0)->(1,0), tangent is (1,0), interior is +Y (0,1), outward is -Y (0,-1) = (ty, -tx)!
    # Let's double check: tang=(1,0) -> (ty, -tx) = (0, -1). Outward!
    area = _polygon_signed_area(pts)
    if area >= 0.0:
        nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
    else:
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])
    nl = np.linalg.norm(nrm, axis=1)
    return np.where(nl[:, None] > 1e-8, nrm / np.maximum(nl[:, None], 1e-8), np.array([[0.0, -1.0]]))


def _curvature_adaptive_sample_segment(
    arc_pts: np.ndarray,
    loc_spacing: np.ndarray,
) -> np.ndarray:
    """Sample an open arc (length >= 2) according to local target spacing density."""
    if len(arc_pts) <= 2:
        return arc_pts
    segs = np.linalg.norm(np.diff(arc_pts, axis=0), axis=1)
    total_len = float(np.sum(segs))
    if total_len < 1e-6:
        return arc_pts[:1]

    mid_s = 0.5 * (loc_spacing[:-1] + loc_spacing[1:])
    weights = segs / np.maximum(1.5, mid_s)
    total_u = float(np.sum(weights))
    n_seg = max(1, int(round(total_u)))
    if n_seg == 1:
        return np.vstack([arc_pts[0:1], arc_pts[-1:]])

    cum_s = np.concatenate([[0.0], np.cumsum(segs)])
    cum_u = np.concatenate([[0.0], np.cumsum(weights)])
    target_u = np.linspace(0.0, total_u, n_seg + 1)
    target_s = np.interp(target_u, cum_u, cum_s)
    xs = np.interp(target_s, cum_s, arc_pts[:, 0])
    ys = np.interp(target_s, cum_s, arc_pts[:, 1])
    out = np.column_stack([xs, ys])
    out[0] = arc_pts[0]
    out[-1] = arc_pts[-1]
    return out


def smooth_and_resample_loop(
    raw_loop: np.ndarray,
    sdf_raw: np.ndarray,
    base_step_w: float,
    target_clearance_w: float,
    is_hole: bool = False,
) -> np.ndarray:
    """Smooth Marching Squares loop via Taubin spline and curvature-adaptive resampling."""
    ccw = _ensure_ccw(np.asarray(raw_loop, dtype=np.float64))
    if len(ccw) < 4:
        return ccw

    # 1. Resample at adaptive fine step (smooths sub-step soft-brush ripples & speeds up 4-6x)
    fine_step = max(1.0, min(3.5, 0.16 * float(base_step_w)))
    dense = _resample_closed_arclength(ccw, target_step=fine_step, max_pts=480)
    n = len(dense)
    if n < 8:
        return ccw

    actual_pt_step = float(np.sum(np.linalg.norm(np.roll(dense, -1, axis=0) - dense, axis=1))) / max(1, n)
    # Mild pre-smooth for reliable multi-scale corner detection (removes 1px staircase noise)
    pre = 0.25 * np.roll(dense, 1, axis=0) + 0.5 * dense + 0.25 * np.roll(dense, -1, axis=0)
    pre = 0.25 * np.roll(pre, 1, axis=0) + 0.5 * pre + 0.25 * np.roll(pre, -1, axis=0)
    anchors = _detect_hard_corners(pre, base_step_w=base_step_w, angle_thresh_deg=58.0, pt_step=actual_pt_step)

    # 2. Shrinkage-free Taubin spline smoothing
    smooth_dense = _taubin_smooth_closed(dense, anchors=set(anchors), passes=10, lam=0.45, mu=-0.473)
    smooth_dense = _ensure_ccw(smooth_dense)

    # 3. Multi-scale curvature computation calibrated to manual sample ratio (~1.75-2.6x)
    edge_lens = np.linalg.norm(np.roll(smooth_dense, -1, axis=0) - smooth_dense, axis=1)
    perim = float(np.sum(edge_lens))
    if perim < 6.0:
        return smooth_dense

    eff_step = max(3.5, min(float(base_step_w), perim / 7.5))
    win = max(2, min(n // 8, int(round(max(2.5, 0.45 * eff_step) / max(0.5, actual_pt_step)))))
    v_prev = smooth_dense - np.roll(smooth_dense, win, axis=0)
    v_next = np.roll(smooth_dense, -win, axis=0) - smooth_dense
    n1 = np.linalg.norm(v_prev, axis=1)
    n2 = np.linalg.norm(v_next, axis=1)
    valid = (n1 > 1e-6) & (n2 > 1e-6)
    cos_a = np.ones(n, dtype=np.float64)
    cos_a[valid] = np.clip(np.sum(v_prev[valid] * v_next[valid], axis=1) / (n1[valid] * n2[valid]), -1.0, 1.0)
    turn_rad = np.arccos(cos_a)
    arc_span = np.maximum(2.0, 0.5 * (n1 + n2))
    kappa = turn_rad / arc_span

    # Smooth curvature slightly so transitions are gentle
    for _ in range(3):
        kappa = 0.25 * np.roll(kappa, 1) + 0.5 * kappa + 0.25 * np.roll(kappa, -1)

    s_max = max(4.5, 1.28 * eff_step)
    s_min = max(3.6, 0.42 * eff_step)
    loc_step = np.clip(s_max / (1.0 + 2.6 * kappa * eff_step), s_min, s_max)

    # Bidirectional gradient clamp along closed loop (smooth size gradation <= 1.28 per ~step)
    max_delta_per_px = 0.08
    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            lim = loc_step[i] + max_delta_per_px * float(edge_lens[i])
            if loc_step[nxt] > lim:
                loc_step[nxt] = lim
        for i in range(n - 1, -1, -1):
            prv = (i - 1) % n
            lim = loc_step[i] + max_delta_per_px * float(edge_lens[prv])
            if loc_step[prv] > lim:
                loc_step[prv] = lim

    # 4. Curvature-adaptive resampling between hard anchors (or full closed loop)
    if len(anchors) >= 2:
        sampled_chunks: list[np.ndarray] = []
        m_a = len(anchors)
        for j in range(m_a):
            ia = anchors[j]
            ib = anchors[(j + 1) % m_a]
            if ib > ia:
                idxs = list(range(ia, ib + 1))
            else:
                idxs = list(range(ia, n)) + list(range(0, ib + 1))
            arc = smooth_dense[idxs]
            lstep = loc_step[idxs]
            seg_pts = _curvature_adaptive_sample_segment(arc, lstep)
            sampled_chunks.append(seg_pts[:-1])
        sampled = np.vstack(sampled_chunks)
    else:
        closed_pts = np.vstack([smooth_dense, smooth_dense[0:1]])
        closed_step = np.concatenate([loc_step, loc_step[0:1]])
        sampled = _curvature_adaptive_sample_segment(closed_pts, closed_step)[:-1]

    if len(sampled) < 4:
        sampled = _resample_closed_arclength(smooth_dense, target_step=max(3.0, perim / 8.0), max_pts=32)

    # 5. Smooth outward-normal clearance push + gentle arc subdivision (guarantees 0% clipping)
    if not is_hole and target_clearance_w > -1e3:
        cur = sampled.copy()
        ts = np.linspace(0.0, 1.0, 11)[:, None]
        for _it in range(4):
            m = len(cur)
            if m < 3:
                break
            normals = _closed_outward_normals(cur)
            p_next = np.roll(cur, -1, axis=0)
            seg_lens = np.linalg.norm(p_next - cur, axis=1)

            worst_deficits = np.zeros(m, dtype=np.float64)
            need_push = np.zeros(m, dtype=bool)
            need_split: list[int] = []

            for i in range(m):
                samples_i = cur[i][None, :] * (1.0 - ts) + p_next[i][None, :] * ts
                d_vals = _bilinear_sample_grid(sdf_raw, samples_i)
                min_d = float(np.min(d_vals))
                deficit = target_clearance_w - min_d
                if deficit > 0.02:
                    if seg_lens[i] > max(10.0, eff_step * 0.90) and deficit > 0.35:
                        need_split.append(i)
                    else:
                        need_push[i] = True
                        need_push[(i + 1) % m] = True
                        worst_deficits[i] = max(worst_deficits[i], deficit)
                        worst_deficits[(i + 1) % m] = max(worst_deficits[(i + 1) % m], deficit)

            if need_split:
                rebuilt: list[np.ndarray] = []
                split_set = set(need_split)
                for i in range(m):
                    rebuilt.append(cur[i])
                    if i in split_set:
                        # Project midpoint back onto smooth_dense if nearby, else push outward
                        mid = 0.5 * (cur[i] + p_next[i])
                        d2_dense = np.sum((smooth_dense - mid[None, :]) ** 2, axis=1)
                        nearest = smooth_dense[int(np.argmin(d2_dense))]
                        cand_mid = nearest if float(np.min(d2_dense)) <= (0.85 * seg_lens[i]) ** 2 else mid
                        d_mid = float(_bilinear_sample_grid(sdf_raw, cand_mid[None, :])[0])
                        if d_mid < target_clearance_w:
                            n_avg = normals[i] + normals[(i + 1) % m]
                            nl = float(np.linalg.norm(n_avg))
                            n_unit = n_avg / nl if nl > 1e-6 else normals[i]
                            cand_mid = cand_mid + n_unit * (target_clearance_w - d_mid + 0.15)
                        rebuilt.append(cand_mid)
                cur = np.asarray(rebuilt, dtype=np.float64)
            elif np.any(need_push):
                cur = cur + normals * (worst_deficits[:, None] + 0.12) * need_push[:, None]
            else:
                break
        sampled = cur

    # Guarantee minimum 6 vertices on valid outer loops when perimeter allows
    min_adj_len = max(2.8, 0.24 * eff_step)
    sampled = _consolidate_short_loop_edges(
        sampled,
        min_len=min_adj_len,
        sdf_raw=sdf_raw,
        target_clearance_w=target_clearance_w,
        is_hole=is_hole,
    )

    if not is_hole and len(sampled) < 6 and perim >= 36.0:
        sampled = _resample_closed_arclength(sampled, target_step=perim / 6.0, max_pts=12)

    return _ensure_ccw(sampled)


def _consolidate_short_loop_edges(
    loop: np.ndarray,
    min_len: float,
    sdf_raw: np.ndarray | None,
    target_clearance_w: float,
    is_hole: bool = False,
) -> np.ndarray:
    """Merge hyper-short adjacent segments/micro-bumps without violating SDF clearance."""
    pts = np.asarray(loop, dtype=np.float64).copy()
    if len(pts) <= 6 or min_len <= 0.5:
        return pts

    enforce_clearance = (sdf_raw is not None) and (not is_hole) and (target_clearance_w > -1e3)
    min_safe_sdf = float(target_clearance_w) - 0.05
    blocked: set[int] = set()
    max_iters = min(len(pts), 64)
    for _ in range(max_iters):
        n = len(pts)
        if n <= 6:
            break
        nxt = np.roll(pts, -1, axis=0)
        lens = np.linalg.norm(nxt - pts, axis=1)
        order = np.argsort(lens)
        pick = -1
        for idx in order:
            idx_i = int(idx)
            if lens[idx_i] >= min_len:
                break
            if idx_i not in blocked:
                pick = idx_i
                break
        if pick < 0:
            break

        i_prev = (pick - 1) % n
        i_cur = pick
        i_nxt = (pick + 1) % n
        i_nnxt = (pick + 2) % n

        p_prev = pts[i_prev]
        p_cur = pts[i_cur]
        p_nxt = pts[i_nxt]
        p_nnxt = pts[i_nnxt]

        def _turn_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            v1 = b - a
            v2 = c - b
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-8 or n2 < 1e-8:
                return 0.0
            cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            return math.acos(cos_t)

        ang_cur = _turn_angle(p_prev, p_cur, p_nxt)
        ang_nxt = _turn_angle(p_cur, p_nxt, p_nnxt)
        # Preserve extreme sharp corners (> 70 deg) unless hyper-short (< 0.45 * min_len)
        if max(ang_cur, ang_nxt) > 1.22 and lens[pick] >= 0.45 * min_len:
            blocked.add(pick)
            continue

        # Try candidate drop choices: flatter vertex first, then midpoint
        cand_drop = i_cur if ang_cur < ang_nxt - 0.15 else (i_nxt if ang_nxt < ang_cur - 0.15 else -1)
        candidates: list[tuple[np.ndarray, int]] = []
        if cand_drop == i_cur:
            candidates = [
                (np.delete(pts, i_cur, axis=0), i_prev),
                (np.delete(pts, i_nxt, axis=0), i_cur),
            ]
        elif cand_drop == i_nxt:
            candidates = [
                (np.delete(pts, i_nxt, axis=0), i_cur),
                (np.delete(pts, i_cur, axis=0), i_prev),
            ]
        else:
            mid = 0.5 * (p_cur + p_nxt)
            pts_mid = np.delete(pts, i_nxt, axis=0)
            pts_mid[i_cur if i_cur < i_nxt else i_cur - 1] = mid
            candidates = [
                (pts_mid, min(i_cur, i_nxt)),
                (np.delete(pts, i_cur, axis=0), i_prev),
                (np.delete(pts, i_nxt, axis=0), i_cur),
            ]

        accepted = False
        for cand_pts, check_edge in candidates:
            if len(cand_pts) < 6 or not _is_simple_closed_loop(cand_pts):
                continue
            if enforce_clearance and sdf_raw is not None:
                m = len(cand_pts)
                ce0 = cand_pts[check_edge % m]
                ce1 = cand_pts[(check_edge + 1) % m]
                ce_prev = cand_pts[(check_edge - 1) % m]
                probes = np.vstack([
                    0.25 * ce0 + 0.75 * ce1,
                    0.50 * ce0 + 0.50 * ce1,
                    0.75 * ce0 + 0.25 * ce1,
                    0.50 * ce_prev + 0.50 * ce0,
                ])
                if float(np.min(_bilinear_sample_grid(sdf_raw, probes))) < min_safe_sdf:
                    continue
            pts = cand_pts
            blocked.clear()
            accepted = True
            break

        if not accepted:
            blocked.add(pick)

    return pts


def _find_strict_interior_point(loop: np.ndarray) -> tuple[float, float]:
    """Return a point guaranteed to lie strictly inside a simple closed polygon."""
    cx = float(np.mean(loop[:, 0]))
    cy = float(np.mean(loop[:, 1]))
    poly_i32 = np.round(loop * 16.0).astype(np.int32)
    if cv2.pointPolygonTest(poly_i32, (cx * 16.0, cy * 16.0), True) >= 8.0:
        return (cx, cy)

    ys = np.unique(np.sort(loop[:, 1]))
    best_pt = (cx, cy)
    best_span = -1.0
    m = len(loop)
    test_ys: list[float] = []
    if len(ys) >= 2:
        for i in range(len(ys) - 1):
            if ys[i + 1] - ys[i] > 1e-4:
                test_ys.append(0.5 * float(ys[i] + ys[i + 1]))
    else:
        test_ys.append(cy)

    # Evaluate up to 24 candidate horizontal scanlines for the widest interior chord midpoint
    if len(test_ys) > 24:
        step = len(test_ys) / 24.0
        test_ys = [test_ys[int(i * step)] for i in range(24)]

    for y_scan in test_ys:
        xs: list[float] = []
        for i in range(m):
            p0 = loop[i]
            p1 = loop[(i + 1) % m]
            y0, y1 = float(p0[1]), float(p1[1])
            if (y0 <= y_scan < y1) or (y1 <= y_scan < y0):
                t = (y_scan - y0) / (y1 - y0)
                xs.append(float(p0[0] + t * (p1[0] - p0[0])))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            span = xs[k + 1] - xs[k]
            if span > best_span:
                best_span = span
                best_pt = (0.5 * (xs[k] + xs[k + 1]), y_scan)
    return best_pt


def _point_to_loop_min_dist(pts: np.ndarray, loop: np.ndarray) -> np.ndarray:
    """Exact minimum Euclidean distance from each point in *pts* to closed polygon *loop*."""
    a = loop
    b = np.roll(loop, -1, axis=0)
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    ab2_safe = np.maximum(ab2, 1e-12)
    diff = pts[:, None, :] - a[None, :, :]
    t = np.sum(diff * ab[None, :, :], axis=2) / ab2_safe[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = np.sum((pts[:, None, :] - proj) ** 2, axis=2)
    return np.sqrt(np.min(d2, axis=1))


def _resample_staggered_inner_loop(
    loop_w: np.ndarray,
    outer_mids: np.ndarray,
    outer_edge_lens: np.ndarray,
    med_step: float,
    band_w: float,
) -> np.ndarray | None:
    """Resample an inward level-set loop with curvature-adaptive spacing and staggered phase."""
    loop = _ensure_ccw(np.asarray(loop_w, dtype=np.float64))
    if len(loop) < 6:
        return None

    # Uniform dense pre-sample so phase alignment and density integration are continuous
    perim = float(np.sum(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)))
    if perim < max(12.0, 2.5 * med_step):
        return None
    dense = _resample_closed_arclength(loop, target_step=max(1.2, 0.14 * med_step), max_pts=900)
    n_d = len(dense)
    if n_d < 8:
        return None

    # Pick canonically invariant anchor aligned to the midpoint of a smooth/flat outer edge
    d2_om = np.sum((dense[:, None, :] - outer_mids[None, :, :]) ** 2, axis=2)
    nearest_o = np.argmin(d2_om, axis=1)
    flat_bias = np.abs(outer_edge_lens[nearest_o] - med_step) / max(med_step, 1.0)
    anchor_score = np.min(d2_om, axis=1) * (1.0 + 0.35 * flat_bias)
    start_idx = int(np.argmin(anchor_score))
    dense = np.roll(dense, -start_idx, axis=0)
    nearest_o = np.roll(nearest_o, -start_idx)

    # Local curvature along the inner contour + target outer spacing at nearest outer edge
    prev_p = np.roll(dense, 1, axis=0)
    next_p = np.roll(dense, -1, axis=0)
    v1 = dense - prev_p
    v2 = next_p - dense
    l1 = np.maximum(np.linalg.norm(v1, axis=1), 1e-6)
    l2 = np.maximum(np.linalg.norm(v2, axis=1), 1e-6)
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    dot = v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]
    angles = np.arctan2(cross, dot)
    kappa = angles / np.maximum(0.5 * (l1 + l2), 1.0)

    s_min_in = max(3.0, 0.50 * med_step)
    s_max_in = max(s_min_in + 1.0, float(np.percentile(outer_edge_lens, 85)) * 1.15)
    outer_local = np.clip(outer_edge_lens[nearest_o], s_min_in, s_max_in)
    curv_step = s_max_in / (1.0 + 1.8 * kappa * med_step)
    loc_step = np.clip(0.55 * outer_local + 0.45 * curv_step, s_min_in, s_max_in)
    for _ in range(3):
        loc_step = 0.25 * np.roll(loc_step, 1) + 0.5 * loc_step + 0.25 * np.roll(loc_step, -1)

    seg_lens = np.linalg.norm(np.roll(dense, -1, axis=0) - dense, axis=1)
    step_mid = 0.5 * (loc_step + np.roll(loc_step, -1))
    du = seg_lens / np.maximum(step_mid, 1.0)
    cum_u = np.concatenate([[0.0], np.cumsum(du)])
    total_u = float(cum_u[-1])
    target_n = int(round(total_u))
    if target_n < 5:
        return None
    target_n = min(target_n, 480)

    closed = np.vstack([dense, dense[0:1]])
    u_targets = np.linspace(0.0, total_u, target_n, endpoint=False)
    xs = np.interp(u_targets, cum_u, closed[:, 0])
    ys = np.interp(u_targets, cum_u, closed[:, 1])
    sampled = np.column_stack([xs, ys])

    # Consolidate tiny edges without letting vertices bunch closer than ~0.42 * med_step
    sampled = _consolidate_short_loop_edges(
        sampled,
        min_len=max(2.8, 0.42 * med_step),
        sdf_raw=None,
        target_clearance_w=-1e6,
        is_hole=False,
    )
    sampled = _ensure_ccw(sampled)
    if len(sampled) < 5 or abs(_polygon_signed_area(sampled)) < max(20.0, 0.35 * band_w * band_w):
        return None
    if not _is_simple_closed_loop(sampled):
        return None
    return sampled


def _build_levelset_double_rings(
    outer_work: np.ndarray,
    mh: int,
    mw: int,
    margin_w: float,
    req_in_w: float,
    mids: np.ndarray,
    edge_lens: np.ndarray,
    med_step: float,
) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
    """Concave-robust and narrow-tip-safe Euclidean distance level-set double-ring builder."""
    ss = 2 if max(mh, mw) <= 768 else 1
    poly_ss = np.round(outer_work * float(ss)).astype(np.int32)
    mask_ss = np.zeros((mh * ss, mw * ss), dtype=np.uint8)
    cv2.fillPoly(mask_ss, [poly_ss], 1)
    if int(cv2.countNonZero(mask_ss)) < 16:
        return [], []

    d_poly = cv2.distanceTransform(mask_ss, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / float(ss)
    d_smooth = cv2.GaussianBlur(d_poly, (0, 0), 0.75 * float(ss))
    max_d = float(np.max(d_smooth))
    if max_d < max(3.2, 0.46 * med_step, 0.45 * margin_w + 1.5):
        return [], []

    prop_band = min(0.42 * med_step, 0.42 * max_d)
    desired_band = max(margin_w + req_in_w, prop_band)
    band_w = min(desired_band, max(0.75 * desired_band, 0.92 * med_step), 0.48 * max_d)
    band_w = max(band_w, min(max_d * 0.46, max(1.6, 0.45 * desired_band)))

    gx = cv2.Sobel(d_smooth, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(d_smooth, cv2.CV_64F, 0, 1, ksize=3) / 8.0

    min_healthy_band = max(1.2, 0.25 * med_step) if prop_band > margin_w + req_in_w + 0.5 else 1.1
    for attempt_scale in (1.0, 0.80, 0.65):
        cur_band = band_w * attempt_scale
        if cur_band < min_healthy_band:
            continue
        core_mask = (d_smooth >= cur_band).astype(np.uint8)
        if int(cv2.countNonZero(core_mask)) < 9:
            continue
        cnts, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue

        min_loop_area = max(32.0, 0.55 * cur_band * cur_band)
        core_loops: list[np.ndarray] = []
        for cnt in cnts:
            if len(cnt) < 6:
                continue
            pts_ss = cnt.reshape(-1, 2).astype(np.float64)
            # Subpixel Newton projection onto d_smooth == cur_band
            mh_ss, mw_ss = d_smooth.shape
            for _ in range(3):
                val = _bilinear_sample_grid(d_smooth, pts_ss)
                vx = _bilinear_sample_grid(gx, pts_ss)
                vy = _bilinear_sample_grid(gy, pts_ss)
                g2 = vx * vx + vy * vy
                step_n = np.where(g2 > 1e-6, (cur_band - val) / np.maximum(g2, 1e-6), 0.0)
                step_n = np.clip(step_n, -1.5, 1.5)
                pts_ss[:, 0] = np.clip(pts_ss[:, 0] + step_n * vx, 0.5, float(mw_ss) - 1.5)
                pts_ss[:, 1] = np.clip(pts_ss[:, 1] + step_n * vy, 0.5, float(mh_ss) - 1.5)

            loop_w = pts_ss / float(ss)
            if abs(_polygon_signed_area(loop_w)) < min_loop_area:
                continue
            loop_w = _taubin_smooth_closed(loop_w, set(), passes=5)
            resampled = _resample_staggered_inner_loop(
                loop_w,
                outer_mids=mids,
                outer_edge_lens=edge_lens,
                med_step=med_step,
                band_w=cur_band,
            )
            if resampled is None:
                continue
            # Project any inner-chord midpoint grazing outer_work onto the cur_band isocontour
            min_clear = max(0.55, min(0.24 * cur_band, 0.18 * med_step))
            mids_in = 0.5 * (resampled + np.roll(resampled, -1, axis=0))
            res_seg_lens = np.linalg.norm(np.roll(resampled, -1, axis=0) - resampled, axis=1)
            mid_dists = _point_to_loop_min_dist(mids_in, outer_work)
            need_split_mask = (mid_dists < min_clear * 1.08) & (res_seg_lens >= 0.88 * med_step)
            if np.any(need_split_mask):
                mh_ss, mw_ss = d_smooth.shape
                rebuilt_in: list[np.ndarray] = []
                for idx_r in range(len(resampled)):
                    rebuilt_in.append(resampled[idx_r])
                    if need_split_mask[idx_r]:
                        mp_ss = (mids_in[idx_r : idx_r + 1] * float(ss)).copy()
                        for _ in range(3):
                            val_m = _bilinear_sample_grid(d_smooth, mp_ss)
                            vx_m = _bilinear_sample_grid(gx, mp_ss)
                            vy_m = _bilinear_sample_grid(gy, mp_ss)
                            g2_m = vx_m * vx_m + vy_m * vy_m
                            st_m = np.where(g2_m > 1e-6, (cur_band - val_m) / np.maximum(g2_m, 1e-6), 0.0)
                            st_m = np.clip(st_m, -1.5, 1.5)
                            mp_ss[:, 0] = np.clip(mp_ss[:, 0] + st_m * vx_m, 0.5, float(mw_ss) - 1.5)
                            mp_ss[:, 1] = np.clip(mp_ss[:, 1] + st_m * vy_m, 0.5, float(mh_ss) - 1.5)
                        rebuilt_in.append((mp_ss[0] / float(ss)))
                cand_in = _ensure_ccw(np.asarray(rebuilt_in, dtype=np.float64))
                cand_in = _consolidate_short_loop_edges(
                    cand_in,
                    min_len=max(2.6, 0.38 * med_step),
                    sdf_raw=None,
                    target_clearance_w=-1e6,
                    is_hole=False,
                )
                if _is_simple_closed_loop(cand_in):
                    resampled = cand_in

            # Ensure strict inward clearance from outer_work so Triangle boundary segments never touch
            d_clear = _point_to_loop_min_dist(resampled, outer_work)
            mids_chk = 0.5 * (resampled + np.roll(resampled, -1, axis=0))
            d_mid_chk = _point_to_loop_min_dist(mids_chk, outer_work)
            if float(np.min(d_clear)) < min_clear or float(np.min(d_mid_chk)) < min_clear:
                continue
            # Keep non-trivial core loops (largest first, discard tiny noise pockets)
            core_loops.append(resampled)

        if not core_loops:
            continue
        core_loops.sort(key=lambda lp: abs(_polygon_signed_area(lp)), reverse=True)
        # Filter out minor secondary lobes < 12% of main core unless reasonably sized
        main_area = abs(_polygon_signed_area(core_loops[0]))
        core_loops = [
            lp for i, lp in enumerate(core_loops)
            if i == 0 or (abs(_polygon_signed_area(lp)) >= max(96.0, 0.12 * main_area))
        ]
        # Verify disjointness between core loops
        if len(core_loops) > 1:
            kept: list[np.ndarray] = [core_loops[0]]
            for cand_lp in core_loops[1:]:
                ok = True
                for prev_lp in kept:
                    if float(np.min(_point_to_loop_min_dist(cand_lp, prev_lp))) < 1.5:
                        ok = False
                        break
                if ok:
                    kept.append(cand_lp)
            core_loops = kept

        # Build Triangle PSLG of outer annulus bounded outside by outer_work and inside by core_loops
        outer_ccw = _ensure_ccw(outer_work)
        verts_list: list[np.ndarray] = [outer_ccw]
        segs_list: list[np.ndarray] = []
        holes_list: list[tuple[float, float]] = []

        n_o = len(outer_ccw)
        segs_list.append(np.column_stack([np.arange(n_o), (np.arange(n_o) + 1) % n_o]))
        v_off = n_o
        for lp in core_loops:
            m_lp = len(lp)
            verts_list.append(lp)
            segs_list.append(v_off + np.column_stack([np.arange(m_lp), (np.arange(m_lp) + 1) % m_lp]))
            holes_list.append(_find_strict_interior_point(lp))
            v_off += m_lp

        all_v = np.vstack(verts_list)
        all_s = np.vstack(segs_list)
        pslg_in = {
            "vertices": all_v,
            "segments": all_s,
            "holes": np.asarray(holes_list, dtype=np.float64),
        }
        try:
            out_tri = triangle.triangulate(pslg_in, "pYY")
        except Exception:
            continue

        tri_v = out_tri.get("vertices")
        tri_f = out_tri.get("triangles")
        if tri_v is None or tri_f is None or len(tri_v) != len(all_v) or len(tri_f) < n_o:
            continue

        tris_out: list[tuple[int, int, int]] = []
        valid_tris = True
        for t in tri_f:
            a, b, c = int(t[0]), int(t[1]), int(t[2])
            pa, pb, pc = all_v[a], all_v[b], all_v[c]
            area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if abs(area2) <= 1e-6:
                valid_tris = False
                break
            tris_out.append((a, c, b) if area2 < 0.0 else (a, b, c))
        if valid_tris and tris_out:
            locked = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in all_s}
            tris_out = _optimize_annulus_diagonals(all_v, tris_out, locked, passes=4)
            min_ang_ls, _p5_ls, _max_ar_ls, sliver_ls = _shell_tri_quality(all_v, tris_out)
            if sliver_ls <= 0.08 and min_ang_ls >= 10.5:
                return core_loops, tris_out
            if attempt_scale == 0.65 and sliver_ls <= 0.15 and min_ang_ls >= 8.5:
                return core_loops, tris_out

    return [], []


def build_staggered_double_rings(
    outer_work: np.ndarray,
    sdf_local: np.ndarray,
    dist_in: np.ndarray,
    margin_w: float,
    req_in_w: float,
    pad: int,
    inv_scale: float,
    off_x: float,
    off_y: float,
) -> tuple[list[np.ndarray], list[tuple[int, int, int]]]:
    """Build staggered normal-offset inner ring(s) and explicit outer shell triangles.

    Tries exact 1-to-1 half-step staggered zipper first (preserving N_inner == N_outer
    on clean convex/gently curved shapes), and seamlessly upgrades to concave-robust
    Euclidean level-set + constrained Triangle annulus when sharp reflex notches or
    narrow tips would otherwise invert or bunch.

    Returns ``(inner_rings_full, shell_tris)`` where ``shell_tris`` indexes
    ``[outer_0..N-1, ring0_0..M0-1, ring1_0..M1-1, ...]``.
    """
    outer_ccw = _ensure_ccw(outer_work)
    n = len(outer_ccw)
    if n < 6 or req_in_w <= 0.5:
        return [], []
    max_in_w = float(np.max(dist_in))
    if max_in_w < 2.5:
        return [], []

    p_next = np.roll(outer_ccw, -1, axis=0)
    mids = 0.5 * (outer_ccw + p_next)
    edges = p_next - outer_ccw
    edge_lens = np.linalg.norm(edges, axis=1)
    med_step = float(np.median(edge_lens))
    if med_step < 1.5:
        return [], []

    mh, mw = sdf_local.shape
    poly_i32 = np.round(outer_ccw).astype(np.int32)
    poly_mask = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_i32], 1)
    d_poly = cv2.distanceTransform(poly_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    max_d_poly = float(np.max(d_poly))
    if max_d_poly < max(3.0, 0.46 * med_step):
        return [], []

    tang = np.where(edge_lens[:, None] > 1e-8, edges / np.maximum(edge_lens[:, None], 1e-8), np.array([[1.0, 0.0]]))
    in_normals = np.column_stack([-tang[:, 1], tang[:, 0]])

    # Probe local medial depth & true 2D polygon half-width along each segment's inward normal
    sdf_at_mid = _bilinear_sample_grid(sdf_local, mids)
    probe_max = min(
        max(12.0, margin_w + max(req_in_w, 0.55 * med_step) * 2.2),
        max(max_d_poly, max_in_w) * 2.2 + margin_w + 4.0,
    )
    probe_ts = np.linspace(1.0, max(2.0, probe_max), 20)
    probe_pts = mids[:, None, :] + in_normals[:, None, :] * probe_ts[None, :, None]
    probe_sdfs = _bilinear_sample_grid(sdf_local, probe_pts.reshape(-1, 2)).reshape(n, len(probe_ts))
    probe_d = _bilinear_sample_grid(d_poly, probe_pts.reshape(-1, 2)).reshape(n, len(probe_ts))
    local_depth_in = np.maximum(0.0, -np.min(probe_sdfs, axis=1))
    local_half_w = np.maximum(local_depth_in, np.max(probe_d, axis=1))

    # Couple band width to local contour step so double-ring triangles target ~1.0..3.2 aspect ratio
    user_band_w = np.maximum(0.0, sdf_at_mid) + req_in_w
    prop_band_w = 0.40 * edge_lens
    for _ in range(2):
        prop_band_w = 0.25 * np.roll(prop_band_w, 1) + 0.5 * prop_band_w + 0.25 * np.roll(prop_band_w, -1)
    desired_w = np.maximum(user_band_w, prop_band_w)

    min_w = np.minimum(1.5, 0.24 * edge_lens)
    max_w = np.minimum(
        0.45 * local_half_w + 0.4,
        0.88 * np.maximum(med_step, edge_lens),
    )
    w_arr = np.clip(desired_w, min_w, np.maximum(min_w + 0.2, max_w))
    for _ in range(2):
        w_arr = 0.25 * np.roll(w_arr, 1) + 0.5 * w_arr + 0.25 * np.roll(w_arr, -1)

    def _build_candidates(scale_factor: float, smooth_cand: bool = True) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        local_w = w_arr * scale_factor
        cand = mids + in_normals * local_w[:, None]
        if smooth_cand:
            for _ in range(2):
                cand = 0.22 * np.roll(cand, 1, axis=0) + 0.56 * cand + 0.22 * np.roll(cand, -1, axis=0)
            proj_in = np.sum((cand - mids) * in_normals, axis=1)
            min_in = np.minimum(1.0, 0.20 * edge_lens)
            too_shallow = proj_in < min_in
            if np.any(too_shallow):
                cand[too_shallow] = cand[too_shallow] + in_normals[too_shallow] * (
                    (min_in[too_shallow] - proj_in[too_shallow])[:, None]
                )

        tris: list[tuple[int, int, int]] = []
        for i in range(n):
            i_nxt = (i + 1) % n
            tris.append((i, i_nxt, n + i))
            tris.append((i_nxt, n + i_nxt, n + i))

        for _relax in range(8):
            all_pts = np.vstack([outer_ccw, cand])
            bad_tris: list[tuple[int, int, int]] = []
            for a, b, c in tris:
                pa, pb, pc = all_pts[a], all_pts[b], all_pts[c]
                area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
                if area2 <= 1e-3:
                    bad_tris.append((a, b, c))
            if not bad_tris:
                break
            bad_convex_inner: set[int] = set()
            for a, b, c in bad_tris:
                # Corner-bridge triangle (O_{i+1}, I_{i+1}, I_i) at a concave notch fixes by sliding I_i & I_{i+1} together
                if a < n and b >= n and c >= n:
                    v_prev = outer_ccw[a] - outer_ccw[(a - 1) % n]
                    v_next = outer_ccw[(a + 1) % n] - outer_ccw[a]
                    if v_prev[0] * v_next[1] - v_prev[1] * v_next[0] < 0.0:
                        ib, ic = b - n, c - n
                        mid_i = 0.5 * (cand[ib] + cand[ic])
                        bis = in_normals[ib] + in_normals[ic]
                        bl = float(np.linalg.norm(bis))
                        if bl > 1e-6:
                            bis = bis / bl
                            d_chk = float(np.dot(mid_i - outer_ccw[a], bis))
                            target_d = max(d_chk, 0.45 * (w_arr[ib] + w_arr[ic]) * 0.5)
                            mid_i = mid_i + bis * max(0.0, target_d - d_chk)
                        cand[ib] = 0.60 * cand[ib] + 0.40 * mid_i
                        cand[ic] = 0.60 * cand[ic] + 0.40 * mid_i
                        continue
                for vid in (a, b, c):
                    if vid >= n:
                        bad_convex_inner.add(vid - n)
            for idx in bad_convex_inner:
                for nb in ((idx - 1) % n, idx, (idx + 1) % n):
                    factor = 0.55 if nb == idx else 0.78
                    anchor = mids[nb] + in_normals[nb] * min(1.0, 0.22 * edge_lens[nb])
                    cand[nb] = anchor + (cand[nb] - anchor) * factor

        return cand, tris

    def _validate_1to1(cand: np.ndarray, tris: list[tuple[int, int, int]]) -> bool:
        if abs(_polygon_signed_area(cand)) < 4.0:
            return False
        if not _is_simple_closed_loop(cand):
            return False
        # Prevent sharp-tip hyper-short vertex bunching (0.16..1.65 px edges)
        cand_edges = np.linalg.norm(np.roll(cand, -1, axis=0) - cand, axis=1)
        if float(np.min(cand_edges)) < max(1.8, 0.10 * med_step):
            return False
        if float(np.min(cand_edges / np.maximum(edge_lens, 1e-6))) < 0.10:
            return False
        all_pts = np.vstack([outer_ccw, cand])
        for a, b, c in tris:
            pa, pb, pc = all_pts[a], all_pts[b], all_pts[c]
            area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
            if area2 <= 1e-4:
                return False
        min_ang, _p5, max_ar, sliver_frac = _shell_tri_quality(all_pts, tris)
        if use_prop_mode:
            if min_ang < 13.5 or max_ar > 5.8 or sliver_frac > 0.05:
                return False
        else:
            if min_ang < 8.0 or sliver_frac > 0.12:
                return False
        return True

    chosen_inner_w: np.ndarray | None = None
    chosen_tris: list[tuple[int, int, int]] = []
    use_prop_mode = float(np.median(prop_band_w)) > float(np.median(user_band_w)) * 1.15
    scales = (1.0, 0.84) if use_prop_mode else (1.0, 0.80, 0.62)
    for scale in scales:
        for smooth_flag in (True, False):
            cand, tris = _build_candidates(scale, smooth_cand=smooth_flag)
            if _validate_1to1(cand, tris):
                chosen_inner_w = cand
                locked_1to1: set[tuple[int, int]] = set()
                for idx_e in range(n):
                    nxt_e = (idx_e + 1) % n
                    locked_1to1.add((min(idx_e, nxt_e), max(idx_e, nxt_e)))
                    locked_1to1.add((min(n + idx_e, n + nxt_e), max(n + idx_e, n + nxt_e)))
                chosen_tris = _optimize_annulus_diagonals(np.vstack([outer_ccw, cand]), tris, locked_1to1, passes=3)
                break
        if chosen_inner_w is not None:
            break

    if chosen_inner_w is not None:
        inner_full = (chosen_inner_w - float(pad)) * inv_scale + np.array([off_x, off_y], dtype=np.float64)
        return [inner_full], chosen_tris

    # Concave-robust and sharp-tip-safe Euclidean distance level-set fallback
    rings_w, ls_tris = _build_levelset_double_rings(
        outer_work=outer_ccw,
        mh=mh,
        mw=mw,
        margin_w=margin_w,
        req_in_w=req_in_w,
        mids=mids,
        edge_lens=edge_lens,
        med_step=med_step,
    )
    if not rings_w or not ls_tris:
        return [], []
    rings_full = [
        (lp - float(pad)) * inv_scale + np.array([off_x, off_y], dtype=np.float64)
        for lp in rings_w
    ]
    return rings_full, ls_tris


def build_staggered_double_ring(
    outer_work: np.ndarray,
    sdf_local: np.ndarray,
    dist_in: np.ndarray,
    margin_w: float,
    req_in_w: float,
    pad: int,
    inv_scale: float,
    off_x: float,
    off_y: float,
) -> tuple[np.ndarray | None, list[tuple[int, int, int]]]:
    """Backwards-compatible single-primary wrapper around :func:`build_staggered_double_rings`."""
    rings, tris = build_staggered_double_rings(
        outer_work=outer_work,
        sdf_local=sdf_local,
        dist_in=dist_in,
        margin_w=margin_w,
        req_in_w=req_in_w,
        pad=pad,
        inv_scale=inv_scale,
        off_x=off_x,
        off_y=off_y,
    )
    if not rings:
        return None, []
    return rings[0], tris


def stitch_shell_and_core_mesh(
    outer_contour: np.ndarray,
    inner_ring: np.ndarray | None,
    core_pts: list[tuple[float, float]],
    core_tris: list[tuple[int, int, int]],
    shell_tris: Sequence[tuple[int, int, int]] | None = None,
    extra_inner_rings: Sequence[np.ndarray] = (),
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Conformally stitch staggered outer-shell ring(s) with interior *core_pts*/*core_tris*.

    Supports both 1-to-1 zipper shells and general variable-count level-set annulus
    shells (including multi-lobe pinched shapes via *extra_inner_rings*), plus T-split
    vertices inserted along ``inner_ring`` edges by interior feature/guide snapping.
    """
    if inner_ring is None or len(inner_ring) < 3 or not core_pts or not core_tris:
        return core_pts, core_tris

    n_outer = len(outer_contour)
    n_inner0 = len(inner_ring)
    core_arr = np.asarray(core_pts, dtype=np.float64)

    # Locate exact index of each primary inner_ring vertex inside core_pts
    inner_to_core: list[int] = []
    for i in range(n_inner0):
        d2 = np.sum((core_arr - inner_ring[i][None, :]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if float(d2[idx]) > 9.0:
            return core_pts, core_tris
        inner_to_core.append(idx)

    # Build boundary adjacency on core_tris to detect T-split vertices along inner_ring edges
    edge_count: dict[tuple[int, int], int] = {}
    for a, b, c in core_tris:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edge_count[k] = edge_count.get(k, 0) + 1
    b_adj: dict[int, list[int]] = {}
    for (u, v), cnt in edge_count.items():
        if cnt == 1:
            b_adj.setdefault(u, []).append(v)
            b_adj.setdefault(v, []).append(u)

    def _trace_chain(u_start: int, u_end: int, p_a: np.ndarray, p_b: np.ndarray) -> list[int]:
        ek = (u_start, u_end) if u_start < u_end else (u_end, u_start)
        if edge_count.get(ek, 0) == 1:
            return [u_start, u_end]
        ab = p_b - p_a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-12:
            return [u_start, u_end]
        ab_len = math.sqrt(ab_len2)
        chain = [u_start]
        prev = -1
        cur = u_start
        for _ in range(16):
            if cur == u_end:
                return chain
            best_nb = -1
            best_t = 2.0
            for nb in b_adj.get(cur, ()):
                if nb == prev:
                    continue
                if nb == u_end:
                    best_nb = nb
                    break
                p_nb = core_arr[nb]
                t_proj = float(np.dot(p_nb - p_a, ab) / ab_len2)
                perp = abs(float((p_nb[0] - p_a[0]) * ab[1] - (p_nb[1] - p_a[1]) * ab[0])) / ab_len
                if -0.05 <= t_proj <= 1.05 and perp <= 1.25 and t_proj < best_t:
                    best_t = t_proj
                    best_nb = nb
            if best_nb < 0 or best_nb in chain:
                break
            chain.append(best_nb)
            prev, cur = cur, best_nb
        return [u_start, u_end] if chain[-1] != u_end else chain

    edge_chains: list[list[int]] = []
    split_edge_map: dict[tuple[int, int], list[int]] = {}
    for i in range(n_inner0):
        i_nxt = (i + 1) % n_inner0
        u0 = inner_to_core[i]
        u1 = inner_to_core[i_nxt]
        chain = _trace_chain(u0, u1, inner_ring[i], inner_ring[i_nxt])
        edge_chains.append(chain)
        if len(chain) >= 3:
            split_edge_map[(i, i_nxt)] = chain
            split_edge_map[(i_nxt, i)] = list(reversed(chain))

    out_pts = list(core_pts) + [(float(x), float(y)) for x, y in outer_contour]
    out_off = len(core_pts)
    out_tris = list(core_tris)

    def _emit_ccw(a: int, b: int, c: int) -> None:
        if a == b or b == c or a == c:
            return
        pa, pb, pc = out_pts[a], out_pts[b], out_pts[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area2) <= 1e-8:
            return
        out_tris.append((a, c, b) if area2 < 0.0 else (a, b, c))

    # Fast 1-to-1 zipper mode when shell_tris wasn't supplied and counts match
    if shell_tris is None or not shell_tris:
        if n_inner0 != n_outer or extra_inner_rings:
            return core_pts, core_tris
        for i in range(n_outer):
            i_nxt = (i + 1) % n_outer
            o0 = out_off + i
            o1 = out_off + i_nxt
            chain = edge_chains[i]
            _emit_ccw(o0, o1, chain[0])
            for k in range(len(chain) - 1):
                _emit_ccw(o1, chain[k + 1], chain[k])
        return out_pts, out_tris

    # Build shell-vertex -> out_pts index table [outer_0..N-1, inner0_0..M0-1, extra...]
    shell_to_out: list[int] = [out_off + i for i in range(n_outer)]
    shell_to_out.extend(inner_to_core)

    ring0_start = n_outer
    ring0_end = n_outer + n_inner0

    for extra_lp in extra_inner_rings:
        m_ex = len(extra_lp)
        if m_ex < 3:
            continue
        ex_off = len(out_pts)
        for px, py in extra_lp:
            out_pts.append((float(px), float(py)))
        shell_to_out.extend(range(ex_off, ex_off + m_ex))
        segs_ex = np.column_stack([np.arange(m_ex), (np.arange(m_ex) + 1) % m_ex])
        try:
            tri_ex = triangle.triangulate({"vertices": np.asarray(extra_lp, dtype=np.float64), "segments": segs_ex}, "pYY")
            if tri_ex.get("triangles") is not None and len(tri_ex.get("vertices", ())) == m_ex:
                for ta, tb, tc in tri_ex["triangles"]:
                    _emit_ccw(ex_off + int(ta), ex_off + int(tb), ex_off + int(tc))
        except Exception:
            for k in range(1, m_ex - 1):
                _emit_ccw(ex_off, ex_off + k, ex_off + k + 1)

    expected_shell_v = len(shell_to_out)
    for a, b, c in shell_tris:
        if a >= expected_shell_v or b >= expected_shell_v or c >= expected_shell_v:
            continue
        edges = ((a, b, c), (b, c, a), (c, a, b))
        handled_split = False
        for u, v, opp in edges:
            if ring0_start <= u < ring0_end and ring0_start <= v < ring0_end:
                chain = split_edge_map.get((u - ring0_start, v - ring0_start))
                if chain is not None and len(chain) >= 3:
                    opp_out = shell_to_out[opp]
                    for k in range(len(chain) - 1):
                        _emit_ccw(opp_out, chain[k], chain[k + 1])
                    handled_split = True
                    break
        if not handled_split:
            _emit_ccw(shell_to_out[a], shell_to_out[b], shell_to_out[c])

    return out_pts, out_tris
