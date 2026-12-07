"""Topology Mode: Multi-track Strand / Spine Ladder mesh generator for hair & ribbons."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .alpha_envelope import EnvelopeResult, IslandEnvelope
from .params import MesherParams
from .rgb_features import _zhang_suen_thinning


def _longest_skeleton_path(skel: np.ndarray) -> np.ndarray:
    """Extract the longest geodesic path (diameter) of an 8-connected skeleton mask."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 2:
        return np.column_stack([xs, ys]).astype(np.float64)

    nodes = list(zip(xs.tolist(), ys.tolist()))
    node_set = set(nodes)
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in nodes:
        adj[(x, y)] = [(x + dx, y + dy) for dx, dy in offsets if (x + dx, y + dy) in node_set]

    def bfs_farthest(start: tuple[int, int]) -> tuple[tuple[int, int], dict[tuple[int, int], tuple[int, int] | None]]:
        dist: dict[tuple[int, int], float] = {start: 0.0}
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        q: deque[tuple[int, int]] = deque([start])
        farthest = start
        max_d = 0.0
        while q:
            u = q.popleft()
            du = dist[u]
            if du > max_d:
                max_d = du
                farthest = u
            for v in adj.get(u, ()):
                step = 1.41421356 if (v[0] != u[0] and v[1] != u[1]) else 1.0
                nd = du + step
                if v not in dist or nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    q.append(v)
        return farthest, parent

    visited: set[tuple[int, int]] = set()
    best_comp_start = nodes[0]
    best_comp_size = 0
    for n in nodes:
        if n in visited:
            continue
        comp: list[tuple[int, int]] = []
        q = deque([n])
        visited.add(n)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj.get(u, ()):
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) > best_comp_size:
            best_comp_size = len(comp)
            best_comp_start = comp[0]

    end_a, _ = bfs_farthest(best_comp_start)
    end_b, parents = bfs_farthest(end_a)

    path: list[tuple[int, int]] = []
    curr: tuple[int, int] | None = end_b
    while curr is not None:
        path.append(curr)
        curr = parents.get(curr)
    path.reverse()
    return np.array(path, dtype=np.float64)


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _resample_open_curve_by_count(pts: np.ndarray, n_samples: int) -> np.ndarray:
    if len(pts) < 2:
        return pts
    diffs = np.diff(pts, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    ts = np.linspace(0.0, total, max(3, n_samples))
    return np.column_stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])])


def _smooth_open_curve(pts: np.ndarray, passes: int = 6) -> np.ndarray:
    if len(pts) < 4:
        return pts
    out = pts.copy()
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = nxt
    return out


def _ray_polygon_exit_dist(
    origin: np.ndarray,
    direction: np.ndarray,
    poly: np.ndarray,
    max_dist: float,
) -> float | None:
    """Vectorized ray-polygon intersection returning nearest hit distance within max_dist."""
    if len(poly) < 3:
        return None
    a = poly
    b = np.roll(poly, -1, axis=0)
    seg = b - a
    dx, dy = float(direction[0]), float(direction[1])
    denom = dx * seg[:, 1] - dy * seg[:, 0]
    valid = np.abs(denom) >= 1e-9
    if not np.any(valid):
        return None
    qp = a[valid] - origin[None, :]
    d_val = denom[valid]
    s_val = seg[valid]
    t = (qp[:, 0] * s_val[:, 1] - qp[:, 1] * s_val[:, 0]) / d_val
    u = (qp[:, 0] * dy - qp[:, 1] * dx) / d_val
    hits = (t > 0.0) & (t <= max_dist) & (u >= -1e-4) & (u <= 1.0 + 1e-4)
    if not np.any(hits):
        return None
    return float(np.min(t[hits]))


def _fallback_pca_spine(poly_full: np.ndarray) -> np.ndarray:
    mean = np.mean(poly_full, axis=0)
    centered = poly_full - mean
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    proj = centered @ axis
    return np.vstack([mean + float(proj.min()) * axis, mean + float(proj.max()) * axis])


def _extend_spine_to_contour(spine: np.ndarray, poly: np.ndarray, max_ext: float) -> np.ndarray:
    if len(spine) < 2:
        return spine
    out = spine.copy()
    d_start = spine[0] - spine[min(3, len(spine) - 1)]
    ns = float(np.linalg.norm(d_start))
    if ns > 1e-5:
        t_s = _ray_polygon_exit_dist(spine[0], d_start / ns, poly, max_ext)
        if t_s is not None:
            out = np.vstack([spine[0] + (t_s + 1.0) * (d_start / ns), out])
    d_end = spine[-1] - spine[max(0, len(spine) - 4)]
    ne = float(np.linalg.norm(d_end))
    if ne > 1e-5:
        t_e = _ray_polygon_exit_dist(spine[-1], d_end / ne, poly, max_ext)
        if t_e is not None:
            out = np.vstack([out, spine[-1] + (t_e + 1.0) * (d_end / ne)])
    return out


def _generate_component_strand(
    outer_poly: np.ndarray,
    envelope: EnvelopeResult,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate a spacious, multi-track flow-aligned strand mesh for one component."""
    ws = envelope.work_scale
    inv_s = 1.0 / ws
    pad = envelope.pad
    mh, mw = envelope.envelope_mask_padded.shape

    poly_w = np.round(outer_poly * ws + pad).astype(np.int32)
    x0 = max(0, int(poly_w[:, 0].min()) - 2)
    y0 = max(0, int(poly_w[:, 1].min()) - 2)
    x1 = min(mw, int(poly_w[:, 0].max()) + 3)
    y1 = min(mh, int(poly_w[:, 1].max()) + 3)
    cw, ch = max(4, x1 - x0), max(4, y1 - y0)

    # Downsample to <= 512 px for clean burr-free skeletonization
    ds = max(1, int(max(cw, ch) // 512))
    sw, sh = max(4, cw // ds), max(4, ch // ds)
    comp_small = np.zeros((sh, sw), dtype=np.uint8)
    poly_small = np.round((poly_w - np.array([x0, y0])) / float(ds)).astype(np.int32)
    cv2.fillPoly(comp_small, [poly_small], 1)

    skel = _zhang_suen_thinning(comp_small > 0)
    raw_spine_small = _longest_skeleton_path(skel)
    if len(raw_spine_small) >= 4:
        spine_full = (raw_spine_small * float(ds) + np.array([float(x0 - pad), float(y0 - pad)])) * inv_s
    else:
        spine_full = _fallback_pca_spine(outer_poly)

    bbox_diag = float(
        math.hypot(
            outer_poly[:, 0].max() - outer_poly[:, 0].min(),
            outer_poly[:, 1].max() - outer_poly[:, 1].min(),
        )
    )
    spine_ext = _extend_spine_to_contour(spine_full, outer_poly, max_ext=bbox_diag * 0.5)
    spine_dense = _resample_open_curve_by_count(spine_ext, n_samples=64)
    spine_smooth = _smooth_open_curve(spine_dense, passes=8)
    spine_smooth[0] = spine_ext[0]
    spine_smooth[-1] = spine_ext[-1]

    spine_len = _polyline_length(spine_smooth)
    max_ray = max(32.0, bbox_diag * 0.65)

    # Probe median half-width to choose balanced aspect-ratio-aware segments
    probe_pts = _resample_open_curve_by_count(spine_smooth, 11)
    probe_widths: list[float] = []
    for k in range(1, len(probe_pts) - 1):
        tang = probe_pts[k + 1] - probe_pts[k - 1]
        tl = float(np.linalg.norm(tang))
        if tl < 1e-5:
            continue
        tang /= tl
        nrm = np.array([-tang[1], tang[0]])
        dl = _ray_polygon_exit_dist(probe_pts[k], nrm, outer_poly, max_ray) or 8.0
        dr = _ray_polygon_exit_dist(probe_pts[k], -nrm, outer_poly, max_ray) or 8.0
        probe_widths.append(dl + dr)
    med_width = float(np.median(probe_widths)) if probe_widths else max(16.0, spine_len * 0.1)

    density = max(0.25, float(params.density_scale))
    rung_step = max(4.0, float(params.strand_rung_spacing_px) / density)
    if params.strand_segments > 0:
        n_st = max(4, params.strand_segments + 1)
    elif params.auto_spacing:
        # Adaptive sparse rungs: ~6 to 26 segments scaled by both length and strand width
        target_step = max(rung_step, (med_width * 0.85) / density, (spine_len / 24.0) / density)
        n_seg = max(5, min(36, int(round(spine_len / max(6.0, target_step)))))
        n_st = n_seg + 1
    else:
        n_seg = max(4, min(60, int(round(spine_len / max(4.0, rung_step)))))
        n_st = n_seg + 1

    stations = _resample_open_curve_by_count(spine_smooth, n_samples=n_st)
    step_len = spine_len / max(1, n_st - 1)

    # Insert subtle shoulder stations near ends if strand_tip_cap == "pointed" so tips cover smoothly
    t_start = stations[1] - stations[0]
    t_end = stations[-1] - stations[-2]
    ns_t = float(np.linalg.norm(t_start))
    ne_t = float(np.linalg.norm(t_end))
    # Extend tips outward slightly to wrap rounded ends
    tip_ext = max(2.5, min(12.0, med_width * 0.04))
    if envelope.outer_rim_active:
        tip_ext = max(tip_ext, params.outer_margin_px * 0.6)
    if ns_t > 1e-5:
        stations[0] = stations[0] - (t_start / ns_t) * tip_ext
    if ne_t > 1e-5:
        stations[-1] = stations[-1] + (t_end / ne_t) * tip_ext

    # Compute tangents, normals, and raw left/right distances
    tangents = np.zeros((n_st, 2), dtype=np.float64)
    normals = np.zeros((n_st, 2), dtype=np.float64)
    d_left = np.zeros(n_st, dtype=np.float64)
    d_right = np.zeros(n_st, dtype=np.float64)

    for i in range(n_st):
        if i == 0:
            t = stations[1] - stations[0]
        elif i == n_st - 1:
            t = stations[-1] - stations[-2]
        else:
            t = stations[i + 1] - stations[i - 1]
        tl = float(np.linalg.norm(t))
        t = (t / tl) if tl > 1e-6 else np.array([1.0, 0.0])
        nrm = np.array([-t[1], t[0]])
        tangents[i] = t
        normals[i] = nrm

        if i == 0 or i == n_st - 1:
            probe_off1 = tip_ext + min(12.0, step_len * 0.12)
            probe_off2 = tip_ext + min(24.0, max(8.0, step_len * 0.25))
            probe1 = stations[i] + (t * probe_off1 if i == 0 else -t * probe_off1)
            probe2 = stations[i] + (t * probe_off2 if i == 0 else -t * probe_off2)
            dl1 = _ray_polygon_exit_dist(probe1, nrm, outer_poly, max_ray) or 0.0
            dr1 = _ray_polygon_exit_dist(probe1, -nrm, outer_poly, max_ray) or 0.0
            dl2 = _ray_polygon_exit_dist(probe2, nrm, outer_poly, max_ray) or 0.0
            dr2 = _ray_polygon_exit_dist(probe2, -nrm, outer_poly, max_ray) or 0.0
            d_left[i] = max(3.5, dl1, dl2)
            d_right[i] = max(3.5, dr1, dr2)
        else:
            dl = _ray_polygon_exit_dist(stations[i], nrm, outer_poly, max_ray)
            dr = _ray_polygon_exit_dist(stations[i], -nrm, outer_poly, max_ray)
            fallback_r = max(4.0, med_width * 0.45)
            d_left[i] = max(3.5, dl if dl is not None else fallback_r)
            d_right[i] = max(3.5, dr if dr is not None else fallback_r)

    # Smooth half-widths slightly and add chord-sag allowance so straight rungs cover convex curves
    sag_margin = max(3.0, min(14.0, 0.035 * step_len))
    if n_st >= 5:
        for arr in (d_left, d_right):
            raw = arr.copy()
            sm = arr.copy()
            sm[1:-1] = 0.25 * arr[:-2] + 0.5 * arr[1:-1] + 0.25 * arr[2:]
            arr[1:-1] = np.maximum(raw[1:-1], sm[1:-1]) + sag_margin
        d_left[0] = d_left[0] + sag_margin
        d_right[0] = d_right[0] + sag_margin
        d_left[-1] = d_left[-1] + sag_margin
        d_right[-1] = d_right[-1] + sag_margin

    # Prevent oversized ray hits on sudden side spikes
    width_cap = max(med_width * 1.9, step_len * 2.5)
    d_left = np.minimum(d_left, width_cap)
    d_right = np.minimum(d_right, width_cap)

    left_pts = [stations[i] + normals[i] * d_left[i] for i in range(n_st)]
    right_pts = [stations[i] - normals[i] * d_right[i] for i in range(n_st)]

    # Monotonic advancement along tangent to prevent crossed rungs on sharp bends
    min_adv = 0.22 * step_len
    for side in (left_pts, right_pts):
        for i in range(1, n_st - 1):
            delta = side[i] - side[i - 1]
            proj = float(np.dot(delta, tangents[i]))
            if proj < min_adv:
                side[i] = side[i] + tangents[i] * (min_adv - proj)

    n_tracks = 0 if not params.strand_centerline else int(params.strand_tracks)
    n_cols = n_tracks + 2  # L, interior track 1..K, R

    # Detect whether start/end tips are genuinely tapered (< 0.35 * med_width) vs flat/blunt
    start_blunt = (
        params.strand_tip_cap == "blunt"
        or (d_left[0] + d_right[0]) >= 0.35 * med_width
    )
    end_blunt = (
        params.strand_tip_cap == "blunt"
        or (d_left[-1] + d_right[-1]) >= 0.35 * med_width
    )

    points: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []

    def add_pt(p: np.ndarray) -> int:
        idx = len(points)
        points.append((float(p[0]), float(p[1])))
        return idx

    def add_tri(a: int, b: int, c: int) -> None:
        pa, pb, pc = points[a], points[b], points[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area2) <= 1e-6:
            return
        triangles.append((a, c, b) if area2 < 0.0 else (a, b, c))

    rung_vids: list[list[int]] = []
    for i in range(n_st):
        is_pointed = (i == 0 and not start_blunt) or (i == n_st - 1 and not end_blunt)
        if is_pointed:
            tip_id = add_pt(stations[i])
            rung_vids.append([tip_id])
        else:
            row_ids: list[int] = []
            for j in range(n_cols):
                t = j / float(n_cols - 1)
                pt = left_pts[i] * (1.0 - t) + right_pts[i] * t
                row_ids.append(add_pt(pt))
            rung_vids.append(row_ids)

    for i in range(n_st - 1):
        r0 = rung_vids[i]
        r1 = rung_vids[i + 1]
        if len(r0) == 1 and len(r1) > 1:
            tip = r0[0]
            for j in range(len(r1) - 1):
                add_tri(tip, r1[j], r1[j + 1])
        elif len(r1) == 1 and len(r0) > 1:
            tip = r1[0]
            for j in range(len(r0) - 1):
                add_tri(r0[j], tip, r0[j + 1])
        elif len(r0) == len(r1) and len(r0) >= 2:
            for j in range(len(r0) - 1):
                a, b = r0[j], r0[j + 1]
                c, d = r1[j], r1[j + 1]
                # Split quad along shorter diagonal for best interior angles
                pa, pb, pc, pd = np.array(points[a]), np.array(points[b]), np.array(points[c]), np.array(points[d])
                if float(np.linalg.norm(pa - pd)) <= float(np.linalg.norm(pb - pc)):
                    add_tri(a, b, d)
                    add_tri(a, d, c)
                else:
                    add_tri(a, b, c)
                    add_tri(b, d, c)

    return points, triangles


def generate_strand_mesh(
    envelope: EnvelopeResult,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate multi-track Strand/Spine ladder topology across all outer contour components."""
    all_pts: list[tuple[float, float]] = []
    all_tris: list[tuple[int, int, int]] = []

    for outer_poly in envelope.outer_contours:
        pts, tris = _generate_component_strand(outer_poly, envelope, params)
        offset = len(all_pts)
        all_pts.extend(pts)
        for a, b, c in tris:
            all_tris.append((a + offset, b + offset, c + offset))

    return all_pts, all_tris


def generate_strand_for_island(
    island: IslandEnvelope,
    params: MesherParams,
    guide_lines: list[list[tuple[float, float]]] | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate flow-aligned strand tracks strictly inside intact smooth shell (0% flat-top clipping)."""
    from .contour_smooth import stitch_shell_and_core_mesh
    from .minimal_core import generate_minimal_core_island
    from .planar_bridge import generate_slender_tracks_interior

    if guide_lines:
        return generate_minimal_core_island(island, params, guide_lines=guide_lines)

    c_pts, c_tris = generate_slender_tracks_interior(island, params)
    if island.inner_ring is not None and island.shell_tris:
        pts, tris = stitch_shell_and_core_mesh(
            island.outer_contour,
            island.inner_ring,
            c_pts,
            c_tris,
            shell_tris=island.shell_tris,
            extra_inner_rings=island.extra_inner_rings,
        )
    else:
        pts, tris = c_pts, c_tris

    if len(pts) >= 3 and len(tris) >= 1:
        return pts, tris

    return generate_minimal_core_island(island, params, guide_lines=[])
