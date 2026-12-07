"""Structured interior topology & planar strip-bridging engine (Upgrades 2, 3, and 4).

Implements:
- Topological Chordal Axis extraction from constrained boundary triangulations
- Blob concentric staggered rings & single-pole radial fan (for soft/solid round islands)
- Curvature-adaptive sparse medial spine ("core") & flow-aligned multi-track strips
  strictly inside the intact smooth outer shell (zero flat-top clipping, zero cross-wall edges)
- Auto-texture feature-line cleaning + tangential dangling-endpoint extension/bridging
  to close compartments (eliminating starburst radiation)
- Freehand guide-line Catmull-Rom smoothing, endpoint snapping, staggered resampling,
  and compartment-aware strip triangulation (zero random interior scatter inside strips)
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import triangle as tr

from .alpha_envelope import EnvelopeResult, IslandEnvelope, _bilinear_sample
from .contour_smooth import _ensure_ccw, _polygon_signed_area, stitch_shell_and_core_mesh
from .macro_texture import _dp_open
from .params import MesherParams
from .pslg_noding import PslgData, _point_to_segment_projection, _segment_intersection, build_pslg


@dataclass
class ChordalAxisResult:
    """Topological chordal-axis parameterization of a simple closed contour."""

    axis_pts: np.ndarray  # (M, 2) smooth interior spine from root to tip
    width_profile: np.ndarray  # (M,) estimated local full width at each axis vertex
    left_wall: np.ndarray  # (L, 2) ordered CCW/directed boundary along left side (root->tip)
    right_wall: np.ndarray  # (R, 2) ordered boundary along right side (root->tip)
    root_cap: np.ndarray  # (C0, 2) boundary vertices capping root end
    tip_cap: np.ndarray  # (C1, 2) boundary vertices capping tip end


def _point_in_poly_dist(pt: tuple[float, float], poly: np.ndarray) -> float:
    return float(cv2.pointPolygonTest(poly.astype(np.float32), pt, True))


def _poly_perimeter(pts: np.ndarray, closed: bool = True) -> float:
    if len(pts) < 2:
        return 0.0
    arr = np.vstack([pts, pts[0:1]]) if closed else pts
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))


def _resample_open_curve(pts: np.ndarray, n_samples: int) -> np.ndarray:
    if len(pts) < 2 or n_samples < 2:
        return pts
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(segs))
    if total < 1e-6:
        return pts[:1]
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    ts = np.linspace(0.0, total, n_samples)
    return np.column_stack([np.interp(ts, cum, pts[:, 0]), np.interp(ts, cum, pts[:, 1])])


def _smooth_open_curve(pts: np.ndarray, passes: int = 4) -> np.ndarray:
    if len(pts) < 4:
        return pts.copy()
    cur = pts.copy()
    for _ in range(passes):
        nxt = cur.copy()
        nxt[1:-1] = 0.25 * cur[:-2] + 0.5 * cur[1:-1] + 0.25 * cur[2:]
        cur = nxt
    return cur


def _triangulate_raw(
    vertices: np.ndarray,
    segments: np.ndarray,
    holes: np.ndarray | None = None,
    min_angle_deg: float = 0.0,
    steiner_cap: int | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    tri_in: dict[str, object] = {
        "vertices": np.asarray(vertices, dtype=np.float64),
        "segments": np.asarray(segments, dtype=np.int32),
    }
    if holes is not None and len(holes) > 0:
        tri_in["holes"] = np.asarray(holes, dtype=np.float64)

    if min_angle_deg >= 10.0:
        s_flag = f"S{int(steiner_cap)}" if steiner_cap is not None and steiner_cap > 0 else ""
        opts = f"pq{min(33.0, float(min_angle_deg)):.2f}{s_flag}"
    else:
        opts = "p"

    try:
        res = tr.triangulate(tri_in, opts)
    except Exception:
        res = tr.triangulate(tri_in, "p")

    if "triangles" not in res or len(res["triangles"]) == 0:
        res = tr.triangulate(tri_in, "p")

    out_v = np.asarray(res["vertices"], dtype=np.float64)
    out_t = np.asarray(res["triangles"], dtype=np.int32)
    if len(out_t) == 0:
        return [], []

    used = np.unique(out_t.ravel())
    remap = np.full(len(out_v), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    compact_v = out_v[used]
    compact_t = remap[out_t]

    points = [(float(x), float(y)) for x, y in compact_v]
    triangles: list[tuple[int, int, int]] = []
    for i0, i1, i2 in compact_t.tolist():
        p0, p1, p2 = points[i0], points[i1], points[i2]
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area2) <= 1e-8:
            continue
        triangles.append((i0, c, b) if False else ((i0, i2, i1) if area2 < 0.0 else (i0, i1, i2)))
    return points, triangles


def _optimize_quad_diagonals_strip(
    pts: Sequence[tuple[float, float]],
    tris: list[tuple[int, int, int]],
    locked_edges: set[tuple[int, int]] | None = None,
    passes: int = 3,
) -> list[tuple[int, int, int]]:
    """Flip non-locked interior diagonals locally when doing so strictly improves min-angle."""
    if len(tris) < 2:
        return tris
    locked = locked_edges or set()
    pts_arr = np.asarray(pts, dtype=np.float64)
    cur_tris = [tuple(t) for t in tris]

    def _tri_min_angle(a: int, b: int, c: int) -> float:
        pa, pb, pc = pts_arr[a], pts_arr[b], pts_arr[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if area2 <= 1e-7:
            return -1.0
        e0 = float(np.linalg.norm(pb - pa))
        e1 = float(np.linalg.norm(pc - pb))
        e2 = float(np.linalg.norm(pa - pc))
        if min(e0, e1, e2) <= 1e-7:
            return -1.0
        c0 = max(-1.0, min(1.0, (e0 * e0 + e2 * e2 - e1 * e1) / (2.0 * e0 * e2)))
        c1 = max(-1.0, min(1.0, (e0 * e0 + e1 * e1 - e2 * e2) / (2.0 * e0 * e1)))
        c2 = max(-1.0, min(1.0, (e1 * e1 + e2 * e2 - e0 * e0) / (2.0 * e1 * e2)))
        return min(math.acos(c0), math.acos(c1), math.acos(c2))

    for _ in range(passes):
        edge_to_tris: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for ti, (a, b, c) in enumerate(cur_tris):
            for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                k = (u, v) if u < v else (v, u)
                edge_to_tris[k].append((ti, opp))

        flipped_any = False
        used_t: set[int] = set()
        for (u, v), owners in edge_to_tris.items():
            if len(owners) != 2 or (u, v) in locked:
                continue
            (t0, w0), (t1, w1) = owners
            if t0 in used_t or t1 in used_t or w0 == w1:
                continue

            # Determine exact directed half-edge orientation in t0:
            # Make (du, dv, w0) match t0's CCW winding so w0 is strictly on the LEFT of du->dv.
            a0, b0, c0 = cur_tris[t0]
            if (a0 == u and b0 == v) or (b0 == u and c0 == v) or (c0 == u and a0 == v):
                du, dv = u, v
            else:
                du, dv = v, u

            # Verify t1 has opposite directed edge (dv -> du), meaning w1 is on the RIGHT of du->dv
            a1, b1, c1 = cur_tris[t1]
            if not ((a1 == dv and b1 == du) or (b1 == dv and c1 == du) or (c1 == dv and a1 == du)):
                continue

            # The ONLY non-overlapping CCW split across diagonal (w0, w1) is (du, w1, w0) and (dv, w0, w1).
            # If either triangle has non-positive signed area, the quad is concave/degenerate -> MUST NOT flip!
            cand_a = (du, w1, w0)
            cand_b = (dv, w0, w1)
            p_du, p_dv, p_w0, p_w1 = pts_arr[du], pts_arr[dv], pts_arr[w0], pts_arr[w1]
            area_a = (p_w1[0] - p_du[0]) * (p_w0[1] - p_du[1]) - (p_w1[1] - p_du[1]) * (p_w0[0] - p_du[0])
            area_b = (p_w0[0] - p_dv[0]) * (p_w1[1] - p_dv[1]) - (p_w0[1] - p_dv[1]) * (p_w1[0] - p_dv[0])
            if area_a <= 1e-5 or area_b <= 1e-5:
                continue

            old_score = min(_tri_min_angle(*cur_tris[t0]), _tri_min_angle(*cur_tris[t1]))
            new_score = min(_tri_min_angle(*cand_a), _tri_min_angle(*cand_b))
            if new_score > old_score + 0.02:
                cur_tris[t0] = cand_a
                cur_tris[t1] = cand_b
                used_t.add(t0)
                used_t.add(t1)
                flipped_any = True
        if not flipped_any:
            break
    return cur_tris


# ---------------------------------------------------------------------------
# 1. Topological Chordal Axis Extraction
# ---------------------------------------------------------------------------

def extract_chordal_axis(
    poly_ccw: np.ndarray,
    sdf_raw: np.ndarray | None = None,
    pad: int = 0,
    work_scale: float = 1.0,
    off_xy: tuple[float, float] = (0.0, 0.0),
) -> ChordalAxisResult | None:
    """Extract a clean topological chordal axis and left/right wall pairing for *poly_ccw*."""
    poly = _ensure_ccw(np.asarray(poly_ccw, dtype=np.float64))
    n = len(poly)
    if n < 6:
        return None

    segs = np.column_stack([np.arange(n, dtype=np.int32), (np.arange(n, dtype=np.int32) + 1) % n])
    res = tr.triangulate({"vertices": poly, "segments": segs}, "p")
    if "triangles" not in res or len(res["triangles"]) < 2:
        return None
    tris = np.asarray(res["triangles"], dtype=np.int32)
    verts = np.asarray(res["vertices"], dtype=np.float64)
    if len(verts) != n:
        # Should never happen for simple polygon with "p", guard safely
        poly = verts

    n_tris = len(tris)
    # Build edge -> incident triangles
    edge_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(tris.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edge_tris[k].append(ti)

    dual_adj: dict[int, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for (u, v), owners in edge_tris.items():
        if len(owners) == 2:
            t0, t1 = owners
            dual_adj[t0].append((t1, (u, v)))
            dual_adj[t1].append((t0, (u, v)))

    # Dual graph on a simple polygon is a tree! Find longest weighted geodesic path (diameter)
    centroids = np.mean(poly[tris], axis=1)

    def _farthest(start_t: int) -> tuple[int, dict[int, tuple[int, tuple[int, int]] | None], dict[int, float]]:
        dist: dict[int, float] = {start_t: 0.0}
        parent: dict[int, tuple[int, tuple[int, int]] | None] = {start_t: None}
        q: deque[int] = deque([start_t])
        best_t = start_t
        best_d = -1.0
        while q:
            cur = q.popleft()
            cd = dist[cur]
            if cd > best_d:
                best_d = cd
                best_t = cur
            for nb, edge_uv in dual_adj.get(cur, ()):
                if nb not in dist:
                    step = float(np.linalg.norm(centroids[nb] - centroids[cur]))
                    dist[nb] = cd + step
                    parent[nb] = (cur, edge_uv)
                    q.append(nb)
        return best_t, parent, dist

    end_a, _, _ = _farthest(0)
    end_b, parents, _ = _farthest(end_a)

    tri_path: list[int] = []
    chord_edges: list[tuple[int, int]] = []
    cur_t: int | None = end_b
    while cur_t is not None:
        tri_path.append(cur_t)
        p_info = parents.get(cur_t)
        if p_info is None:
            break
        prev_t, e_uv = p_info
        chord_edges.append(e_uv)
        cur_t = prev_t
    tri_path.reverse()
    chord_edges.reverse()

    if len(tri_path) < 3 or len(chord_edges) < 2:
        return None

    # Terminal triangles tri_path[0] & tri_path[-1] are ear triangles with 2 boundary edges -> single tip vertex each
    def _ear_apex(ti: int, shared_edge: tuple[int, int]) -> int:
        a, b, c = [int(x) for x in tris[ti]]
        s_set = set(shared_edge)
        for v in (a, b, c):
            if v not in s_set:
                return v
        return a

    root_idx = _ear_apex(tri_path[0], chord_edges[0])
    tip_idx = _ear_apex(tri_path[-1], chord_edges[-1])
    if root_idx == tip_idx:
        return None

    # Partition CCW polygon into two monotonic boundary arcs between root_idx and tip_idx
    arc_fwd: list[int] = []
    idx = root_idx
    while True:
        arc_fwd.append(idx)
        if idx == tip_idx or len(arc_fwd) > n + 2:
            break
        idx = (idx + 1) % n

    arc_bwd: list[int] = []
    idx = root_idx
    while True:
        arc_bwd.append(idx)
        if idx == tip_idx or len(arc_bwd) > n + 2:
            break
        idx = (idx - 1) % n

    if len(arc_fwd) < 3 or len(arc_bwd) < 3:
        return None

    # Chord midpoints form the raw topological medial spine from root_idx to tip_idx
    raw_pts = [poly[root_idx]] + [0.5 * (poly[u] + poly[v]) for (u, v) in chord_edges] + [poly[tip_idx]]
    raw_widths = [0.0] + [float(np.linalg.norm(poly[u] - poly[v])) for (u, v) in chord_edges] + [0.0]
    raw_arr = np.asarray(raw_pts, dtype=np.float64)
    width_arr = np.asarray(raw_widths, dtype=np.float64)

    # Resample spine densely & smooth while pulling interior points gently toward SDF ridge
    spine_dense = _resample_open_curve(raw_arr, 48)
    spine_sm = _smooth_open_curve(spine_dense, passes=6)
    spine_sm[0] = raw_arr[0]
    spine_sm[-1] = raw_arr[-1]

    # Clamp all interior spine points strictly inside poly_ccw
    for k in range(1, len(spine_sm) - 1):
        if _point_in_poly_dist((float(spine_sm[k, 0]), float(spine_sm[k, 1])), poly) < 0.8:
            # Blend back toward raw medial chord point which is guaranteed inside
            t_k = k / float(max(1, len(spine_sm) - 1))
            f_idx = min(len(raw_arr) - 1, int(round(t_k * (len(raw_arr) - 1))))
            spine_sm[k] = raw_arr[f_idx]

    # Compute local width profile along spine_sm
    w_dense = np.interp(
        np.linspace(0.0, 1.0, len(spine_sm)),
        np.linspace(0.0, 1.0, len(width_arr)),
        width_arr,
    )
    if sdf_raw is not None:
        ox, oy = off_xy
        sw_pts = (spine_sm - np.array([ox, oy], dtype=np.float64)) * work_scale + float(pad)
        sdfs = _bilinear_sample(sdf_raw, sw_pts)
        # Only boost width estimate cleanly where SDF gives deep medial radius
        sdf_widths = np.maximum(0.0, -sdfs) * (2.0 / max(1e-6, work_scale))
        w_dense = np.maximum(w_dense * 0.7, np.where(sdf_widths > 2.0, sdf_widths, w_dense))

    # Determine root/tip blunt cap arcs vs left/right walls by checking local width near ends
    med_w = float(np.median(w_dense[1:-1])) if len(w_dense) > 2 else float(np.max(w_dense))
    left_wall = poly[arc_fwd]
    right_wall = poly[arc_bwd]
    root_cap = poly[[root_idx]]
    tip_cap = poly[[tip_idx]]

    return ChordalAxisResult(
        axis_pts=spine_sm,
        width_profile=w_dense,
        left_wall=left_wall,
        right_wall=right_wall,
        root_cap=root_cap,
        tip_cap=tip_cap,
    )


# ---------------------------------------------------------------------------
# 2. Structured Interior Generators (Blob Concentric/Pole + Slender Spine/Tracks)
# ---------------------------------------------------------------------------

def _is_star_shaped_to(poly_ccw: np.ndarray, center: np.ndarray) -> bool:
    """True when every sector triangle (center, B_i, B_{i+1}) has positive area."""
    p_nxt = np.roll(poly_ccw, -1, axis=0)
    v0 = poly_ccw - center[None, :]
    v1 = p_nxt - center[None, :]
    area2 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    if float(np.min(area2)) <= 1e-3:
        return False
    return True


def _bridge_two_rings_zipper(
    outer_pts: np.ndarray,
    inner_pts: np.ndarray,
    outer_indices: list[int],
    inner_indices: list[int],
    all_pts: Sequence[tuple[float, float]],
) -> list[tuple[int, int, int]]:
    """Bridge two CCW nested rings of possibly different vertex counts with clean triangles."""
    n_out = len(outer_pts)
    n_in = len(inner_pts)
    if n_out < 3 or n_in < 3:
        return []

    # Align starting vertex on inner ring closest to outer_pts[0]'s angle from inner centroid
    center = np.mean(inner_pts, axis=0)
    ang0 = math.atan2(outer_pts[0, 1] - center[1], outer_pts[0, 0] - center[0])
    in_angs = np.arctan2(inner_pts[:, 1] - center[1], inner_pts[:, 0] - center[0])
    # Find inner vertex closest in angular direction (slightly ahead/half-step)
    ang_diff = (in_angs - ang0 + math.pi) % (2.0 * math.pi) - math.pi
    start_j = int(np.argmin(np.abs(ang_diff)))

    in_ordered = inner_indices[start_j:] + inner_indices[:start_j]
    in_pts_ord = np.vstack([inner_pts[start_j:], inner_pts[:start_j]])

    # Normalized angular/arc progress along both closed loops
    tris: list[tuple[int, int, int]] = []
    i = 0
    j = 0

    def _emit(a: int, b: int, c: int) -> None:
        pa, pb, pc = all_pts[a], all_pts[b], all_pts[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area2) > 1e-8:
            tris.append((a, c, b) if area2 < 0.0 else (a, b, c))

    while i < n_out or j < n_in:
        oi = outer_indices[i % n_out]
        ij = in_ordered[j % n_in]
        if i == n_out:
            ij_n = in_ordered[(j + 1) % n_in]
            _emit(oi, ij_n, ij)
            j += 1
        elif j == n_in:
            oi_n = outer_indices[(i + 1) % n_out]
            _emit(oi, oi_n, ij)
            i += 1
        else:
            oi_n = outer_indices[(i + 1) % n_out]
            ij_n = in_ordered[(j + 1) % n_in]
            p_oi, p_on = outer_pts[i % n_out], outer_pts[(i + 1) % n_out]
            p_ij, p_jn = in_pts_ord[j % n_in], in_pts_ord[(j + 1) % n_in]
            # Pick shorter cross-diagonal weighted by normalized progress balance
            d_adv_out = float(np.linalg.norm(p_on - p_ij))
            d_adv_in = float(np.linalg.norm(p_oi - p_jn))
            prog_out = (i + 1) / float(n_out)
            prog_in = (j + 1) / float(n_in)
            if d_adv_out * (1.0 + 0.15 * max(0.0, prog_out - prog_in)) <= d_adv_in * (
                1.0 + 0.15 * max(0.0, prog_in - prog_out)
            ):
                _emit(oi, oi_n, ij)
                i += 1
            else:
                _emit(oi, ij_n, ij)
                j += 1
    return tris


def _generate_broad_sheet_hex_interior(
    core_ccw: np.ndarray,
    s_out: float,
    density: float,
    smart_auto: bool,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate a sparse, uniform near-equilateral hex lattice inside broad untextured sheets."""
    n_core = len(core_ccw)
    core_poly_area = abs(_polygon_signed_area(core_ccw))
    core_edges = np.linalg.norm(np.roll(core_ccw, -1, axis=0) - core_ccw, axis=1)
    s_core = max(12.0, float(np.median(core_edges)))

    target_int = (
        max(10, min(38, int(round(26.0 * density))))
        if smart_auto
        else max(12, min(64, int(round(36.0 * density))))
    )
    h_area = math.sqrt(max(1.0, core_poly_area) / (0.8660254 * float(target_int) * 1.28))
    h_wall = max(24.0, (1.06 * max(s_core, 0.85 * s_out)) / math.sqrt(max(0.35, density)))
    h = max(h_wall, h_area)
    dy = h * 0.8660254037844386

    cent = np.mean(core_ccw, axis=0)
    cx, cy = float(cent[0]), float(cent[1])
    x_min, y_min = float(np.min(core_ccw[:, 0])), float(np.min(core_ccw[:, 1]))
    x_max, y_max = float(np.max(core_ccw[:, 0])), float(np.max(core_ccw[:, 1]))
    r_min = int(math.floor((y_min - cy) / dy))
    r_max_idx = int(math.ceil((y_max - cy) / dy))

    def _collect_hex(min_clear: float) -> list[tuple[float, float]]:
        pts_h: list[tuple[float, float]] = []
        for r in range(r_min, r_max_idx + 1):
            y = cy + r * dy
            if r % 2 == 0:
                k_min = int(math.floor((x_min - cx) / h))
                k_max = int(math.ceil((x_max - cx) / h))
                xs = (cx + k * h for k in range(k_min, k_max + 1))
            else:
                k_min = int(math.floor((x_min - cx) / h - 0.5))
                k_max = int(math.ceil((x_max - cx) / h - 0.5))
                xs = (cx + (k + 0.5) * h for k in range(k_min, k_max + 1))
            for x in xs:
                fx, fy = float(x), float(y)
                if _point_in_poly_dist((fx, fy), core_ccw) >= min_clear:
                    pts_h.append((fx, fy))
        return pts_h

    hex_pts = _collect_hex(0.50 * h)
    if not hex_pts:
        hex_pts = _collect_hex(0.38 * h)

    segs = np.column_stack([np.arange(n_core, dtype=np.int32), (np.arange(n_core, dtype=np.int32) + 1) % n_core])
    locked_core = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in segs.tolist()}
    if not hex_pts:
        pts, tris = _triangulate_raw(core_ccw, segs)
        return pts, _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked_core, passes=4)

    all_v = np.vstack([core_ccw, np.asarray(hex_pts, dtype=np.float64)])
    pts, tris = _triangulate_raw(all_v, segs)

    # 2-pass centroidal Laplacian smoothing strictly on interior vertices (0..n_core-1 remain locked)
    if len(pts) > n_core:
        cur = np.asarray(pts, dtype=np.float64)
        for _ in range(2):
            adj: dict[int, set[int]] = {}
            for a, b, c in tris:
                adj.setdefault(a, set()).update((b, c))
                adj.setdefault(b, set()).update((a, c))
                adj.setdefault(c, set()).update((a, b))
            nxt = cur.copy()
            for v in range(n_core, len(cur)):
                nbrs = adj.get(v)
                if not nbrs:
                    continue
                nb_mean = np.mean(cur[list(nbrs)], axis=0)
                cand = 0.45 * cur[v] + 0.55 * nb_mean
                if _point_in_poly_dist((float(cand[0]), float(cand[1])), core_ccw) >= 0.40 * h:
                    nxt[v] = cand
            cur = nxt
            pts, tris = _triangulate_raw(cur, segs)

    tris = _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked_core, passes=4)
    return pts, tris


def generate_blob_interior(
    island: IslandEnvelope,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate clean staggered concentric rings + single pole (or pure radial pole) for compact islands."""
    core_ccw = _ensure_ccw(island.core_contour)
    n_core = len(core_ccw)
    if n_core < 4:
        pts = [(float(x), float(y)) for x, y in core_ccw]
        segs = np.column_stack([np.arange(n_core, dtype=np.int32), (np.arange(n_core, dtype=np.int32) + 1) % n_core])
        return _triangulate_raw(core_ccw, segs)

    ws = island.work_scale
    inv_s = 1.0 / ws
    pad = island.pad
    x0, y0, _x1, _y1 = island.bbox_full
    off_x = int(round(x0 * ws)) / ws
    off_y = int(round(y0 * ws)) / ws

    dist_in = np.maximum(0.0, -island.sdf_raw)
    r_max_w = float(np.max(dist_in))
    r_max_full = r_max_w * inv_s
    # Tiny valid islands capped at <= 6 vertices stay a clean single-layer polygon (no extra inner dots)
    if (
        n_core <= 6
        and not island.hole_contours
        and island.inner_ring is None
        and (island.area_px <= 450.0 or r_max_full < 10.0)
    ):
        segs = np.column_stack([np.arange(n_core, dtype=np.int32), (np.arange(n_core, dtype=np.int32) + 1) % n_core])
        return _triangulate_raw(core_ccw, segs)

    core_poly_area = abs(_polygon_signed_area(core_ccw))
    char_ref = float(params.character_ref_side_px) if float(params.character_ref_side_px) > 128.0 else 4096.0
    min_broad_r = max(180.0, min(275.0, 0.0285 * char_ref))
    min_broad_area = max(140000.0, min(320000.0, (0.058 * char_ref) ** 2))
    if not island.hole_contours and r_max_full >= min_broad_r and core_poly_area >= min_broad_area:
        return _generate_broad_sheet_hex_interior(
            core_ccw=core_ccw,
            s_out=max(6.0, float(island.eff_outline_spacing_px)),
            density=max(0.25, float(params.interior_density)),
            smart_auto=bool(params.smart_auto_preset),
        )

    cy_w, cx_w = np.unravel_index(int(np.argmax(dist_in)), dist_in.shape)
    peak_full = np.array([(cx_w - pad) * inv_s + off_x, (cy_w - pad) * inv_s + off_y], dtype=np.float64)
    cent_full = np.mean(core_ccw, axis=0)
    center = 0.7 * peak_full + 0.3 * cent_full
    if not _is_star_shaped_to(core_ccw, center):
        if _is_star_shaped_to(core_ccw, peak_full):
            center = peak_full
        elif _is_star_shaped_to(core_ccw, cent_full):
            center = cent_full

    density = max(0.25, float(params.interior_density))
    star_ok = _is_star_shaped_to(core_ccw, center) and not island.hole_contours

    if star_ok:
        # Calibrated to manual concentric stats: 1..3 nested rings (~0.72x count reduction, +0.5 step stagger) + single center pole
        eff_r = float(np.median(np.linalg.norm(core_ccw - center[None, :], axis=1)))
        target_rings = int(round((eff_r / max(8.0, island.eff_outline_spacing_px * 1.15)) * density))
        if density <= 0.72 or eff_r <= island.eff_outline_spacing_px * 1.25:
            n_inner_rings = 0
        else:
            n_inner_rings = max(1, min(3, target_rings))
        # When explicit staggered double-ring shell is already present, it supplies 2 outer rings
        if island.inner_ring is not None and island.shell_tris:
            n_inner_rings = max(0, n_inner_rings - 1)
        if density > 0.72 and n_inner_rings == 0 and n_core >= 18 and eff_r >= island.eff_outline_spacing_px * 1.30:
            n_inner_rings = 1

        all_pts: list[tuple[float, float]] = [(float(x), float(y)) for x, y in core_ccw]
        ring_coords: list[np.ndarray] = [core_ccw]
        ring_vids: list[list[int]] = [list(range(n_core))]

        prev_count = n_core
        for r_idx in range(1, n_inner_rings + 1):
            frac = 1.0 - (r_idx / float(n_inner_rings + 0.85))
            # Scale vertex count proportionally to radial perimeter so inner rings never bunch
            target_cnt = int(round(n_core * frac * 0.85))
            max_step_cnt = max(6, prev_count - 2) if prev_count > 8 else max(6, prev_count - 1)
            cnt = max(6, min(max_step_cnt, target_cnt))
            prev_ring = ring_coords[-1]
            prev_closed = np.vstack([prev_ring, prev_ring[0:1]])
            seglens = np.linalg.norm(np.diff(prev_closed, axis=0), axis=1)
            tot_p = float(np.sum(seglens))
            cum_p = np.concatenate([[0.0], np.cumsum(seglens)])
            step_p = tot_p / float(cnt)
            targets = ((np.arange(cnt, dtype=np.float64) + 0.5) * step_p) % tot_p
            base_pts = np.column_stack(
                [np.interp(targets, cum_p, prev_closed[:, 0]), np.interp(targets, cum_p, prev_closed[:, 1])]
            )
            scale_ratio = frac / max(1e-6, 1.0 - ((r_idx - 1) / float(n_inner_rings + 0.85)))
            new_ring = center[None, :] + (base_pts - center[None, :]) * scale_ratio
            for _ in range(2):
                new_ring = 0.25 * np.roll(new_ring, 1, axis=0) + 0.5 * new_ring + 0.25 * np.roll(new_ring, -1, axis=0)
            new_ring = _ensure_ccw(new_ring)
            new_vids = list(range(len(all_pts), len(all_pts) + len(new_ring)))
            all_pts.extend((float(x), float(y)) for x, y in new_ring)
            ring_coords.append(new_ring)
            ring_vids.append(new_vids)
            prev_count = len(new_ring)

        # Prevent >12-spoke pole starburst on medium/large untextured shapes (e.g. forearm/sheet)
        use_ridge_cap = False
        if len(ring_vids[-1]) > 10:
            last_ring = ring_coords[-1]
            centered_r = last_ring - np.mean(last_ring, axis=0)
            cov_r = np.cov(centered_r.T) if len(last_ring) >= 4 else np.eye(2)
            evals, evecs = np.linalg.eigh(cov_r)
            e_min = max(1e-6, float(evals[0]))
            e_max = max(e_min, float(evals[1]))
            if math.sqrt(e_max / e_min) >= 1.42:
                use_ridge_cap = True
            else:
                cnt_cap = max(6, min(9, len(ring_vids[-1]) // 2))
                prev_closed = np.vstack([last_ring, last_ring[0:1]])
                seglens = np.linalg.norm(np.diff(prev_closed, axis=0), axis=1)
                tot_p = float(np.sum(seglens))
                cum_p = np.concatenate([[0.0], np.cumsum(seglens)])
                step_p = tot_p / float(cnt_cap)
                targets = ((np.arange(cnt_cap, dtype=np.float64) + 0.5) * step_p) % tot_p
                base_pts = np.column_stack(
                    [np.interp(targets, cum_p, prev_closed[:, 0]), np.interp(targets, cum_p, prev_closed[:, 1])]
                )
                cap_ring = _ensure_ccw(center[None, :] + (base_pts - center[None, :]) * 0.44)
                cap_vids = list(range(len(all_pts), len(all_pts) + len(cap_ring)))
                all_pts.extend((float(x), float(y)) for x, y in cap_ring)
                ring_coords.append(cap_ring)
                ring_vids.append(cap_vids)

        # Bridge adjacent concentric rings explicitly
        all_tris: list[tuple[int, int, int]] = []
        for k in range(len(ring_coords) - 1):
            all_tris.extend(
                _bridge_two_rings_zipper(
                    ring_coords[k],
                    ring_coords[k + 1],
                    ring_vids[k],
                    ring_vids[k + 1],
                    all_pts,
                )
            )

        if use_ridge_cap:
            last_ring = ring_coords[-1]
            last_vids = ring_vids[-1]
            m_last = len(last_vids)
            centered_r = last_ring - center[None, :]
            cov_r = np.cov(centered_r.T)
            evals, evecs = np.linalg.eigh(cov_r)
            major_u = evecs[:, int(np.argmax(evals))]
            proj = centered_r @ major_u
            span = max(8.0, 0.34 * float(np.max(proj) - np.min(proj)))
            n_ridge = 3 if span >= max(16.0, 0.85 * island.eff_outline_spacing_px) else 2
            offsets_r = np.linspace(-0.5 * span, 0.5 * span, n_ridge)
            ridge_pts = np.array([center + major_u * d_off for d_off in offsets_r], dtype=np.float64)
            ridge_pts = ridge_pts[
                [_point_in_poly_dist((float(rp[0]), float(rp[1])), last_ring) >= 3.0 for rp in ridge_pts]
            ]
            if len(ridge_pts) >= 2:
                local_v = np.vstack([last_ring, ridge_pts])
                local_s = [[i, (i + 1) % m_last] for i in range(m_last)]
                for rk in range(len(ridge_pts) - 1):
                    local_s.append([m_last + rk, m_last + rk + 1])
                cap_pts, cap_tris = _triangulate_raw(local_v, np.asarray(local_s, dtype=np.int32))
                locked_cap = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in local_s}
                cap_tris = _optimize_quad_diagonals_strip(cap_pts, cap_tris, locked_edges=locked_cap, passes=3)
                # Map cap_pts (first m_last match last_vids, remaining added to all_pts)
                cap_map: list[int] = list(last_vids) + list(
                    range(len(all_pts), len(all_pts) + max(0, len(cap_pts) - m_last))
                )
                for px, py in cap_pts[m_last:]:
                    all_pts.append((float(px), float(py)))
                for ca, cb, cc in cap_tris:
                    all_tris.append((cap_map[ca], cap_map[cb], cap_map[cc]))
            else:
                use_ridge_cap = False

        if not use_ridge_cap:
            # Connect innermost ring cleanly (<= 10 spokes) to center pole
            c_vid = len(all_pts)
            all_pts.append((float(center[0]), float(center[1])))
            last_vids = ring_vids[-1]
            m_last = len(last_vids)
            for i in range(m_last):
                v0 = last_vids[i]
                v1 = last_vids[(i + 1) % m_last]
                p0, p1, pc = all_pts[v0], all_pts[v1], all_pts[c_vid]
                area2 = (p1[0] - p0[0]) * (pc[1] - p0[1]) - (p1[1] - p0[1]) * (pc[0] - p0[0])
                if abs(area2) > 1e-8:
                    all_tris.append((v0, v1, c_vid) if area2 > 0 else (v0, c_vid, v1))

        locked_outer = {(min(ring_vids[0][i], ring_vids[0][(i + 1) % n_core]), max(ring_vids[0][i], ring_vids[0][(i + 1) % n_core])) for i in range(n_core)}
        all_tris = _optimize_quad_diagonals_strip(all_pts, all_tris, locked_edges=locked_outer, passes=3)
        return all_pts, all_tris

    # Non-star-shaped compact kidney/crescent blob (or has interior hole): use SDF iso-ring + pure CDT
    from .minimal_core import island_to_envelope

    env = island_to_envelope(island, params)
    extra_feats: list[np.ndarray] = []
    if not island.hole_contours and r_max_w >= 8.0 and (density >= 0.75 or (density > 0.72 and r_max_full >= 1.30 * island.eff_outline_spacing_px)):
        from .alpha_envelope import _marching_squares_closed, _resample_staggered_ring

        dist_sm = cv2.GaussianBlur(dist_in, (0, 0), 1.0)
        loops = _marching_squares_closed(-dist_sm, level=-(r_max_w * 0.45))
        if loops:
            best = max(loops, key=lambda l: len(l))
            ring_full = (best - float(pad)) * inv_s + np.array([off_x, off_y], dtype=np.float64)
            if len(ring_full) >= 4:
                cnt = max(6, min(20, int(round(n_core * 0.50))))
                ring_res = _resample_staggered_ring(ring_full, target_count=cnt, ref_point=core_ccw[0])
                if len(ring_res) >= 4:
                    extra_feats.append(np.vstack([ring_res, ring_res[0:1]]))

    pslg = build_pslg(
        envelope=EnvelopeResult(
            outer_contours=[core_ccw],
            primary_contours=[core_ccw],
            outer_rim_contours=[],
            hole_contours=list(island.hole_contours),
            hole_points=list(island.hole_points),
            inner_contours=[],
            sdf_raw=island.sdf_raw,
            envelope_mask_padded=island.envelope_mask_padded,
            active_mask_padded=(island.sdf_raw <= 0.0).astype(np.uint8),
            pad=island.pad,
            work_scale=island.work_scale,
            bbox_max_side=island.bbox_max_side,
            eff_outline_spacing_px=island.eff_outline_spacing_px,
            eff_interior_spacing_px=island.eff_interior_spacing_px,
            outer_rim_active=False,
        ),
        feature_lines=extra_feats,
        guide_lines=[],
        params=params,
        include_auto_features=bool(extra_feats),
    )
    extra_pts = np.array([center], dtype=np.float64) if (not island.hole_contours and _point_in_poly_dist((float(center[0]), float(center[1])), core_ccw) >= max(4.0, 0.35 * island.eff_outline_spacing_px)) else np.zeros((0, 2), dtype=np.float64)
    if r_max_full > 1.35 * island.eff_outline_spacing_px:
        from .minimal_core import _build_pslg_distance_map, _sample_hex_blank_points

        in_m, d_seg, m_pad, m_ws, m_ox, m_oy = _build_pslg_distance_map(island, pslg)
        sup_step = max(24.0, island.eff_outline_spacing_px * 1.05 / max(0.45, density))
        hex_pts = _sample_hex_blank_points(
            inside_mask=in_m,
            dist_to_seg=d_seg,
            pad=m_pad,
            work_scale=m_ws,
            off_x=m_ox,
            off_y=m_oy,
            spacing_full=sup_step,
            min_dist_factor=0.62,
        )
        if len(hex_pts) > 0:
            extra_pts = hex_pts
    all_v = np.vstack([pslg.vertices, extra_pts]) if len(extra_pts) > 0 else pslg.vertices
    pts, tris = _triangulate_raw(all_v, pslg.segments, holes=pslg.holes, min_angle_deg=params.min_angle_deg)
    locked = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in pslg.segments.tolist()}
    return pts, _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=3)


def _strip_zipper_two_chains(
    left_pts: np.ndarray,
    right_pts: np.ndarray,
    left_vids: list[int],
    right_vids: list[int],
    all_pts: Sequence[tuple[float, float]],
) -> list[tuple[int, int, int]]:
    """Zipper-triangulate two open polylines running in the same direction (root -> tip)."""
    nl, nr = len(left_vids), len(right_vids)
    if nl < 2 and nr < 2:
        return []
    tris: list[tuple[int, int, int]] = []

    def _emit(a: int, b: int, c: int) -> None:
        if a == b or b == c or a == c:
            return
        pa, pb, pc = all_pts[a], all_pts[b], all_pts[c]
        area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        if abs(area2) > 1e-7:
            tris.append((a, c, b) if area2 < 0.0 else (a, b, c))

    # Normalized arc progress along left and right chains
    def _norm_s(pts: np.ndarray) -> np.ndarray:
        if len(pts) <= 1:
            return np.zeros(len(pts), dtype=np.float64)
        segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        tot = float(np.sum(segs))
        if tot < 1e-6:
            return np.linspace(0.0, 1.0, len(pts))
        return np.concatenate([[0.0], np.cumsum(segs)]) / tot

    sl = _norm_s(left_pts)
    sr = _norm_s(right_pts)
    i = 0
    j = 0
    while i < nl - 1 or j < nr - 1:
        if i == nl - 1:
            _emit(left_vids[i], right_vids[j], right_vids[j + 1])
            j += 1
        elif j == nr - 1:
            _emit(left_vids[i], left_vids[i + 1], right_vids[j])
            i += 1
        else:
            # Choose step advancing the lagging side or creating shorter diagonal
            d_li = float(np.linalg.norm(left_pts[i + 1] - right_pts[j]))
            d_rj = float(np.linalg.norm(right_pts[j + 1] - left_pts[i]))
            score_l = d_li * (1.0 + 0.35 * max(0.0, sl[i + 1] - sr[j]))
            score_r = d_rj * (1.0 + 0.35 * max(0.0, sr[j + 1] - sl[i]))
            if score_l <= score_r:
                _emit(left_vids[i], left_vids[i + 1], right_vids[j])
                i += 1
            else:
                _emit(left_vids[i], right_vids[j], right_vids[j + 1])
                j += 1
    return tris


def _canonical_x_orientation(poly: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Return ``(poly_canon_ccw, was_flipped, cx_mid)`` invariant to horizontal mirroring."""
    fwd = _ensure_ccw(np.asarray(poly, dtype=np.float64))
    cx_mid = 0.5 * (float(np.min(fwd[:, 0])) + float(np.max(fwd[:, 0])))
    cy_min = float(np.min(fwd[:, 1]))

    def _canon_key(arr: np.ndarray) -> tuple[float, ...]:
        rel = np.column_stack([arr[:, 0] - cx_mid, arr[:, 1] - cy_min])
        rounded = np.round(rel, 3)
        start = int(np.lexsort((rounded[:, 1], rounded[:, 0]))[0])
        rolled = np.roll(rounded, -start, axis=0)
        return tuple(float(v) for v in rolled.ravel())

    rev = fwd.copy()
    rev[:, 0] = 2.0 * cx_mid - rev[:, 0]
    rev = _ensure_ccw(rev[::-1].copy())
    if _canon_key(fwd) > _canon_key(rev):
        return rev, True, cx_mid
    return fwd, False, cx_mid


def _compute_width_gated_medial_spine(
    core_ccw: np.ndarray,
    s_out: float,
    density: float,
) -> list[np.ndarray]:
    """Compute mirror-symmetric, width-gated connected medial spine sub-chains inside *core_ccw*.

    Returns zero chains when core width everywhere falls below the geometric threshold
    relative to boundary wall spacing (keeping thin strands as clean alternating ladders),
    and returns connected smoothed sub-chains only along sufficiently wide stretches.
    """
    if len(core_ccw) < 6:
        return []

    poly_c, was_flipped, cx_mid = _canonical_x_orientation(core_ccw)
    ca = extract_chordal_axis(poly_c)
    if ca is None or len(ca.axis_pts) < 3:
        return []

    axis = ca.axis_pts
    widths = ca.width_profile
    total_len = _poly_perimeter(axis, closed=False)
    med_w = max(4.0, float(np.median(widths[1:-1])) if len(widths) > 2 else float(np.max(widths)))
    if total_len < 1.2 * med_w:
        return []

    core_elens = np.linalg.norm(np.roll(poly_c, -1, axis=0) - poly_c, axis=1)
    med_wall_step = max(8.0, float(np.median(core_elens)))
    eff_dens = max(0.25, float(density))
    ref_step = max(med_wall_step, 0.82 * s_out)
    min_spine_width = max(15.0, 0.62 * ref_step / math.sqrt(eff_dens))
    if float(np.max(widths)) < min_spine_width:
        return []

    segs_a = np.linalg.norm(np.diff(axis, axis=0), axis=1)
    cum_a = np.concatenate([[0.0], np.cumsum(segs_a)])

    cap_trim = min(0.13 * total_len, max(0.42 * med_w, 0.65 * s_out), 1.15 * s_out)
    if total_len - 2.0 * cap_trim < max(8.0, 0.5 * med_w):
        cap_trim = max(4.0, 0.14 * total_len)

    t_start = cap_trim
    t_end = total_len - cap_trim
    if t_end <= t_start + 4.0:
        return []

    n_trim = max(16, int(round((t_end - t_start) / 3.5)))
    ts_trim = np.linspace(t_start, t_end, n_trim)
    inner_axis = np.column_stack([np.interp(ts_trim, cum_a, axis[:, 0]), np.interp(ts_trim, cum_a, axis[:, 1])])
    inner_w = np.interp(ts_trim, cum_a, widths)

    kappa = np.zeros(len(inner_axis), dtype=np.float64)
    if len(inner_axis) >= 5:
        v1 = inner_axis[2:] - inner_axis[1:-1]
        v0 = inner_axis[1:-1] - inner_axis[:-2]
        l0 = np.linalg.norm(v0, axis=1)
        l1 = np.linalg.norm(v1, axis=1)
        ok = (l0 > 1e-6) & (l1 > 1e-6)
        cos_t = np.ones(len(v0), dtype=np.float64)
        cos_t[ok] = np.clip(np.sum(v0[ok] * v1[ok], axis=1) / (l0[ok] * l1[ok]), -1.0, 1.0)
        kappa[1:-1] = np.arccos(cos_t) / np.maximum(2.0, 0.5 * (l0 + l1))

    base_steps = np.clip(np.maximum(0.48 * inner_w, 0.98 * s_out), 0.70 * s_out, 1.45 * s_out)
    loc_steps = np.clip(
        base_steps / (eff_dens * (1.0 + 2.2 * kappa * np.maximum(8.0, inner_w))),
        0.55 * s_out,
        1.65 * s_out,
    )

    sub_segs = np.linalg.norm(np.diff(inner_axis, axis=0), axis=1)
    weights = sub_segs / np.maximum(4.0, 0.5 * (loc_steps[:-1] + loc_steps[1:]))
    tot_u = float(np.sum(weights))
    n_spine_pts = max(2, min(48, int(round(tot_u)) + 1))

    cum_sub = np.concatenate([[0.0], np.cumsum(sub_segs)])
    cum_u = np.concatenate([[0.0], np.cumsum(weights)])
    if tot_u > 1e-6:
        u_targets = np.linspace(0.0, tot_u, n_spine_pts)
        s_targets = np.interp(u_targets, cum_u, cum_sub)
    else:
        s_targets = np.linspace(0.0, float(cum_sub[-1]), n_spine_pts)

    spine_pts = np.column_stack(
        [np.interp(s_targets, cum_sub, inner_axis[:, 0]), np.interp(s_targets, cum_sub, inner_axis[:, 1])]
    )
    spine_w = np.interp(s_targets, cum_sub, inner_w)

    min_clear = max(3.2, min(0.36 * min_spine_width, 0.42 * med_w))
    raw_chains: list[list[np.ndarray]] = []
    cur_chain: list[np.ndarray] = []
    for pt, w_loc in zip(spine_pts, spine_w):
        clear_loc = _point_in_poly_dist((float(pt[0]), float(pt[1])), poly_c)
        if w_loc >= min_spine_width and clear_loc >= min_clear:
            cur_chain.append(pt)
        else:
            if len(cur_chain) >= 2:
                raw_chains.append(cur_chain)
            cur_chain = []
    if len(cur_chain) >= 2:
        raw_chains.append(cur_chain)

    min_chain_len = max(14.0, 0.58 * med_wall_step)
    out_chains: list[np.ndarray] = []
    for ch in raw_chains:
        arr = np.asarray(ch, dtype=np.float64)
        if _poly_perimeter(arr, closed=False) < min_chain_len:
            continue
        if was_flipped:
            arr[:, 0] = 2.0 * cx_mid - arr[:, 0]
        out_chains.append(arr)
    return out_chains


def generate_slender_spine_interior(
    island: IslandEnvelope,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate sparse curvature-adaptive medial spine inside intact *core_contour* (1.jpg / 13.jpg)."""
    core_ccw = _ensure_ccw(island.core_contour)
    n_core = len(core_ccw)
    if n_core < 6:
        segs = np.column_stack([np.arange(n_core, dtype=np.int32), (np.arange(n_core, dtype=np.int32) + 1) % n_core])
        return _triangulate_raw(core_ccw, segs)

    density = max(0.25, float(params.interior_density))
    s_out = max(6.0, float(island.eff_outline_spacing_px))
    chains = _compute_width_gated_medial_spine(core_ccw, s_out=s_out, density=density)

    core_segs = [[i, (i + 1) % n_core] for i in range(n_core)]
    if not chains:
        # Too thin for a medial spine -> clean diagonal-optimized left/right alternating ladder strip
        all_s = np.asarray(core_segs, dtype=np.int32)
        pts, tris = _triangulate_raw(core_ccw, all_s, min_angle_deg=params.min_angle_deg)
        locked = {(min(u, v), max(u, v)) for u, v in core_segs}
        tris = _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=3)
        return pts, tris

    b_edges_pts = [(core_ccw[i], core_ccw[(i + 1) % n_core]) for i in range(n_core)]

    def _seg_clear(pa: np.ndarray, pb: np.ndarray, skip_idx: int) -> bool:
        for ei, (b0, b1) in enumerate(b_edges_pts):
            if ei == skip_idx or (ei + 1) % n_core == skip_idx:
                continue
            hit = _segment_intersection(pa, pb, b0, b1)
            if hit is not None:
                t_a, t_b = hit
                if 1e-3 < t_a < 1.0 - 1e-3 and 1e-3 < t_b < 1.0 - 1e-3:
                    return False
        return True

    verts_list: list[np.ndarray] = [core_ccw]
    sp_segs: list[list[int]] = []
    v_cursor = n_core

    for ch in chains:
        k_sp = len(ch)
        verts_list.append(ch)
        for i in range(k_sp - 1):
            sp_segs.append([v_cursor + i, v_cursor + i + 1])

        d_root = np.linalg.norm(core_ccw - ch[0][None, :], axis=1)
        d_tip = np.linalg.norm(core_ccw - ch[-1][None, :], axis=1)
        idx_root = int(np.argmin(d_root))
        idx_tip = int(np.argmin(d_tip))
        if _seg_clear(core_ccw[idx_root], ch[0], idx_root):
            sp_segs.append([idx_root, v_cursor])
        if idx_tip != idx_root and _seg_clear(core_ccw[idx_tip], ch[-1], idx_tip):
            sp_segs.append([v_cursor + k_sp - 1, idx_tip])
        v_cursor += k_sp

    all_v = np.vstack(verts_list)
    all_s = np.asarray(core_segs + sp_segs, dtype=np.int32)
    pts, tris = _triangulate_raw(all_v, all_s, min_angle_deg=params.min_angle_deg)

    # Lock boundary & spine edges, then locally flip any poor cross-diagonals for balanced triangles
    locked = {(min(u, v), max(u, v)) for u, v in all_s.tolist()}
    tris = _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=3)
    return pts, tris


def generate_slender_tracks_interior(
    island: IslandEnvelope,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate flow-aligned 1-3 track strip mesh strictly inside *core_contour* (zero flat-top clip)."""
    core_ccw = _ensure_ccw(island.core_contour)
    n_core = len(core_ccw)
    if n_core < 6:
        return generate_blob_interior(island, params)

    ws = island.work_scale
    x0, y0, _x1, _y1 = island.bbox_full
    off_xy = (int(round(x0 * ws)) / ws, int(round(y0 * ws)) / ws)

    ca = extract_chordal_axis(core_ccw, sdf_raw=island.sdf_raw, pad=island.pad, work_scale=ws, off_xy=off_xy)
    if ca is None or len(ca.left_wall) < 3 or len(ca.right_wall) < 3:
        return generate_blob_interior(island, params)

    n_tracks = 0 if not params.strand_centerline else int(params.strand_tracks)
    if n_tracks <= 0:
        # 0 interior tracks -> pure boundary triangulation of core_ccw + diagonal flip = clean ladder!
        segs = np.column_stack([np.arange(n_core, dtype=np.int32), (np.arange(n_core, dtype=np.int32) + 1) % n_core])
        pts, tris = _triangulate_raw(core_ccw, segs, min_angle_deg=params.min_angle_deg)
        locked = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in segs}
        return pts, _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=4)

    # Generate 1..3 flow-aligned interior tracks strictly inside core_ccw by interpolating between left_wall & right_wall
    # Resample left_wall and right_wall to common dense parameter u in [0, 1]
    axis_len = _poly_perimeter(ca.axis_pts, closed=False)
    density = max(0.25, float(params.interior_density))
    rung_step = max(8.0, float(params.strand_rung_spacing_px) / (density * max(0.25, float(params.density_scale))))
    if params.strand_segments > 0:
        n_st = max(4, params.strand_segments + 1)
    else:
        n_st = max(4, min(32, int(round(axis_len / rung_step)) + 1))

    l_dense = _resample_open_curve(ca.left_wall, max(n_st * 2, 24))
    r_dense = _resample_open_curve(ca.right_wall, max(n_st * 2, 24))

    track_lines: list[np.ndarray] = []
    for t_idx in range(1, n_tracks + 1):
        frac = t_idx / float(n_tracks + 1)
        # Half-step longitudinal stagger between adjacent tracks
        raw_track = l_dense * (1.0 - frac) + r_dense * frac
        raw_track = _smooth_open_curve(raw_track, passes=3)
        # Trim slightly inside root/tip ends & sample with optional +0.5 phase stagger
        trim_s = min(0.14, max(0.05, 8.0 / max(20.0, axis_len)))
        ts = np.linspace(trim_s, 1.0 - trim_s, max(2, n_st - 1))
        if t_idx % 2 == 0 and len(ts) >= 3:
            dt = 0.5 * (ts[1] - ts[0])
            ts = np.clip(ts + dt, trim_s, 1.0 - trim_s)
        u_grid = np.linspace(0.0, 1.0, len(raw_track))
        trk = np.column_stack([np.interp(ts, u_grid, raw_track[:, 0]), np.interp(ts, u_grid, raw_track[:, 1])])
        # Keep only vertices strictly inside core_ccw
        inside_pts = [p for p in trk if _point_in_poly_dist((float(p[0]), float(p[1])), core_ccw) >= 1.5]
        if len(inside_pts) >= 2:
            track_lines.append(np.asarray(inside_pts, dtype=np.float64))

    # Build PSLG with core_ccw + track_lines (with cap links at track ends so compartments close cleanly!)
    verts_chunks: list[np.ndarray] = [core_ccw]
    seg_pairs: list[list[int]] = [[i, (i + 1) % n_core] for i in range(n_core)]
    cur_off = n_core

    b_edges_pts = [(core_ccw[i], core_ccw[(i + 1) % n_core]) for i in range(n_core)]

    def _can_anchor(pa: np.ndarray, pb: np.ndarray, skip_i: int) -> bool:
        for ei, (b0, b1) in enumerate(b_edges_pts):
            if ei == skip_i or (ei + 1) % n_core == skip_i:
                continue
            hit = _segment_intersection(pa, pb, b0, b1)
            if hit is not None and 1e-3 < hit[0] < 1.0 - 1e-3 and 1e-3 < hit[1] < 1.0 - 1e-3:
                return False
        return True

    for trk in track_lines:
        m_t = len(trk)
        verts_chunks.append(trk)
        for k in range(m_t - 1):
            seg_pairs.append([cur_off + k, cur_off + k + 1])
        # Anchor start/end to nearest core boundary vertex if non-crossing
        i_s = int(np.argmin(np.linalg.norm(core_ccw - trk[0][None, :], axis=1)))
        i_e = int(np.argmin(np.linalg.norm(core_ccw - trk[-1][None, :], axis=1)))
        if _can_anchor(core_ccw[i_s], trk[0], i_s):
            seg_pairs.append([i_s, cur_off])
        if i_e != i_s and _can_anchor(core_ccw[i_e], trk[-1], i_e):
            seg_pairs.append([cur_off + m_t - 1, i_e])
        cur_off += m_t

    all_v = np.vstack(verts_chunks)
    all_s = np.asarray(seg_pairs, dtype=np.int32)
    pts, tris = _triangulate_raw(all_v, all_s, min_angle_deg=params.min_angle_deg)
    locked = {(min(u, v), max(u, v)) for u, v in all_s.tolist()}
    return pts, _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=3)


# ---------------------------------------------------------------------------
# 3. Guide-Line Smoothing/Snapping & Dangling Auto-Feature Endpoint Anchoring
# ---------------------------------------------------------------------------

def _catmull_rom_centripetal(pts: np.ndarray, samples_per_seg: int = 8) -> np.ndarray:
    """Evaluate a centripetal Catmull-Rom spline through *pts* (zero overshoot)."""
    n = len(pts)
    if n < 3:
        return pts.copy()

    # Check if polyline is nearly collinear (e.g. straight 3-pt guide [(45,45),(90,90),(135,135)])
    # If max deviation from start-end chord < 1.5 px, keep exact vertices intact!
    a, b = pts[0], pts[-1]
    ab = b - a
    ab_l2 = float(np.dot(ab, ab))
    if ab_l2 > 1e-6:
        t = np.clip(((pts - a[None, :]) @ ab) / ab_l2, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        max_dev = float(np.max(np.linalg.norm(pts - proj, axis=1)))
        if max_dev < 1.5:
            return pts.copy()

    # Phantom end points for open curve
    p_ext = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
    out: list[np.ndarray] = []
    alpha = 0.5

    def _tj(ti: float, pi: np.ndarray, pj: np.ndarray) -> float:
        d = float(np.linalg.norm(pj - pi))
        return ti + max(1e-3, d ** alpha)

    for i in range(n - 1):
        p0, p1, p2, p3 = p_ext[i], p_ext[i + 1], p_ext[i + 2], p_ext[i + 3]
        t0 = 0.0
        t1 = _tj(t0, p0, p1)
        t2 = _tj(t1, p1, p2)
        t3 = _tj(t2, p2, p3)
        ts = np.linspace(t1, t2, samples_per_seg, endpoint=(i == n - 2))
        for t in ts:
            a1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1
            a2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2
            a3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3
            b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2
            b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3
            c = ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2
            out.append(c)
    return np.asarray(out, dtype=np.float64)


def _resample_open_with_phase(pts: np.ndarray, step_px: float, phase_shift: float = 0.0) -> np.ndarray:
    """Resample an open polyline at ~step_px spacing, preserving exact start/end endpoints."""
    if len(pts) < 2:
        return pts
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(segs))
    if total <= step_px * 1.15:
        return pts if len(pts) <= 3 else np.vstack([pts[0:1], pts[-1:]])
    n_int = max(1, int(round(total / max(4.0, step_px))) - 1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    dt = total / float(n_int + 1)
    # Place interior vertices with optional phase shift within [0.2*dt, total - 0.2*dt]
    interior_s = np.array([k * dt + phase_shift * dt for k in range(1, n_int + 1)], dtype=np.float64)
    interior_s = np.clip(interior_s, 0.22 * dt, total - 0.22 * dt)
    interior_s = np.unique(np.sort(interior_s))
    targets = np.concatenate([[0.0], interior_s, [total]])
    return np.column_stack([np.interp(targets, cum, pts[:, 0]), np.interp(targets, cum, pts[:, 1])])


def _is_clean_extension(
    ep: np.ndarray,
    cand_pt: np.ndarray,
    target_segs: Sequence[tuple[np.ndarray, np.ndarray]],
    min_grazing_cos: float = 0.978,
) -> bool:
    """Reject extensions ep->cand_pt that cross non-incident targets or graze incident edges (< ~12 deg)."""
    ext_v = cand_pt - ep
    ext_len = float(np.linalg.norm(ext_v))
    if ext_len < 1e-6:
        return True
    ext_u = ext_v / ext_len
    for sa_pt, sb_pt in target_segs:
        inc_a = float(np.linalg.norm(sa_pt - cand_pt)) < 1e-4 or float(np.linalg.norm(sa_pt - ep)) < 1e-4
        inc_b = float(np.linalg.norm(sb_pt - cand_pt)) < 1e-4 or float(np.linalg.norm(sb_pt - ep)) < 1e-4
        if inc_a or inc_b:
            # Check angle between extension segment and target segment incident at cand_pt / ep
            seg_v = sb_pt - sa_pt
            seg_l = float(np.linalg.norm(seg_v))
            if seg_l > 1e-6:
                seg_u = seg_v / seg_l
                if abs(float(np.dot(ext_u, seg_u))) > min_grazing_cos:
                    return False
            continue
        hit = _segment_intersection(ep, cand_pt, sa_pt, sb_pt)
        if hit is not None:
            t_a, t_b = hit
            if 1e-3 < t_a < 1.0 - 1e-3 and 1e-3 < t_b < 1.0 - 1e-3:
                return False
    return True


def _snap_endpoint_to_targets(
    ep: np.ndarray,
    tangent_out: np.ndarray,
    target_segs: Sequence[tuple[np.ndarray, np.ndarray]],
    target_verts: np.ndarray,
    max_ray_dist: float,
    max_nearest_dist: float,
    vertex_snap_tol: float,
) -> np.ndarray | None:
    """Extend a dangling endpoint along outward tangent cone (0, +-12, +-26 deg) or nearest edge."""
    best_hit: np.ndarray | None = None
    best_seg: tuple[np.ndarray, np.ndarray] | None = None
    best_dist = max_ray_dist

    # If endpoint already touches/hugs a target barrier, anchor immediately instead of tunneling past it
    touch_tol = max(2.2, 0.25 * vertex_snap_tol)
    best_touch = touch_tol
    for sa_pt, sb_pt in target_segs:
        d, t_proj = _point_to_segment_projection(ep, sa_pt, sb_pt)
        if 0.0 <= d <= best_touch:
            best_touch = d
            best_hit = sa_pt + t_proj * (sb_pt - sa_pt)
            best_seg = (sa_pt, sb_pt)

    tl = float(np.linalg.norm(tangent_out))
    if best_hit is None and tl > 1e-6:
        u0 = tangent_out / tl
        for ang_deg in (0.0, 12.0, -12.0, 26.0, -26.0):
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            u = np.array([u0[0] * ca - u0[1] * sa, u0[0] * sa + u0[1] * ca], dtype=np.float64)
            ray_end = ep + u * max_ray_dist
            for sa_pt, sb_pt in target_segs:
                hit = _segment_intersection(ep, ray_end, sa_pt, sb_pt)
                if hit is not None:
                    t_ray, _u_seg = hit
                    d = t_ray * max_ray_dist
                    if 0.0 <= d < best_dist:
                        best_dist = d
                        best_hit = ep + u * d
                        best_seg = (sa_pt, sb_pt)
            if best_hit is not None:
                break

    if best_hit is None and max_nearest_dist > 0.0:
        best_n = max_nearest_dist
        for sa_pt, sb_pt in target_segs:
            d, t_proj = _point_to_segment_projection(ep, sa_pt, sb_pt)
            if 0.0 <= d < best_n:
                best_n = d
                best_hit = sa_pt + t_proj * (sb_pt - sa_pt)
                best_seg = (sa_pt, sb_pt)

    if best_hit is None:
        return None

    # Prefer snapping to hit segment endpoint only when close enough and geometrically clean
    if best_seg is not None and vertex_snap_tol > 0.0:
        sa_pt, sb_pt = best_seg
        seg_len = float(np.linalg.norm(sb_pt - sa_pt))
        da = float(np.linalg.norm(best_hit - sa_pt))
        db = float(np.linalg.norm(best_hit - sb_pt))
        snap_lim = min(vertex_snap_tol, 0.35 * seg_len)
        if min(da, db) <= snap_lim:
            cand_v = (sa_pt if da <= db else sb_pt).copy()
            if _is_clean_extension(ep, cand_v, target_segs):
                return cand_v

    if len(target_verts) > 0 and vertex_snap_tol > 0.0:
        d2 = np.sum((target_verts - best_hit[None, :]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if float(d2[idx]) <= vertex_snap_tol * vertex_snap_tol:
            cand_v = target_verts[idx].copy()
            if _is_clean_extension(ep, cand_v, target_segs):
                return cand_v

    # Reject long grazing hit extensions (< ~10 deg) onto best_seg
    if best_seg is not None:
        sa_pt, sb_pt = best_seg
        ext_v = best_hit - ep
        ext_len = float(np.linalg.norm(ext_v))
        seg_v = sb_pt - sa_pt
        seg_len = float(np.linalg.norm(seg_v))
        if ext_len > 4.0 and seg_len > 1e-6:
            cos_val = abs(float(np.dot(ext_v / ext_len, seg_v / seg_len)))
            if cos_val > 0.985:
                return None

    return best_hit


def prepare_guide_curves(
    guide_lines: Sequence[Sequence[tuple[float, float]]],
    core_ccw: np.ndarray,
    hole_contours: Sequence[np.ndarray],
    step_px: float,
    bbox_diag: float,
) -> list[np.ndarray]:
    """Smooth freehand guide strokes, snap endpoints to boundary, and stagger adjacent strips."""
    if not guide_lines:
        return []

    target_segs: list[tuple[np.ndarray, np.ndarray]] = []
    target_verts_list: list[np.ndarray] = [core_ccw]
    for loop in [core_ccw] + list(hole_contours):
        m = len(loop)
        for i in range(m):
            target_segs.append((loop[i], loop[(i + 1) % m]))
    for h in hole_contours:
        target_verts_list.append(h)
    target_verts = np.vstack(target_verts_list)

    max_ray = max(28.0, 2.8 * step_px, 0.28 * bbox_diag)
    max_near = max(14.0, 1.5 * step_px)
    v_snap_tol = max(3.0, 0.42 * step_px)

    out_guides: list[np.ndarray] = []
    for g_idx, poly in enumerate(guide_lines):
        if len(poly) < 2:
            continue
        arr = np.asarray(poly, dtype=np.float64)
        # Debounce dense freehand mouse strokes before spline fitting
        if len(arr) >= 6:
            arr = _dp_open(arr, tol=1.6)
        if len(arr) >= 3:
            # Keep straight 3-pt guides exact; smooth curved freehand strokes
            smooth = _catmull_rom_centripetal(arr, samples_per_seg=8)
        else:
            smooth = arr

        # Snap start & end if strictly inside core_ccw and close enough to boundary/other guides
        cur_segs = list(target_segs)
        for prev_g in out_guides:
            for k in range(len(prev_g) - 1):
                cur_segs.append((prev_g[k], prev_g[k + 1]))

        if len(smooth) >= 2 and _point_in_poly_dist((float(smooth[0, 0]), float(smooth[0, 1])), core_ccw) > 0.5:
            span = min(4, len(smooth) - 1)
            t_out = smooth[0] - smooth[span]
            snapped = _snap_endpoint_to_targets(smooth[0], t_out, cur_segs, target_verts, max_ray, max_near, v_snap_tol)
            if snapped is not None:
                smooth = np.vstack([snapped, smooth])

        if len(smooth) >= 2 and _point_in_poly_dist((float(smooth[-1, 0]), float(smooth[-1, 1])), core_ccw) > 0.5:
            span = min(4, len(smooth) - 1)
            t_out = smooth[-1] - smooth[-1 - span]
            snapped = _snap_endpoint_to_targets(smooth[-1], t_out, cur_segs, target_verts, max_ray, max_near, v_snap_tol)
            if snapped is not None:
                smooth = np.vstack([smooth, snapped])

        # Preserve exact straight multi-vertex guides if length <= 3 and collinear, else resample cleanly
        is_exact_linear_3 = len(arr) == 3 and len(smooth) == 3 and float(
            np.linalg.norm(smooth[1] - 0.5 * (smooth[0] + smooth[2]))
        ) < 1e-6
        if is_exact_linear_3:
            out_guides.append(smooth)
        else:
            phase = 0.25 if (g_idx % 2 == 1) else -0.25
            res = _resample_open_with_phase(smooth, step_px=max(8.0, step_px * 1.05), phase_shift=phase)
            # Re-ensure middle vertex of straight 3-pt guide stays if collinear
            if len(arr) == 3 and np.allclose(smooth[:3], arr):
                mid_d = np.min(np.linalg.norm(res - arr[1][None, :], axis=1))
                if mid_d > 1.5:
                    res = arr
            out_guides.append(res)

    return out_guides


def anchor_auto_feature_lines_with_indices(
    feature_lines: Sequence[np.ndarray],
    core_ccw: np.ndarray,
    hole_contours: Sequence[np.ndarray],
    guide_curves: Sequence[np.ndarray],
    step_px: float,
    simplify: float,
    bbox_diag: float,
) -> tuple[list[np.ndarray], list[int]]:
    """Filter ghost edge lines, extend endpoints, and return ``(kept_lines, original_indices)``."""
    if not feature_lines:
        return [], []

    boundary_segs: list[tuple[np.ndarray, np.ndarray]] = []
    boundary_verts_list: list[np.ndarray] = [core_ccw]
    for loop in [core_ccw] + list(hole_contours):
        m = len(loop)
        for i in range(m):
            boundary_segs.append((loop[i], loop[(i + 1) % m]))
    for h in hole_contours:
        boundary_verts_list.append(h)
    boundary_verts = np.vstack(boundary_verts_list)

    guide_segs = [
        (g[i], g[i + 1]) for g in guide_curves if len(g) >= 2 for i in range(len(g) - 1)
    ]

    closed_blocks: list[tuple[np.ndarray, int]] = []
    open_creases: list[tuple[np.ndarray, int]] = []
    sliver_snap_r = max(2.2, 0.22 * step_px)
    thin_corridor_r = max(7.5, 0.30 * step_px)
    for orig_idx, poly in enumerate(feature_lines):
        arr = np.asarray(poly, dtype=np.float64)
        if len(arr) < 2:
            continue
        is_closed = len(arr) >= 4 and float(np.linalg.norm(arr[0] - arr[-1])) < 2.0
        if is_closed:
            # Snap near-boundary vertices of closed color blocks directly onto core_ccw vertices
            # to eliminate hairline sliver triangles between color blocks and inner shell
            ring_pts = arr[:-1].copy()
            for vi in range(len(ring_pts)):
                d2_b = np.sum((core_ccw - ring_pts[vi][None, :]) ** 2, axis=1)
                min_i = int(np.argmin(d2_b))
                if float(d2_b[min_i]) <= sliver_snap_r * sliver_snap_r:
                    ring_pts[vi] = core_ccw[min_i]
            # Deduplicate consecutive identical points after snapping
            dedup_b: list[np.ndarray] = []
            for rp in ring_pts:
                if not dedup_b or float(np.linalg.norm(rp - dedup_b[-1])) > 1.5:
                    dedup_b.append(rp)
            if len(dedup_b) >= 3 and float(np.linalg.norm(dedup_b[0] - dedup_b[-1])) <= 1.5:
                dedup_b.pop()
            if len(dedup_b) >= 3:
                dedup_arr = np.asarray(dedup_b, dtype=np.float64)
                max_blk_clear = max(_point_in_poly_dist((float(p[0]), float(p[1])), core_ccw) for p in dedup_arr)
                if max_blk_clear < thin_corridor_r and abs(_polygon_signed_area(dedup_arr)) < 1.8 * step_px * step_px:
                    continue
                blk_clean = np.vstack([dedup_arr, dedup_b[0][None, :]])
                closed_blocks.append((blk_clean, orig_idx))
        else:
            open_creases.append((arr, orig_idx))

    # Sort open creases longest first so major creases become anchors for shorter branch creases
    open_creases.sort(key=lambda item: _poly_perimeter(item[0], closed=False), reverse=True)

    # Target segments start with boundary + guides + closed blocks
    anchor_segs: list[tuple[np.ndarray, np.ndarray]] = list(boundary_segs) + list(guide_segs)
    anchor_verts_list: list[np.ndarray] = [boundary_verts]
    for blk, _oi in closed_blocks:
        for i in range(len(blk) - 1):
            anchor_segs.append((blk[i], blk[i + 1]))
        anchor_verts_list.append(blk[:-1])

    max_ray = min(0.28 * bbox_diag, max(20.0, 2.4 * step_px))
    max_near = max(12.0, 1.3 * step_px)
    v_snap_tol = max(3.0, 0.42 * step_px)
    min_lone_len = max(36.0, 2.2 * step_px, 0.14 * bbox_diag)
    res_step = max(8.0, step_px * (0.78 + 0.52 * float(simplify)))

    kept_creases: list[tuple[np.ndarray, int]] = []
    for cr, orig_idx in open_creases:
        # Reject open crease segments hugging & nearly parallel to boundary (anti-double-outline ghost)
        if len(cr) >= 2:
            near_parallel_cnt = 0
            for k in range(len(cr) - 1):
                mid = 0.5 * (cr[k] + cr[k + 1])
                seg_v = cr[k + 1] - cr[k]
                sl = float(np.linalg.norm(seg_v))
                if sl < 1e-6:
                    continue
                seg_u = seg_v / sl
                best_bd = 1e9
                best_cos = 0.0
                for b0, b1 in boundary_segs:
                    d, _ = _point_to_segment_projection(mid, b0, b1)
                    if d < best_bd:
                        best_bd = d
                        bv = b1 - b0
                        bl = float(np.linalg.norm(bv))
                        if bl > 1e-6:
                            best_cos = abs(float(np.dot(seg_u, bv / bl)))
                if best_bd < 0.32 * step_px and best_cos > 0.86:
                    near_parallel_cnt += 1
            if near_parallel_cnt == max(1, len(cr) - 1):
                continue

        # Suppress creases overlapping user guide lines
        if guide_segs:
            near_g = 0
            for k in range(len(cr) - 1):
                mid = 0.5 * (cr[k] + cr[k + 1])
                if any(_point_to_segment_projection(mid, ga, gb)[0] < 0.38 * step_px for ga, gb in guide_segs):
                    near_g += 1
            if near_g >= max(1, len(cr) - 1):
                continue

        # Suppress narrow-corridor wall-hugging crease chaff where total width cannot support interior splits
        max_cr_clear = max(_point_in_poly_dist((float(p[0]), float(p[1])), core_ccw) for p in cr)
        if max_cr_clear < thin_corridor_r:
            continue

        cur_verts = np.vstack(anchor_verts_list) if anchor_verts_list else boundary_verts
        anchored_count = 0

        # Extend start endpoint
        s_in = _point_in_poly_dist((float(cr[0, 0]), float(cr[0, 1])), core_ccw)
        if s_in <= 1.5:
            anchored_count += 1
        else:
            span = min(4, len(cr) - 1)
            t0 = cr[0] - cr[span]
            hit0 = _snap_endpoint_to_targets(cr[0], t0, anchor_segs, cur_verts, max_ray, max_near, v_snap_tol)
            if hit0 is not None:
                cr = np.vstack([hit0, cr])
                anchored_count += 1

        # Extend end endpoint
        e_in = _point_in_poly_dist((float(cr[-1, 0]), float(cr[-1, 1])), core_ccw)
        if e_in <= 1.5:
            anchored_count += 1
        else:
            span = min(4, len(cr) - 1)
            t1 = cr[-1] - cr[-1 - span]
            hit1 = _snap_endpoint_to_targets(cr[-1], t1, anchor_segs, cur_verts, max_ray, max_near, v_snap_tol)
            if hit1 is not None:
                cr = np.vstack([cr, hit1])
                anchored_count += 1

        cr_len = _poly_perimeter(cr, closed=False)
        # "Quality over quantity": drop unanchored floating stubs that create starburst fans
        if anchored_count == 0 and cr_len < min_lone_len:
            continue
        if cr_len < max(12.0, 0.9 * step_px):
            continue

        cr_res = _resample_open_with_phase(cr, step_px=res_step, phase_shift=0.0)
        kept_creases.append((cr_res, orig_idx))
        for k in range(len(cr_res) - 1):
            anchor_segs.append((cr_res[k], cr_res[k + 1]))
        anchor_verts_list.append(cr_res)

    combined = closed_blocks + kept_creases
    return [item[0] for item in combined], [item[1] for item in combined]


def anchor_auto_feature_lines(
    feature_lines: Sequence[np.ndarray],
    core_ccw: np.ndarray,
    hole_contours: Sequence[np.ndarray],
    guide_curves: Sequence[np.ndarray],
    step_px: float,
    simplify: float,
    bbox_diag: float,
) -> list[np.ndarray]:
    """Filter ghost edge lines and extend dangling crease endpoints to close compartments (96.8% rule)."""
    kept_lines, _ = anchor_auto_feature_lines_with_indices(
        feature_lines=feature_lines,
        core_ccw=core_ccw,
        hole_contours=hole_contours,
        guide_curves=guide_curves,
        step_px=step_px,
        simplify=simplify,
        bbox_diag=bbox_diag,
    )
    return kept_lines


def generate_bridged_strip_interior(
    island: IslandEnvelope,
    feature_lines: Sequence[np.ndarray],
    guide_lines: Sequence[Sequence[tuple[float, float]]],
    params: MesherParams,
    include_auto_features: bool = True,
    kept_indices_out: list[int] | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]], list[np.ndarray], list[np.ndarray]]:
    """Bridge anchored feature & guide curves cleanly inside *core_contour* without starbursts.

    Returns ``(core_pts, core_tris, processed_features, processed_guides)``.
    """
    core_ccw = _ensure_ccw(island.core_contour)
    s_out = max(6.0, float(island.eff_outline_spacing_px))
    bbox_diag = float(
        math.hypot(
            core_ccw[:, 0].max() - core_ccw[:, 0].min(),
            core_ccw[:, 1].max() - core_ccw[:, 1].min(),
        )
    )

    proc_guides = prepare_guide_curves(
        guide_lines=guide_lines,
        core_ccw=core_ccw,
        hole_contours=island.hole_contours,
        step_px=s_out,
        bbox_diag=bbox_diag,
    )
    if include_auto_features:
        proc_feats, kept_idx = anchor_auto_feature_lines_with_indices(
            feature_lines=feature_lines,
            core_ccw=core_ccw,
            hole_contours=island.hole_contours,
            guide_curves=proc_guides,
            step_px=s_out,
            simplify=float(params.texture_simplify),
            bbox_diag=bbox_diag,
        )
        if kept_indices_out is not None:
            kept_indices_out.extend(kept_idx)
    else:
        proc_feats = []

    # Build clean PSLG on core_ccw (so inner_ring is NEVER dropped/broken by interior lines)
    core_env = EnvelopeResult(
        outer_contours=[core_ccw],
        primary_contours=[core_ccw],
        outer_rim_contours=[],
        hole_contours=list(island.hole_contours),
        hole_points=list(island.hole_points),
        inner_contours=[],
        sdf_raw=island.sdf_raw,
        envelope_mask_padded=island.envelope_mask_padded,
        active_mask_padded=(island.sdf_raw <= 0.0).astype(np.uint8),
        pad=island.pad,
        work_scale=island.work_scale,
        bbox_max_side=island.bbox_max_side,
        eff_outline_spacing_px=island.eff_outline_spacing_px,
        eff_interior_spacing_px=island.eff_interior_spacing_px,
        outer_rim_active=False,
    )
    pslg = build_pslg(
        envelope=core_env,
        feature_lines=proc_feats,
        guide_lines=[[(float(p[0]), float(p[1])) for p in g] for g in proc_guides],
        params=params,
        include_auto_features=bool(proc_feats),
    )

    # Compute local distance map to PSLG segments to detect ONLY genuinely large unsupported blank pockets
    # Strips bounded by guides / features remain 100% free of random interior scatter!
    from .minimal_core import _build_pslg_distance_map, _island_slenderness, _sample_hex_blank_points

    inside_mask, dist_to_seg, pad, ws, off_x, off_y = _build_pslg_distance_map(island, pslg)
    mh, mw = inside_mask.shape
    density = max(0.25, float(params.interior_density))
    r_max_full = float(np.max(np.maximum(0.0, -island.sdf_raw))) / ws
    slender = _island_slenderness(island, r_max_full)

    # Maximum pocket depth (full px) inside unsupported regions
    max_pocket_full = float(np.max(dist_to_seg[inside_mask])) / ws if np.any(inside_mask) else 0.0
    extra_pts = np.zeros((0, 2), dtype=np.float64)

    all_v = pslg.vertices
    all_s = pslg.segments

    if slender >= 2.15:
        # Pure-geometric width-gated medial spine (unified with untextured generate_slender_spine_interior)
        spine_chains = _compute_width_gated_medial_spine(core_ccw, s_out=s_out, density=density)
        if spine_chains:
            if proc_feats or proc_guides:
                feat_blank = np.full((mh, mw), 255, dtype=np.uint8)
                for cr in list(proc_feats) + list(proc_guides):
                    arr_c = np.asarray(cr, dtype=np.float64)
                    for k in range(len(arr_c) - 1):
                        p0 = (int(round((arr_c[k, 0] - off_x) * ws + pad)), int(round((arr_c[k, 1] - off_y) * ws + pad)))
                        p1 = (int(round((arr_c[k + 1, 0] - off_x) * ws + pad)), int(round((arr_c[k + 1, 1] - off_y) * ws + pad)))
                        cv2.line(feat_blank, p0, p1, 0, thickness=1)
                interior_dist = cv2.distanceTransform(feat_blank, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            else:
                interior_dist = np.full((mh, mw), 1e6, dtype=np.float32)

            min_feat_clear_w = max(5.5, 0.36 * s_out) * ws
            d_to_core = np.min(np.linalg.norm(all_v[:, None, :] - core_ccw[None, :, :], axis=2), axis=1)
            b_vid_arr = np.nonzero(d_to_core <= 0.5)[0]
            existing_segs_pts = [(all_v[u], all_v[v]) for u, v in all_s.tolist()]
            existing_seg_vids = list(all_s.tolist())

            def _spine_seg_free(pa: np.ndarray, pb: np.ndarray, skip_vert: int = -1) -> bool:
                for (su, sv), (ea, eb) in zip(existing_seg_vids, existing_segs_pts):
                    if skip_vert >= 0 and (su == skip_vert or sv == skip_vert):
                        continue
                    hit = _segment_intersection(pa, pb, ea, eb)
                    if hit is not None:
                        ta, tb = hit
                        if 1e-3 < ta < 1.0 - 1e-3 and 1e-3 < tb < 1.0 - 1e-3:
                            return False
                return True

            added_verts: list[np.ndarray] = []
            added_segs: list[list[int]] = []
            v_cursor = len(all_v)

            for ch in spine_chains:
                sub_run: list[np.ndarray] = []
                runs: list[list[np.ndarray]] = []
                for pt in ch:
                    wx = int(round((pt[0] - off_x) * ws + pad))
                    wy = int(round((pt[1] - off_y) * ws + pad))
                    if 0 <= wx < mw and 0 <= wy < mh and inside_mask[wy, wx] and interior_dist[wy, wx] >= min_feat_clear_w:
                        sub_run.append(pt)
                    else:
                        if len(sub_run) >= 2:
                            runs.append(sub_run)
                        sub_run = []
                if len(sub_run) >= 2:
                    runs.append(sub_run)

                for run in runs:
                    run_arr = np.asarray(run, dtype=np.float64)
                    ok_pairs: list[tuple[int, int]] = []
                    base_idx = v_cursor
                    for idx_r in range(len(run_arr) - 1):
                        if _spine_seg_free(run_arr[idx_r], run_arr[idx_r + 1]):
                            ok_pairs.append((idx_r, idx_r + 1))
                    if not ok_pairs:
                        continue
                    added_verts.append(run_arr)
                    for i0_r, i1_r in ok_pairs:
                        added_segs.append([base_idx + i0_r, base_idx + i1_r])
                        existing_segs_pts.append((run_arr[i0_r], run_arr[i1_r]))
                        existing_seg_vids.append([base_idx + i0_r, base_idx + i1_r])

                    if len(b_vid_arr) > 0:
                        if (0, 1) in ok_pairs:
                            d_r = np.linalg.norm(all_v[b_vid_arr] - run_arr[0][None, :], axis=1)
                            ir = int(b_vid_arr[int(np.argmin(d_r))])
                            if _spine_seg_free(all_v[ir], run_arr[0], skip_vert=ir):
                                added_segs.append([ir, base_idx])
                                existing_segs_pts.append((all_v[ir], run_arr[0]))
                                existing_seg_vids.append([ir, base_idx])
                        last_k = len(run_arr) - 1
                        if (last_k - 1, last_k) in ok_pairs:
                            d_t = np.linalg.norm(all_v[b_vid_arr] - run_arr[-1][None, :], axis=1)
                            it = int(b_vid_arr[int(np.argmin(d_t))])
                            if _spine_seg_free(all_v[it], run_arr[-1], skip_vert=it):
                                added_segs.append([base_idx + last_k, it])
                                existing_segs_pts.append((run_arr[-1], all_v[it]))
                                existing_seg_vids.append([base_idx + last_k, it])

                    v_cursor += len(run_arr)

            added_spine = False
            if added_verts and added_segs:
                all_v = np.vstack([all_v] + added_verts)
                all_s = np.vstack([all_s, np.asarray(added_segs, dtype=np.int32)])
                added_spine = True
        else:
            added_spine = False
    else:
        added_spine = False

    # Post-spine residual blank-pocket support: fills wide areas around lone partial red lines
    # so 15+ boundary vertices never radiate into one starburst point.
    if added_spine:
        pslg_cur = PslgData(
            vertices=all_v,
            segments=all_s,
            segment_tiers=np.zeros(len(all_s), dtype=np.int32),
            holes=pslg.holes,
        )
        inside_mask2, dist_to_seg2, _, _, _, _ = _build_pslg_distance_map(island, pslg_cur)
        resid_pocket_full = float(np.max(dist_to_seg2[inside_mask2])) / ws if np.any(inside_mask2) else 0.0
    else:
        inside_mask2, dist_to_seg2 = inside_mask, dist_to_seg
        resid_pocket_full = max_pocket_full

    if resid_pocket_full > max(26.0, 0.78 * s_out / math.sqrt(density)) and (
        proc_feats or added_spine or params.interior_refinement > 0.01
    ):
        support_step = max(24.0, (s_out * 1.02) / max(0.40, density))
        extra_pts = _sample_hex_blank_points(
            inside_mask=inside_mask2,
            dist_to_seg=dist_to_seg2,
            pad=pad,
            work_scale=ws,
            off_x=off_x,
            off_y=off_y,
            spacing_full=support_step,
            min_dist_factor=0.68,
        )

    if len(extra_pts) > 0:
        all_v = np.vstack([all_v, extra_pts])
    # Pure constrained Delaunay ("p") unless user explicitly requests min_angle_deg >= 10 in Advanced Settings
    use_q = float(params.min_angle_deg) if params.min_angle_deg >= 10.0 else 0.0
    pts, tris = _triangulate_raw(all_v, all_s, holes=pslg.holes, min_angle_deg=use_q)

    # Optimize non-locked diagonals for clean fat alternating triangles
    locked = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in all_s.tolist()}
    tris = _optimize_quad_diagonals_strip(pts, tris, locked_edges=locked, passes=4)

    return pts, tris, proc_feats, proc_guides
