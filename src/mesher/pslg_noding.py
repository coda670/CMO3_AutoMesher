"""PSLG planarization: boundary loops, guide lines, inner rings, and RGB feature lines."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .alpha_envelope import EnvelopeResult
from .params import MesherParams


@dataclass
class PslgData:
    """Normalized Planar Straight-Line Graph ready for Shewchuk Triangle."""

    vertices: np.ndarray  # (N, 2) float64
    segments: np.ndarray  # (M, 2) int32
    segment_tiers: np.ndarray  # (M,) int32 (0=boundary, 1=guide, 2=inner, 3=rgb_feature)
    holes: np.ndarray  # (K, 2) float64 or empty (0, 2)


def _point_in_polygons(
    pt: tuple[float, float],
    outers: list[np.ndarray],
    holes: list[np.ndarray],
    min_margin: float = 0.0,
) -> bool:
    inside_outer = False
    for poly in outers:
        dist = cv2.pointPolygonTest(poly.astype(np.float32), pt, True)
        if dist >= min_margin:
            inside_outer = True
            break
    if not inside_outer:
        return False
    for hpoly in holes:
        dist = cv2.pointPolygonTest(hpoly.astype(np.float32), pt, True)
        if dist > -min_margin:
            return False
    return True


def _segment_intersection(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    eps: float = 1e-8,
) -> tuple[float, float] | None:
    da = a1 - a0
    db = b1 - b0
    denom = float(da[0] * db[1] - da[1] * db[0])
    if abs(denom) < eps:
        return None
    diff = b0 - a0
    t = float((diff[0] * db[1] - diff[1] * db[0]) / denom)
    u = float((diff[0] * da[1] - diff[1] * da[0]) / denom)
    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        return (max(0.0, min(1.0, t)), max(0.0, min(1.0, u)))
    return None


def _point_to_segment_projection(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[float, float]:
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    t = max(0.0, min(1.0, float(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), t


def _clip_polyline_to_envelope(
    poly: np.ndarray,
    outers: list[np.ndarray],
    holes: list[np.ndarray],
    boundary_segs: list[tuple[np.ndarray, np.ndarray]],
    min_clearance: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(poly) - 1):
        p0 = poly[i]
        p1 = poly[i + 1]
        if float(np.linalg.norm(p1 - p0)) < 1e-3:
            continue
        ts = [0.0, 1.0]
        for b0, b1 in boundary_segs:
            hit = _segment_intersection(p0, p1, b0, b1)
            if hit is not None:
                t, _ = hit
                if 1e-4 < t < 1.0 - 1e-4:
                    ts.append(t)
        ts.sort()
        clean_ts = [ts[0]]
        for t in ts[1:]:
            if t - clean_ts[-1] > 1e-4:
                clean_ts.append(t)
        for j in range(len(clean_ts) - 1):
            t0, t1 = clean_ts[j], clean_ts[j + 1]
            s0 = p0 + t0 * (p1 - p0)
            s1 = p0 + t1 * (p1 - p0)
            if float(np.linalg.norm(s1 - s0)) < 1.0:
                continue
            mid = 0.5 * (s0 + s1)
            if _point_in_polygons((float(mid[0]), float(mid[1])), outers, holes, min_margin=min_clearance):
                kept.append((s0, s1))
    return kept


def _suppress_near_guides(
    segs: list[tuple[np.ndarray, np.ndarray]],
    guide_segs: list[tuple[np.ndarray, np.ndarray]],
    suppression_radius: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if not guide_segs or suppression_radius <= 0.0:
        return segs
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for a, b in segs:
        mid = 0.5 * (a + b)
        too_close = False
        for ga, gb in guide_segs:
            d, _ = _point_to_segment_projection(mid, ga, gb)
            if d < suppression_radius:
                too_close = True
                break
        if not too_close:
            out.append((a, b))
    return out


def _snap_and_merge_segments(
    raw_segments: list[tuple[np.ndarray, np.ndarray, int]],
    merge_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not raw_segments:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    ordered = sorted(raw_segments, key=lambda item: item[2])
    verts: list[np.ndarray] = []
    vert_tiers: list[int] = []
    cell_size = max(merge_tol * 2.0, 2.0)
    grid: dict[tuple[int, int], list[int]] = {}

    def get_or_add_vert(pt: np.ndarray, tier: int, tol: float) -> int:
        gx = int(math.floor(pt[0] / cell_size))
        gy = int(math.floor(pt[1] / cell_size))
        best_idx = -1
        best_d2 = tol * tol
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for idx in grid.get((gx + dx, gy + dy), ()):
                    d = verts[idx] - pt
                    d2 = float(d[0] * d[0] + d[1] * d[1])
                    if d2 <= best_d2:
                        best_d2 = d2
                        best_idx = idx
        if best_idx >= 0:
            return best_idx
        new_idx = len(verts)
        verts.append(pt.astype(np.float64))
        vert_tiers.append(tier)
        grid.setdefault((gx, gy), []).append(new_idx)
        return new_idx

    seg_list: list[tuple[int, int, int]] = []
    for p0, p1, tier in ordered:
        tol = 0.35 if tier == 0 else merge_tol
        i0 = get_or_add_vert(p0, tier, tol)
        i1 = get_or_add_vert(p1, tier, tol)
        if i0 != i1:
            seg_list.append((i0, i1, tier))

    v_arr = np.array(verts, dtype=np.float64)
    for _pass in range(3):
        n_segs = len(seg_list)
        splits: dict[int, list[tuple[float, int]]] = {}
        changed = False

        p_a = np.array([v_arr[s[0]] for s in seg_list])
        p_b = np.array([v_arr[s[1]] for s in seg_list])
        min_x = np.minimum(p_a[:, 0], p_b[:, 0]) - merge_tol
        max_x = np.maximum(p_a[:, 0], p_b[:, 0]) + merge_tol
        min_y = np.minimum(p_a[:, 1], p_b[:, 1]) - merge_tol
        max_y = np.maximum(p_a[:, 1], p_b[:, 1]) + merge_tol

        new_verts_list = v_arr.tolist()

        def _add_split_vert(pt: np.ndarray, tier: int) -> int:
            nonlocal new_verts_list
            arr_cur = np.array(new_verts_list, dtype=np.float64)
            d2 = np.sum((arr_cur - pt[None, :]) ** 2, axis=1)
            min_idx = int(np.argmin(d2))
            if float(d2[min_idx]) <= (0.85 * merge_tol) ** 2:
                return min_idx
            idx = len(new_verts_list)
            new_verts_list.append([float(pt[0]), float(pt[1])])
            vert_tiers.append(tier)
            return idx

        for i in range(n_segs):
            i0, i1, t_i = seg_list[i]
            a0, a1 = v_arr[i0], v_arr[i1]
            for j in range(i + 1, n_segs):
                if (
                    max_x[i] < min_x[j]
                    or max_x[j] < min_x[i]
                    or max_y[i] < min_y[j]
                    or max_y[j] < min_y[i]
                ):
                    continue
                j0, j1, t_j = seg_list[j]
                if i0 == j0 or i0 == j1 or i1 == j0 or i1 == j1:
                    continue
                b0, b1 = v_arr[j0], v_arr[j1]
                hit = _segment_intersection(a0, a1, b0, b1)
                if hit is not None:
                    ti, tj = hit
                    ix_pt = a0 + ti * (a1 - a0)
                    v_ix = _add_split_vert(ix_pt, min(t_i, t_j))
                    if 1e-4 < ti < 1.0 - 1e-4 and v_ix not in (i0, i1):
                        splits.setdefault(i, []).append((ti, v_ix))
                        changed = True
                    if 1e-4 < tj < 1.0 - 1e-4 and v_ix not in (j0, j1):
                        splits.setdefault(j, []).append((tj, v_ix))
                        changed = True
                else:
                    t_tol = min(0.8, 0.5 * merge_tol)
                    for vid, vp in ((j0, b0), (j1, b1)):
                        dist, t_proj = _point_to_segment_projection(vp, a0, a1)
                        if dist <= t_tol and 1e-3 < t_proj < 1.0 - 1e-3 and vid not in (i0, i1):
                            splits.setdefault(i, []).append((t_proj, vid))
                            changed = True
                    for vid, vp in ((i0, a0), (i1, a1)):
                        dist, t_proj = _point_to_segment_projection(vp, b0, b1)
                        if dist <= t_tol and 1e-3 < t_proj < 1.0 - 1e-3 and vid not in (j0, j1):
                            splits.setdefault(j, []).append((t_proj, vid))
                            changed = True

        v_arr = np.array(new_verts_list, dtype=np.float64)
        if not changed:
            break

        next_segs: list[tuple[int, int, int]] = []
        for idx, (u, v, tier) in enumerate(seg_list):
            if idx not in splits:
                next_segs.append((u, v, tier))
            else:
                pts_along = sorted(splits[idx], key=lambda x: x[0])
                chain = [u] + [vid for _, vid in pts_along] + [v]
                for k in range(len(chain) - 1):
                    if chain[k] != chain[k + 1]:
                        next_segs.append((chain[k], chain[k + 1], tier))
        seg_list = next_segs

    edge_map: dict[tuple[int, int], int] = {}
    for u, v, tier in seg_list:
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        if key not in edge_map or tier < edge_map[key]:
            edge_map[key] = tier

    min_stub = max(2.5, merge_tol * 1.5)
    deg: dict[int, int] = {}
    for u, v in edge_map:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    pruned_map: dict[tuple[int, int], int] = {}
    for (u, v), tier in edge_map.items():
        if tier >= 2 and (deg.get(u, 0) == 1 or deg.get(v, 0) == 1):
            if float(np.linalg.norm(v_arr[u] - v_arr[v])) < min_stub:
                continue
        pruned_map[(u, v)] = tier
    edge_map = pruned_map

    # Remove grazing wedge edges (tier >= 3) that share a vertex at < 9 deg with a same/higher priority edge
    deg = {}
    adj: dict[int, list[tuple[int, int]]] = {}
    for (u, v), tier in edge_map.items():
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
        adj.setdefault(u, []).append((v, tier))
        adj.setdefault(v, []).append((u, tier))

    filtered_map: dict[tuple[int, int], int] = {}
    for (u, v), tier in edge_map.items():
        drop = False
        if tier >= 3:
            uv_vec = v_arr[v] - v_arr[u]
            uv_len = float(np.linalg.norm(uv_vec))
            if uv_len > 1e-6:
                for anchor, other, ov_vec in ((u, v, uv_vec), (v, u, -uv_vec)):
                    ov_u = ov_vec / uv_len
                    for w, tier_uw in adj.get(anchor, ()):
                        if w == other or tier_uw > tier:
                            continue
                        uw_vec = v_arr[w] - v_arr[anchor]
                        uw_len = float(np.linalg.norm(uw_vec))
                        if uw_len < 0.75 * uv_len or uw_len < 1e-6:
                            continue
                        cos_ang = float(np.dot(ov_u, uw_vec / uw_len))
                        if cos_ang > 0.9877:
                            d_proj, _ = _point_to_segment_projection(v_arr[other], v_arr[anchor], v_arr[w])
                            if deg.get(other, 0) <= 2 or d_proj <= 0.20 * uv_len:
                                drop = True
                                break
                    if drop:
                        break
        if not drop:
            filtered_map[(u, v)] = tier
    edge_map = filtered_map

    used_verts = sorted({idx for e in edge_map for idx in e})
    remap = {old: new for new, old in enumerate(used_verts)}
    final_verts = v_arr[used_verts]
    final_segs = np.array([[remap[u], remap[v]] for (u, v) in edge_map], dtype=np.int32)
    final_tiers = np.array([edge_map[k] for k in edge_map], dtype=np.int32)
    return final_verts, final_segs, final_tiers


def build_pslg(
    envelope: EnvelopeResult,
    feature_lines: list[np.ndarray],
    guide_lines: list[list[tuple[float, float]]],
    params: MesherParams,
    include_auto_features: bool = True,
) -> PslgData:
    """Combine Alpha contours, guide lines, inner rings, and RGB features into a clean PSLG."""
    raw_segments: list[tuple[np.ndarray, np.ndarray, int]] = []
    boundary_segs: list[tuple[np.ndarray, np.ndarray]] = []

    eff_out = envelope.eff_outline_spacing_px
    eff_int = envelope.eff_interior_spacing_px

    # Tier 0: Outer and hole contours
    for loop in envelope.outer_contours + envelope.hole_contours:
        n = len(loop)
        for i in range(n):
            p0 = loop[i]
            p1 = loop[(i + 1) % n]
            raw_segments.append((p0, p1, 0))
            boundary_segs.append((p0, p1))

    # Tier 1: User manual guide lines
    guide_segs: list[tuple[np.ndarray, np.ndarray]] = []
    for poly in guide_lines:
        if len(poly) < 2:
            continue
        arr = np.array(poly, dtype=np.float64)
        clipped = _clip_polyline_to_envelope(
            arr,
            envelope.outer_contours,
            envelope.hole_contours,
            boundary_segs,
            min_clearance=0.25,
        )
        for s0, s1 in clipped:
            raw_segments.append((s0, s1, 1))
            guide_segs.append((s0, s1))

    # Tier 3: Automatic RGB hard feature polylines
    auto_segs: list[tuple[np.ndarray, np.ndarray]] = []
    if include_auto_features and feature_lines:
        min_clear = max(3.0, 0.25 * min(eff_out, eff_int))
        for poly in feature_lines:
            if len(poly) < 2:
                continue
            auto_segs.extend(
                _clip_polyline_to_envelope(
                    poly,
                    envelope.outer_contours,
                    envelope.hole_contours,
                    boundary_segs,
                    min_clearance=min_clear,
                )
            )
        auto_segs = _suppress_near_guides(
            auto_segs,
            guide_segs,
            suppression_radius=max(4.0, 0.35 * eff_int),
        )

    # Tier 2: Inner / tight primary ring contours
    interior_constraints = guide_segs + auto_segs
    inner_suppress = max(3.0, 0.28 * min(eff_out, eff_int))
    for loop in envelope.inner_contours:
        n = len(loop)
        for i in range(n):
            p0 = loop[i]
            p1 = loop[(i + 1) % n]
            mid = 0.5 * (p0 + p1)
            if not _point_in_polygons(
                (float(mid[0]), float(mid[1])),
                envelope.outer_contours,
                envelope.hole_contours,
                min_margin=1.5,
            ):
                continue
            if interior_constraints and any(
                _point_to_segment_projection(mid, ca, cb)[0] < inner_suppress
                for ca, cb in interior_constraints
            ):
                continue
            raw_segments.append((p0, p1, 2))

    for s0, s1 in auto_segs:
        raw_segments.append((s0, s1, 3))

    merge_tol = max(2.0, min(14.0, 0.16 * min(eff_out, eff_int)))
    verts, segs, tiers = _snap_and_merge_segments(raw_segments, merge_tol=merge_tol)
    holes_arr = (
        np.array(envelope.hole_points, dtype=np.float64)
        if envelope.hole_points
        else np.zeros((0, 2), dtype=np.float64)
    )
    return PslgData(
        vertices=verts,
        segments=segs,
        segment_tiers=tiers,
        holes=holes_arr,
    )
