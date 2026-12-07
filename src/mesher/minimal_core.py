"""Minimal-core, uniform-fill, and anti-starburst supported-CDT topology generators."""

from __future__ import annotations

import math
from collections import deque
from typing import Sequence

import cv2
import numpy as np
import triangle as tr

from .alpha_envelope import (
    EnvelopeResult,
    IslandEnvelope,
    _bilinear_sample,
    _marching_squares_closed,
    _resample_staggered_ring,
)
from .macro_texture import _dp_open, _prune_skeleton_stubs
from .params import MesherParams
from .pslg_noding import PslgData, build_pslg
from .rgb_features import _zhang_suen_thinning


def island_to_envelope(island: IslandEnvelope, params: MesherParams) -> EnvelopeResult:
    """Wrap a single *IslandEnvelope* into an *EnvelopeResult* for PSLG/CDT helpers."""
    inner_list = [island.inner_ring] if island.inner_ring is not None else []
    return EnvelopeResult(
        outer_contours=[island.outer_contour],
        primary_contours=[island.outer_contour],
        outer_rim_contours=[island.outer_contour] if params.outer_margin_px >= 2.0 else [],
        hole_contours=list(island.hole_contours),
        hole_points=list(island.hole_points),
        inner_contours=inner_list,
        sdf_raw=island.sdf_raw,
        envelope_mask_padded=island.envelope_mask_padded,
        active_mask_padded=(island.sdf_raw <= 0.0).astype(np.uint8),
        pad=island.pad,
        work_scale=island.work_scale,
        bbox_max_side=island.bbox_max_side,
        eff_outline_spacing_px=island.eff_outline_spacing_px,
        eff_interior_spacing_px=island.eff_interior_spacing_px,
        outer_rim_active=params.outer_margin_px >= 2.0,
    )


def _island_slenderness(island: IslandEnvelope, r_max_full: float) -> float:
    """Curvature-invariant slenderness ratio (>= 2.15 for curved hair locks, legs, ribbons)."""
    disk_area = math.pi * max(1.0, r_max_full) ** 2
    return max(float(island.aspect_ratio), float(island.area_px) / disk_area)


def _triangulate_pslg_with_points(
    pslg: PslgData,
    extra_pts: np.ndarray,
    min_angle_deg: float = 0.0,
    steiner_cap: int | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Run Shewchuk Triangle on *pslg* + optional *extra_pts*, compacting unused vertices."""
    if len(extra_pts) > 0:
        all_verts = np.vstack([pslg.vertices, extra_pts])
    else:
        all_verts = pslg.vertices

    tri_in: dict[str, object] = {
        "vertices": all_verts,
        "segments": pslg.segments,
    }
    if len(pslg.holes) > 0:
        tri_in["holes"] = pslg.holes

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

    out_verts = np.asarray(res["vertices"], dtype=np.float64)
    out_tris = np.asarray(res["triangles"], dtype=np.int32)
    if len(out_tris) == 0:
        return [], []

    used = np.unique(out_tris.ravel())
    remap = np.full(len(out_verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    compact_v = out_verts[used]
    compact_t = remap[out_tris]

    points = [(float(x), float(y)) for x, y in compact_v]
    triangles: list[tuple[int, int, int]] = []
    for i0, i1, i2 in compact_t.tolist():
        p0, p1, p2 = points[i0], points[i1], points[i2]
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area2) <= 1e-8:
            continue
        triangles.append((i0, i2, i1) if area2 < 0.0 else (i0, i1, i2))
    return points, triangles


def _build_local_inside_mask(island: IslandEnvelope) -> tuple[np.ndarray, int, float, float, float]:
    """Return inside mask in island's local padded working coordinates."""
    pad = island.pad
    ws = island.work_scale
    x0, y0, _x1, _y1 = island.bbox_full
    crop_x0 = int(round(x0 * ws))
    crop_y0 = int(round(y0 * ws))
    off_x = crop_x0 / ws
    off_y = crop_y0 / ws

    mh, mw = island.envelope_mask_padded.shape
    inside = np.zeros((mh, mw), dtype=np.uint8)
    # Build local mask inside core_contour
    core_poly = island.core_contour
    outer_local = np.round((core_poly - np.array([off_x, off_y])) * ws + pad).astype(np.int32)
    cv2.fillPoly(inside, [outer_local], 1)
    for hpoly in island.hole_contours:
        h_local = np.round((hpoly - np.array([off_x, off_y])) * ws + pad).astype(np.int32)
        cv2.fillPoly(inside, [h_local], 0)
    return inside > 0, pad, ws, off_x, off_y


def _build_pslg_distance_map(
    island: IslandEnvelope,
    pslg: PslgData,
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    """Rasterize PSLG segments inside *island* and return ``(inside_mask, dist_to_pslg, pad, ws, off_x, off_y)``."""
    inside_mask, pad, ws, off_x, off_y = _build_local_inside_mask(island)
    mh, mw = inside_mask.shape
    seg_img = np.ones((mh, mw), dtype=np.uint8)
    for u, v in pslg.segments:
        p0 = np.round((pslg.vertices[u] - np.array([off_x, off_y])) * ws + pad).astype(np.int32)
        p1 = np.round((pslg.vertices[v] - np.array([off_x, off_y])) * ws + pad).astype(np.int32)
        cv2.line(seg_img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 0, thickness=1)
    dist_to_seg = cv2.distanceTransform(seg_img, cv2.DIST_L2, 3)
    return inside_mask, dist_to_seg, pad, ws, off_x, off_y


def _longest_skeleton_trunk(skel: np.ndarray) -> np.ndarray | None:
    """Find the longest simple trunk path in an 8-connected skeleton via 2-pass BFS."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 3:
        return None
    nodes = set(zip(xs.tolist(), ys.tolist()))
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in nodes:
        nbrs = [(x + dx, y + dy) for dx, dy in offsets if (x + dx, y + dy) in nodes]
        if nbrs:
            adj[(x, y)] = nbrs
    if not adj:
        return None

    def bfs_farthest(start: tuple[int, int]) -> tuple[tuple[int, int], dict[tuple[int, int], tuple[int, int] | None]]:
        q: deque[tuple[int, int]] = deque([start])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        last = start
        while q:
            cur = q.popleft()
            last = cur
            for nb in adj.get(cur, ()):
                if nb not in parent:
                    parent[nb] = cur
                    q.append(nb)
        return last, parent

    seed = next(iter(adj))
    u, _ = bfs_farthest(seed)
    v, parent = bfs_farthest(u)
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = v
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()
    if len(path) < 3:
        return None
    return np.asarray(path, dtype=np.float64)


def _resample_open_uniform(pts: np.ndarray, step_px: float) -> np.ndarray:
    """Uniformly resample an open polyline at *step_px* arc-length intervals."""
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < 1e-6:
        return pts
    n_seg = max(2, min(48, int(round(total / max(6.0, step_px)))))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, n_seg + 1)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def _extract_curved_medial_spine(
    island: IslandEnvelope,
    spine_step_full: float,
) -> np.ndarray | None:
    """Extract a smooth curved medial-axis polyline strictly inside *island*'s shell."""
    x0, y0, _x1, _y1 = island.bbox_full
    ws = island.work_scale
    pad = island.pad
    off_x = int(round(x0 * ws)) / ws
    off_y = int(round(y0 * ws)) / ws
    inv_s = 1.0 / ws

    dist_in = np.maximum(0.0, -island.sdf_raw)
    r_max_w = float(np.max(dist_in))
    if r_max_w < 2.5:
        return None

    # Combine core depth mask with local SDF ridge so thin tapered tails remain connected
    dil = cv2.dilate(dist_in, np.ones((5, 5), np.uint8))
    ridge = (dist_in >= 1.5) & (dist_in >= 0.88 * dil)
    core = (dist_in >= max(1.5, 0.28 * r_max_w)) | ridge
    core_u8 = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    skel = _zhang_suen_thinning(core_u8 > 0)
    mh, mw = dist_in.shape
    stub_px = max(6, int(round(0.04 * math.hypot(mh, mw))))
    skel = _prune_skeleton_stubs(skel, max_stub_px=stub_px)
    trunk = _longest_skeleton_trunk(skel)

    if trunk is None or len(trunk) < 4:
        # Fallback to weighted PCA ridge if shape is tiny
        ys, xs = np.nonzero(dist_in >= max(1.0, 0.25 * r_max_w))
        if len(xs) < 6:
            return None
        pts_w = np.column_stack([xs, ys]).astype(np.float64)
        mean = np.mean(pts_w, axis=0)
        centered = pts_w - mean
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, int(np.argmax(eigvals))]
        proj = centered @ major
        p_min, p_max = float(np.min(proj)), float(np.max(proj))
        if p_max - p_min < 6.0:
            return None
        edges = np.linspace(p_min, p_max, 9)
        pts_list: list[np.ndarray] = []
        for b in range(8):
            in_bin = (proj >= edges[b]) & (proj <= edges[b + 1])
            if np.any(in_bin):
                w = dist_in[ys[in_bin], xs[in_bin]] ** 2
                ws_sum = float(np.sum(w))
                if ws_sum > 1e-6:
                    pts_list.append(np.sum(pts_w[in_bin] * w[:, None], axis=0) / ws_sum)
        if len(pts_list) < 2:
            return None
        trunk = np.asarray(pts_list, dtype=np.float64)

    # Smooth trunk coordinates in working space
    sm = trunk.copy()
    if len(sm) >= 5:
        for _ in range(3):
            nxt = sm.copy()
            nxt[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
            sm = nxt

    # Filter points to keep strict clearance inside the outer boundary
    min_clear_w = max(2.0, min(r_max_w * 0.55, 0.38 * island.eff_outline_spacing_px * ws))
    sdfs = _bilinear_sample(island.sdf_raw, sm)
    keep_idx = np.where(sdfs <= -min_clear_w)[0]
    if len(keep_idx) < 2:
        keep_idx = np.where(sdfs <= -1.2)[0]
    if len(keep_idx) < 2:
        return None
    sm = sm[keep_idx[0] : keep_idx[-1] + 1]

    arr_full = (sm - float(pad)) * inv_s + np.array([off_x, off_y], dtype=np.float64)
    res_full = _resample_open_uniform(arr_full, step_px=spine_step_full)
    tol = max(2.0, spine_step_full * 0.12)
    simp = _dp_open(res_full, tol=tol)
    if len(simp) < 2:
        return None
    return _resample_open_uniform(simp, step_px=spine_step_full)


def _sample_hex_blank_points(
    inside_mask: np.ndarray,
    dist_to_seg: np.ndarray,
    pad: int,
    work_scale: float,
    off_x: float,
    off_y: float,
    spacing_full: float,
    min_dist_factor: float = 0.72,
) -> np.ndarray:
    """Sample sparse regular hexagonal support points strictly in blank interior zones."""
    ys, xs = np.nonzero(inside_mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    dx = max(5.0, spacing_full * work_scale)
    dy = dx * math.sqrt(3.0) * 0.5
    min_seg_dist = min_dist_factor * dx

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    mh, mw = inside_mask.shape
    inv_s = 1.0 / work_scale

    pts: list[tuple[float, float]] = []
    row = 0
    y = y_min + 0.5 * dy
    while y <= y_max - 0.5 * dy:
        x_offset = 0.5 * dx if (row % 2 == 1) else 0.0
        x = x_min + 0.5 * dx + x_offset
        while x <= x_max - 0.5 * dx:
            ix, iy = int(round(x)), int(round(y))
            if 0 <= ix < mw and 0 <= iy < mh:
                if inside_mask[iy, ix] and dist_to_seg[iy, ix] >= min_seg_dist:
                    pts.append(((x - pad) * inv_s + off_x, (y - pad) * inv_s + off_y))
            x += dx
        y += dy
        row += 1
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def generate_cdt_island(
    island: IslandEnvelope,
    feature_lines: Sequence[np.ndarray],
    guide_lines: Sequence[Sequence[tuple[float, float]]],
    params: MesherParams,
    include_auto_features: bool = True,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Direct structure-line CDT bridging for a single island with explicit shell stitching."""
    from .contour_smooth import stitch_shell_and_core_mesh
    from .planar_bridge import generate_bridged_strip_interior

    c_pts, c_tris, _, _ = generate_bridged_strip_interior(
        island=island,
        feature_lines=feature_lines,
        guide_lines=guide_lines,
        params=params,
        include_auto_features=include_auto_features,
    )
    if island.inner_ring is not None and island.shell_tris:
        return stitch_shell_and_core_mesh(
            island.outer_contour,
            island.inner_ring,
            c_pts,
            c_tris,
            shell_tris=island.shell_tris,
            extra_inner_rings=island.extra_inner_rings,
        )
    return c_pts, c_tris


def generate_supported_cdt_island(
    island: IslandEnvelope,
    feature_lines: Sequence[np.ndarray],
    guide_lines: Sequence[Sequence[tuple[float, float]]],
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Structured strip bridging with dangling-endpoint anchoring and explicit shell stitching."""
    from .contour_smooth import stitch_shell_and_core_mesh
    from .planar_bridge import generate_bridged_strip_interior

    c_pts, c_tris, _, _ = generate_bridged_strip_interior(
        island=island,
        feature_lines=feature_lines,
        guide_lines=guide_lines,
        params=params,
        include_auto_features=True,
    )
    if island.inner_ring is not None and island.shell_tris:
        return stitch_shell_and_core_mesh(
            island.outer_contour,
            island.inner_ring,
            c_pts,
            c_tris,
            shell_tris=island.shell_tris,
            extra_inner_rings=island.extra_inner_rings,
        )
    return c_pts, c_tris


def generate_minimal_core_island(
    island: IslandEnvelope,
    params: MesherParams,
    guide_lines: Sequence[Sequence[tuple[float, float]]] = (),
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate structured minimal-core topology: concentric/pole (blob) or curved spine (slender)."""
    from .contour_smooth import stitch_shell_and_core_mesh
    from .planar_bridge import (
        generate_blob_interior,
        generate_bridged_strip_interior,
        generate_slender_spine_interior,
    )

    if guide_lines:
        c_pts, c_tris, _, _ = generate_bridged_strip_interior(
            island=island,
            feature_lines=[],
            guide_lines=guide_lines,
            params=params,
            include_auto_features=False,
        )
    else:
        ws = island.work_scale
        dist_in = np.maximum(0.0, -island.sdf_raw)
        r_max_full = float(np.max(dist_in)) / ws
        slender = _island_slenderness(island, r_max_full)
        if (
            slender >= 2.15
            and not island.hole_contours
            and len(island.core_contour) > 6
            and island.area_px > 450.0
        ):
            c_pts, c_tris = generate_slender_spine_interior(island, params)
        else:
            c_pts, c_tris = generate_blob_interior(island, params)

    if island.inner_ring is not None and island.shell_tris:
        return stitch_shell_and_core_mesh(
            island.outer_contour,
            island.inner_ring,
            c_pts,
            c_tris,
            shell_tris=island.shell_tris,
            extra_inner_rings=island.extra_inner_rings,
        )
    return c_pts, c_tris


def generate_uniform_fill_island(
    island: IslandEnvelope,
    params: MesherParams,
    guide_lines: Sequence[Sequence[tuple[float, float]]] = (),
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate uniform Cubism/Umamo-style hexagonal interior fill inside *core_contour*."""
    from .contour_smooth import stitch_shell_and_core_mesh
    from .planar_bridge import prepare_guide_curves

    core_ccw = island.core_contour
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
        feature_lines=[],
        guide_lines=[[(float(p[0]), float(p[1])) for p in g] for g in proc_guides],
        params=params,
        include_auto_features=False,
    )

    inside_mask, dist_to_seg, pad, ws, off_x, off_y = _build_pslg_distance_map(island, pslg)
    density = max(0.25, float(params.interior_density))
    spacing_full = max(6.0, island.eff_outline_spacing_px / density)
    extra_arr = _sample_hex_blank_points(
        inside_mask=inside_mask,
        dist_to_seg=dist_to_seg,
        pad=pad,
        work_scale=ws,
        off_x=off_x,
        off_y=off_y,
        spacing_full=spacing_full,
        min_dist_factor=0.45,
    )
    min_ang = max(18.0, float(params.min_angle_deg))
    c_pts, c_tris = _triangulate_pslg_with_points(
        pslg=pslg,
        extra_pts=extra_arr,
        min_angle_deg=min_ang,
    )
    if island.inner_ring is not None and island.shell_tris:
        return stitch_shell_and_core_mesh(
            island.outer_contour,
            island.inner_ring,
            c_pts,
            c_tris,
            shell_tris=island.shell_tris,
            extra_inner_rings=island.extra_inner_rings,
        )
    return c_pts, c_tris
