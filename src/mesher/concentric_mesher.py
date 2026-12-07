"""Topology Mode: Concentric SDF ring mesh generator for iris, sclera, and round soft blush."""

from __future__ import annotations

import math

import cv2
import numpy as np
import triangle as tr

from .alpha_envelope import (
    EnvelopeResult,
    _ensure_ccw,
    _marching_squares_closed,
    _polygon_signed_area,
    _simplify_closed_with_indices,
)
from .params import MesherParams
from .pslg_noding import PslgData, _snap_and_merge_segments


def _resample_ring_by_count(
    poly: np.ndarray,
    count: int,
    ref_center: np.ndarray,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Resample a closed CCW ring to *count* vertices, phase-aligned + optional stagger offset."""
    n = len(poly)
    if n < 3 or count < 3:
        return poly
    # Rotate start index to vertex closest to angle 0 (+X) around ref_center
    angles = np.arctan2(poly[:, 1] - ref_center[1], poly[:, 0] - ref_center[0])
    start_idx = int(np.argmin(np.abs(angles)))
    ordered = np.roll(poly, -start_idx, axis=0)
    closed = np.vstack([ordered, ordered[0:1]])
    diffs = np.diff(closed, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-4:
        return poly[:3]
    step = total / float(count)
    ts = ((np.arange(count, dtype=np.float64) + phase_offset) * step) % total
    xs = np.interp(ts, cum, closed[:, 0])
    ys = np.interp(ts, cum, closed[:, 1])
    return np.column_stack([xs, ys])


def _ring_perimeter(poly: np.ndarray) -> float:
    closed = np.vstack([poly, poly[0:1]])
    return float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))


def generate_concentric_mesh(
    envelope: EnvelopeResult,
    params: MesherParams,
    guide_lines: list[list[tuple[float, float]]] | None = None,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate concentric inward SDF rings with radial bridging and optional center vertex."""
    work_scale = envelope.work_scale
    inv_scale = 1.0 / work_scale
    pad = envelope.pad
    sdf_raw = envelope.sdf_raw
    sdf_smooth = cv2.GaussianBlur(sdf_raw, (0, 0), 1.0)
    mh, mw = sdf_raw.shape

    raw_segments: list[tuple[np.ndarray, np.ndarray, int]] = []
    center_vertices: list[np.ndarray] = []
    extra_rings_overlay: list[np.ndarray] = []

    # Outer contours (outer protection rim if active, else tight boundary)
    for loop in envelope.outer_contours + envelope.hole_contours:
        n = len(loop)
        for i in range(n):
            raw_segments.append((loop[i], loop[(i + 1) % n], 0))

    # If outer rim is active, also include tight primary contour if well-separated
    if envelope.outer_rim_active and params.outer_margin_px >= 3.5:
        for loop in envelope.primary_contours:
            # Verify tight loop sits cleanly inside outer_contours
            n = len(loop)
            for i in range(n):
                p0, p1 = loop[i], loop[(i + 1) % n]
                mid = 0.5 * (p0 + p1)
                if any(
                    cv2.pointPolygonTest(op.astype(np.float32), (float(mid[0]), float(mid[1])), True) >= 2.0
                    for op in envelope.outer_contours
                ):
                    raw_segments.append((p0, p1, 2))

    # Generate concentric inward rings for each primary component
    for p_loop in envelope.primary_contours:
        comp_mask = np.zeros((mh, mw), dtype=np.uint8)
        poly_w = np.round(p_loop * work_scale + pad).astype(np.int32)
        cv2.fillPoly(comp_mask, [poly_w], 1)
        for h_loop in envelope.hole_contours:
            h_w = np.round(h_loop * work_scale + pad).astype(np.int32)
            cv2.fillPoly(comp_mask, [h_w], 0)

        dist_in = cv2.distanceTransform(comp_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        r_max_w = float(np.max(dist_in))
        if r_max_w < 3.0:
            continue

        cy_w, cx_w = np.unravel_index(int(np.argmax(dist_in)), dist_in.shape)
        center_full = np.array([(cx_w - pad) * inv_scale, (cy_w - pad) * inv_scale], dtype=np.float64)
        outer_perim = _ring_perimeter(p_loop)
        outer_count = max(8, len(p_loop))

        density = max(0.25, float(params.density_scale))
        n_rings = max(1, params.concentric_rings)
        if params.ring_spacing_px > 0.5:
            step_w = (params.ring_spacing_px / density) * work_scale
            levels_w = [r for r in [step_w * (i + 1) for i in range(n_rings)] if r < r_max_w * 0.88]
        else:
            # Evenly space inward from primary contour to ~82% of peak radius
            levels_w = [r_max_w * (i + 1) / (n_rings + (0.6 if params.center_point else 0.1)) for i in range(n_rings)]
            levels_w = [r for r in levels_w if r < r_max_w * 0.90]

        dist_smooth = cv2.GaussianBlur(dist_in, (0, 0), 1.0)
        for ring_idx, lv_w in enumerate(levels_w):
            iso_loops = _marching_squares_closed(-dist_smooth, level=-lv_w)
            for il in iso_loops:
                if abs(_polygon_signed_area(il)) < 12.0:
                    continue
                ordered = _ensure_ccw(il)
                idxs = _simplify_closed_with_indices(
                    ordered,
                    tol_px=max(0.4, params.outline_simplify_tol_px * work_scale),
                    max_step_px=max(4.0, envelope.eff_outline_spacing_px * work_scale),
                )
                ring_full = (ordered[idxs] - float(pad)) * inv_scale
                if len(ring_full) < 4:
                    continue
                perim = _ring_perimeter(ring_full)
                target_cnt = max(6, int(round(outer_count * (perim / max(1.0, outer_perim)))))
                phase = 0.5 if (ring_idx % 2 == 0) else 0.0
                ring_res = _resample_ring_by_count(ring_full, target_cnt, center_full, phase_offset=phase)
                extra_rings_overlay.append(ring_res)
                for i in range(len(ring_res)):
                    raw_segments.append((ring_res[i], ring_res[(i + 1) % len(ring_res)], 2))

        if params.center_point and not envelope.hole_contours:
            center_vertices.append(center_full)

    # Optional manual guide lines
    if guide_lines:
        for gl in guide_lines:
            for i in range(len(gl) - 1):
                raw_segments.append((np.array(gl[i]), np.array(gl[i + 1]), 1))

    merge_tol = max(1.0, min(3.0, 0.10 * envelope.eff_outline_spacing_px))
    verts, segs, tiers = _snap_and_merge_segments(raw_segments, merge_tol=merge_tol)
    pslg = PslgData(
        vertices=verts,
        segments=segs,
        segment_tiers=tiers,
        holes=(
            np.array(envelope.hole_points, dtype=np.float64)
            if envelope.hole_points
            else np.zeros((0, 2), dtype=np.float64)
        ),
    )

    if center_vertices:
        # Filter center vertices that lie too close to any existing ring vertex
        kept_centers: list[np.ndarray] = []
        for cv in center_vertices:
            if len(pslg.vertices) == 0 or float(np.min(np.linalg.norm(pslg.vertices - cv[None, :], axis=1))) >= 2.0:
                kept_centers.append(cv)
        all_verts = np.vstack([pslg.vertices, np.array(kept_centers, dtype=np.float64)]) if kept_centers else pslg.vertices
    else:
        all_verts = pslg.vertices

    tri_in: dict[str, np.ndarray] = {
        "vertices": all_verts.astype(np.float64),
        "segments": pslg.segments.astype(np.int32),
    }
    if len(pslg.holes) > 0:
        tri_in["holes"] = pslg.holes.astype(np.float64)

    # Pure constrained Delaunay ("p"): clean radial bridge between concentric rings, zero scatter!
    res = tr.triangulate(tri_in, "p")
    out_verts = np.asarray(res["vertices"], dtype=np.float64)
    out_tris = np.asarray(res["triangles"], dtype=np.int32)

    used = np.unique(out_tris.ravel())
    remap = np.full(len(out_verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    compact_verts = out_verts[used]
    compact_tris = remap[out_tris]

    points = [(float(x), float(y)) for x, y in compact_verts]
    triangles: list[tuple[int, int, int]] = []
    for i0, i1, i2 in compact_tris.tolist():
        p0, p1, p2 = points[i0], points[i1], points[i2]
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area2) <= 1e-8:
            continue
        triangles.append((i0, i2, i1) if area2 < 0.0 else (i0, i1, i2))

    # Expose concentric rings in overlays for visualization
    envelope.inner_contours = list(envelope.inner_contours) + extra_rings_overlay
    return points, triangles
