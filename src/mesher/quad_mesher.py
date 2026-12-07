"""Topology Mode: Regular Quad / Grid mesh generator (OBB or Axis aligned, clipped by default)."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .alpha_envelope import EnvelopeResult
from .params import MesherParams


def generate_quad_mesh(
    envelope: EnvelopeResult,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate a regular triangulated quad grid covering the outer Alpha envelope."""
    all_outer = np.vstack(envelope.outer_contours).astype(np.float32)

    if params.quad_align_mode == "obb":
        (cx, cy), (bw, bh), angle_deg = cv2.minAreaRect(all_outer)
        if bw < 1.0:
            bw = 4.0
        if bh < 1.0:
            bh = 4.0
        rad = math.radians(angle_deg)
        axis_u = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
        axis_v = np.array([-math.sin(rad), math.cos(rad)], dtype=np.float64)
        center = np.array([cx, cy], dtype=np.float64)
        rel = all_outer.astype(np.float64) - center[None, :]
        proj_u = rel @ axis_u
        proj_v = rel @ axis_v
        u_min, u_max = float(proj_u.min()) - 0.5, float(proj_u.max()) + 0.5
        v_min, v_max = float(proj_v.min()) - 0.5, float(proj_v.max()) + 0.5
    else:
        center = np.array([0.0, 0.0], dtype=np.float64)
        axis_u = np.array([1.0, 0.0], dtype=np.float64)
        axis_v = np.array([0.0, 1.0], dtype=np.float64)
        u_min, u_max = float(all_outer[:, 0].min()) - 0.5, float(all_outer[:, 0].max()) + 0.5
        v_min, v_max = float(all_outer[:, 1].min()) - 0.5, float(all_outer[:, 1].max()) + 0.5

    span_u = max(2.0, u_max - u_min)
    span_v = max(2.0, v_max - v_min)
    density = max(0.25, float(params.density_scale))
    step = max(4.0, float(params.quad_step_px) / density)

    cols = max(2, int(math.ceil(span_u / step)))
    rows = max(2, int(math.ceil(span_v / step)))

    u_coords = np.linspace(u_min, u_max, cols + 1)
    v_coords = np.linspace(v_min, v_max, rows + 1)

    grid_pts = np.zeros((rows + 1, cols + 1, 2), dtype=np.float64)
    for r, vv in enumerate(v_coords):
        for c, uu in enumerate(u_coords):
            grid_pts[r, c] = center + uu * axis_u + vv * axis_v

    env_mask = envelope.envelope_mask_padded > 0
    pad = envelope.pad
    ws = envelope.work_scale
    mh, mw = env_mask.shape

    keep_cell = np.ones((rows, cols), dtype=bool)
    if params.quad_clip_to_envelope:
        keep_cell[:] = False
        for r in range(rows):
            for c in range(cols):
                corners = np.array(
                    [
                        grid_pts[r, c],
                        grid_pts[r, c + 1],
                        grid_pts[r + 1, c + 1],
                        grid_pts[r + 1, c],
                    ],
                    dtype=np.float64,
                )
                corners_w = corners * ws + pad
                xs = np.round(corners_w[:, 0]).astype(np.int32)
                ys = np.round(corners_w[:, 1]).astype(np.int32)
                x0 = max(0, int(xs.min()) - 1)
                x1 = min(mw - 1, int(xs.max()) + 1)
                y0 = max(0, int(ys.min()) - 1)
                y1 = min(mh - 1, int(ys.max()) + 1)
                if x1 < x0 or y1 < y0:
                    continue
                sub_env = env_mask[y0 : y1 + 1, x0 : x1 + 1]
                if not np.any(sub_env):
                    continue
                cell_poly = np.round(corners_w - np.array([x0, y0])).astype(np.int32)
                cell_mask = np.zeros_like(sub_env, dtype=np.uint8)
                cv2.fillPoly(cell_mask, [cell_poly], 1)
                if np.any((cell_mask > 0) & sub_env):
                    keep_cell[r, c] = True

        if not np.any(keep_cell):
            keep_cell[:] = True

    vert_index: dict[tuple[int, int], int] = {}
    points: list[tuple[float, float]] = []
    triangles: list[tuple[int, int, int]] = []

    def get_vid(r: int, c: int) -> int:
        key = (r, c)
        if key in vert_index:
            return vert_index[key]
        idx = len(points)
        p = grid_pts[r, c]
        points.append((float(p[0]), float(p[1])))
        vert_index[key] = idx
        return idx

    mid_r = rows / 2.0
    mid_c = cols / 2.0

    for r in range(rows):
        for c in range(cols):
            if not keep_cell[r, c]:
                continue
            i00 = get_vid(r, c)
            i10 = get_vid(r, c + 1)
            i01 = get_vid(r + 1, c)
            i11 = get_vid(r + 1, c + 1)

            if params.quad_diagonal_mode == "uniform":
                use_diag_a = True
            elif params.quad_diagonal_mode == "diamond":
                use_diag_a = ((r + 0.5 < mid_r) == (c + 0.5 < mid_c))
            else:
                use_diag_a = ((r + c) % 2 == 0)

            if use_diag_a:
                triangles.append((i00, i10, i11))
                triangles.append((i00, i11, i01))
            else:
                triangles.append((i00, i10, i01))
                triangles.append((i10, i11, i01))

    return points, triangles
