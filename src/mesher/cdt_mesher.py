"""Topology Mode 1: Structure-line direct-bridging CDT with optional on-demand refinement."""

from __future__ import annotations

import math

import cv2
import numpy as np
import triangle as tr

from .alpha_envelope import EnvelopeResult
from .params import MesherParams
from .pslg_noding import PslgData
from .rgb_features import RgbFeatureResult


def _build_interior_masks_work(
    envelope: EnvelopeResult,
    pslg: PslgData,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Build inside polygon & segment distance maps at working resolution (<= 1024px)."""
    pad = envelope.pad
    ws = envelope.work_scale
    mh, mw = envelope.envelope_mask_padded.shape

    inside = np.zeros((mh, mw), dtype=np.uint8)
    for poly in envelope.outer_contours:
        pts = np.round(poly * ws + pad).astype(np.int32)
        cv2.fillPoly(inside, [pts], 1)
    for hpoly in envelope.hole_contours:
        pts = np.round(hpoly * ws + pad).astype(np.int32)
        cv2.fillPoly(inside, [pts], 0)

    seg_img = np.ones((mh, mw), dtype=np.uint8)
    for u, v in pslg.segments:
        p0 = np.round(pslg.vertices[u] * ws + pad).astype(np.int32)
        p1 = np.round(pslg.vertices[v] * ws + pad).astype(np.int32)
        cv2.line(seg_img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 0, thickness=1)

    dist_to_seg = cv2.distanceTransform(seg_img, cv2.DIST_L2, 3)
    return inside > 0, dist_to_seg, pad, ws


def _sample_uniform_hex_work(
    inside_mask: np.ndarray,
    dist_to_seg: np.ndarray,
    pad: int,
    work_scale: float,
    spacing_full: float,
) -> np.ndarray:
    ys, xs = np.nonzero(inside_mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    dx = max(4.0, spacing_full * work_scale)
    dy = dx * math.sqrt(3.0) * 0.5
    min_seg_dist = 0.45 * dx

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
                    pts.append(((x - pad) * inv_s, (y - pad) * inv_s))
            x += dx
        y += dy
        row += 1

    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _sample_adaptive_importance_work(
    inside_mask: np.ndarray,
    dist_to_seg: np.ndarray,
    pad: int,
    work_scale: float,
    rgb_features: RgbFeatureResult,
    base_spacing_full: float,
    density_boost: float,
    only_high_gradient: bool,
) -> np.ndarray:
    """Sample adaptive points at working resolution; optionally skip flat blank zones."""
    ys, xs = np.nonzero(inside_mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    gmap = rgb_features.gradient_map
    gh, gw = gmap.shape
    g_scale = rgb_features.work_scale
    mh, mw = inside_mask.shape
    inv_s = 1.0 / work_scale

    base_w = max(4.0, base_spacing_full * work_scale)
    min_w = max(3.5, base_w / (1.0 + max(0.0, density_boost)))
    step = max(2.2, min_w * 0.65)

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    grid_x = np.arange(x_min + 0.5 * step, x_max, step)
    grid_y = np.arange(y_min + 0.5 * step, y_max, step)
    if len(grid_x) == 0 or len(grid_y) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    xx, yy = np.meshgrid(grid_x, grid_y)
    cand_x = xx.ravel()
    cand_y = yy.ravel()

    rng = np.random.default_rng(42)
    cand_x = cand_x + rng.uniform(-0.28 * step, 0.28 * step, size=len(cand_x))
    cand_y = cand_y + rng.uniform(-0.28 * step, 0.28 * step, size=len(cand_y))

    ix = np.clip(np.round(cand_x).astype(np.int32), 0, mw - 1)
    iy = np.clip(np.round(cand_y).astype(np.int32), 0, mh - 1)
    valid = inside_mask[iy, ix]
    if not np.any(valid):
        return np.zeros((0, 2), dtype=np.float64)

    cand_x, cand_y = cand_x[valid], cand_y[valid]
    ix, iy = ix[valid], iy[valid]

    ux = np.clip(np.round((cand_x - pad) * inv_s * g_scale).astype(np.int32), 0, gw - 1)
    uy = np.clip(np.round((cand_y - pad) * inv_s * g_scale).astype(np.int32), 0, gh - 1)
    imp = gmap[uy, ux].astype(np.float64)

    if only_high_gradient:
        keep_grad = imp >= 0.28
        if not np.any(keep_grad):
            return np.zeros((0, 2), dtype=np.float64)
        cand_x, cand_y, ix, iy, imp = (
            cand_x[keep_grad],
            cand_y[keep_grad],
            ix[keep_grad],
            iy[keep_grad],
            imp[keep_grad],
        )

    local_r = np.clip(base_w / (1.0 + max(0.0, density_boost) * imp), min_w, base_w)
    keep_clear = dist_to_seg[iy, ix] >= (0.46 * local_r)
    if not np.any(keep_clear):
        return np.zeros((0, 2), dtype=np.float64)

    cand_x, cand_y, imp, local_r = cand_x[keep_clear], cand_y[keep_clear], imp[keep_clear], local_r[keep_clear]
    order = np.argsort(-(imp + rng.random(len(imp)) * 0.05))

    cell_size = max(4.0, base_w)
    spatial_hash: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    accepted: list[tuple[float, float]] = []

    for idx in order.tolist():
        px = float(cand_x[idx])
        py = float(cand_y[idx])
        r = float(local_r[idx])
        gx = int(math.floor(px / cell_size))
        gy = int(math.floor(py / cell_size))
        conflict = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ax, ay, ar in spatial_hash.get((gx + dx, gy + dy), ()):
                    min_d = 0.86 * min(r, ar)
                    if (px - ax) ** 2 + (py - ay) ** 2 < min_d * min_d:
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                break
        if not conflict:
            spatial_hash.setdefault((gx, gy), []).append((px, py, r))
            accepted.append(((px - pad) * inv_s, (py - pad) * inv_s))

    return np.array(accepted, dtype=np.float64) if accepted else np.zeros((0, 2), dtype=np.float64)


def _run_triangle_cdt(
    pslg: PslgData,
    interior_pts: np.ndarray,
    min_angle_deg: float,
    max_area: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if len(interior_pts) > 0:
        all_verts = np.vstack([pslg.vertices, interior_pts])
    else:
        all_verts = pslg.vertices

    tri_in: dict[str, np.ndarray] = {
        "vertices": all_verts.astype(np.float64),
        "segments": pslg.segments.astype(np.int32),
    }
    if len(pslg.holes) > 0:
        tri_in["holes"] = pslg.holes.astype(np.float64)

    if min_angle_deg < 10.0 and max_area is None:
        # Pure structure-line constrained Delaunay: zero Steiner scatter, clean long triangles
        opts = "p"
    elif min_angle_deg < 10.0:
        opts = f"pDa{max_area:.2f}"
    elif max_area is None:
        q_ang = min(33.0, float(min_angle_deg))
        opts = f"pDq{q_ang:.2f}"
    else:
        q_ang = min(33.0, float(min_angle_deg))
        opts = f"pDq{q_ang:.2f}a{max_area:.2f}"

    res = tr.triangulate(tri_in, opts)
    if "triangles" not in res or len(res["triangles"]) == 0:
        res = tr.triangulate(tri_in, "p")

    return np.asarray(res["vertices"], dtype=np.float64), np.asarray(res["triangles"], dtype=np.int32)


def generate_cdt_mesh(
    envelope: EnvelopeResult,
    pslg: PslgData,
    rgb_features: RgbFeatureResult,
    params: MesherParams,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """Generate structure-line direct CDT mesh with optional on-demand interior refinement."""
    inside_mask, dist_to_seg, pad, ws = _build_interior_masks_work(envelope, pslg)

    ref_strength = float(params.interior_refinement)
    spacing_full = envelope.eff_interior_spacing_px
    if ref_strength > 0.01:
        spacing_full = max(6.0, spacing_full / (0.65 + 1.35 * ref_strength))

    min_angle = float(params.min_angle_deg)
    best_verts: np.ndarray | None = None
    best_tris: np.ndarray | None = None

    max_iters = 4 if params.vertex_budget > 0 else 1
    for _it in range(max_iters):
        has_grad = np.any(rgb_features.gradient_map >= 0.25)

        if ref_strength <= 0.01:
            if params.rgb_mode == "density_weight" and has_grad and params.rgb_density_boost > 0.05:
                # Only sample along actual high-gradient shading bands, never in blank zones
                interior_pts = _sample_adaptive_importance_work(
                    inside_mask=inside_mask,
                    dist_to_seg=dist_to_seg,
                    pad=pad,
                    work_scale=ws,
                    rgb_features=rgb_features,
                    base_spacing_full=spacing_full,
                    density_boost=params.rgb_density_boost,
                    only_high_gradient=True,
                )
            else:
                interior_pts = np.zeros((0, 2), dtype=np.float64)
            max_area = None
        else:
            if params.rgb_mode in ("density_weight", "hybrid") and has_grad and params.rgb_density_boost > 0.05:
                interior_pts = _sample_adaptive_importance_work(
                    inside_mask=inside_mask,
                    dist_to_seg=dist_to_seg,
                    pad=pad,
                    work_scale=ws,
                    rgb_features=rgb_features,
                    base_spacing_full=spacing_full,
                    density_boost=params.rgb_density_boost,
                    only_high_gradient=False,
                )
            else:
                interior_pts = _sample_uniform_hex_work(
                    inside_mask=inside_mask,
                    dist_to_seg=dist_to_seg,
                    pad=pad,
                    work_scale=ws,
                    spacing_full=spacing_full,
                )
            max_area = max(16.0, params.max_area_factor * 0.5 * (spacing_full * spacing_full))

        out_verts, out_tris = _run_triangle_cdt(
            pslg=pslg,
            interior_pts=interior_pts,
            min_angle_deg=min_angle,
            max_area=max_area,
        )
        best_verts, best_tris = out_verts, out_tris

        if params.vertex_budget <= 0 or len(out_verts) <= params.vertex_budget:
            break

        ratio = math.sqrt(len(out_verts) / max(1, params.vertex_budget))
        spacing_full = min(260.0, spacing_full * max(1.18, ratio * 1.12))
        if min_angle >= 10.0:
            min_angle = max(0.0, min_angle - 4.0)

    assert best_verts is not None and best_tris is not None

    used = np.unique(best_tris.ravel())
    remap = np.full(len(best_verts), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    compact_verts = best_verts[used]
    compact_tris = remap[best_tris]

    points = [(float(x), float(y)) for x, y in compact_verts]
    triangles: list[tuple[int, int, int]] = []
    for i0, i1, i2 in compact_tris.tolist():
        p0, p1, p2 = points[i0], points[i1], points[i2]
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area2) <= 1e-8:
            continue
        triangles.append((i0, i2, i1) if area2 < 0.0 else (i0, i1, i2))

    return points, triangles
