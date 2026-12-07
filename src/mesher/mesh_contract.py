"""Mesh geometry telemetry and quality/coverage contract verifier (<=1024px fast audit)."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from .params import MesherParams
from .types import MeshMetrics


def _downsample_mask_max(mask: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """Fast conservative block-OR downsampling: True if any pixel in block is True."""
    u8 = (mask.astype(np.uint8)) * 255
    return cv2.resize(u8, (dst_w, dst_h), interpolation=cv2.INTER_AREA) > 0


def evaluate_mesh_metrics(
    points: Sequence[tuple[float, float]],
    triangles: Sequence[tuple[int, int, int]],
    rgba: np.ndarray,
    params: MesherParams,
    elapsed_ms: float = 0.0,
    fallback_stage: str = "none",
    outer_rim_active: bool = False,
    auto_feature_line_count: int = 0,
) -> MeshMetrics:
    """Compute geometric quality, Alpha/soft-Alpha coverage, overlap, and contract status."""
    n_verts = len(points)
    n_tris = len(triangles)
    failures: list[str] = []

    if n_verts < 3 or n_tris < 1:
        failures.append(f"Insufficient geometry (V={n_verts}, T={n_tris})")
        return MeshMetrics(
            vertex_count=n_verts,
            triangle_count=n_tris,
            min_angle_deg=0.0,
            p5_angle_deg=0.0,
            max_aspect_ratio=float("inf"),
            alpha_coverage_ratio=0.0,
            soft_alpha_coverage_ratio=0.0,
            overlap_ratio=0.0,
            flipped_triangle_count=0,
            elapsed_ms=elapsed_ms,
            outer_rim_active=outer_rim_active,
            fallback_stage=fallback_stage,
            passed_contract=False,
            contract_failures=failures,
        )

    if n_verts > 32767:
        failures.append(f"Vertex count {n_verts} exceeds Cubism short-array limit 32767")

    pts = np.asarray(points, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int32)

    p0 = pts[tris[:, 0]]
    p1 = pts[tris[:, 1]]
    p2 = pts[tris[:, 2]]

    e01 = np.linalg.norm(p1 - p0, axis=1)
    e12 = np.linalg.norm(p2 - p1, axis=1)
    e20 = np.linalg.norm(p0 - p2, axis=1)

    eps = 1e-9
    a = np.maximum(e12, eps)
    b = np.maximum(e20, eps)
    c = np.maximum(e01, eps)

    cos_A = np.clip((b * b + c * c - a * a) / (2.0 * b * c), -1.0, 1.0)
    cos_B = np.clip((a * a + c * c - b * b) / (2.0 * a * c), -1.0, 1.0)
    cos_C = np.clip((a * a + b * b - c * c) / (2.0 * a * b), -1.0, 1.0)

    all_angs = np.concatenate(
        [np.degrees(np.arccos(cos_A)), np.degrees(np.arccos(cos_B)), np.degrees(np.arccos(cos_C))]
    )
    min_angle_deg = float(np.min(all_angs))
    p5_angle_deg = float(np.percentile(all_angs, 5))

    signed_area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (
        p1[:, 1] - p0[:, 1]
    ) * (p2[:, 0] - p0[:, 0])
    flipped_count = int(np.count_nonzero(signed_area2 <= 1e-8))
    if flipped_count > 0:
        failures.append(f"{flipped_count} flipped or zero-area triangles")

    abs_area2 = np.abs(signed_area2)
    longest = np.maximum(np.maximum(e01, e12), e20)
    aspect = (longest * longest) / np.maximum(abs_area2, eps)
    max_aspect_ratio = float(np.max(aspect))

    # Fast coverage & overlap audit (capped at <= 1024 px on longest dimension)
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    mask_thresh_full = alpha >= params.alpha_threshold
    mask_soft_full = alpha >= 1

    min_x = min(0.0, float(pts[:, 0].min()))
    max_x = max(float(w), float(pts[:, 0].max()))
    min_y = min(0.0, float(pts[:, 1].min()))
    max_y = max(float(h), float(pts[:, 1].max()))

    pad_x = max(2, int(math.ceil(-min_x)) + 2)
    pad_y = max(2, int(math.ceil(-min_y)) + 2)
    cw = max(w + pad_x + 2, int(math.ceil(max_x)) + pad_x + 2)
    ch = max(h + pad_y + 2, int(math.ceil(max_y)) + pad_y + 2)

    # Scale: 2x for small parts <= 512px, down to <= 1024px for large layers
    max_c = max(cw, ch)
    if max_c <= 512:
        raster_scale = 2.0
    elif max_c <= 1024:
        raster_scale = 1.0
    else:
        raster_scale = 1024.0 / float(max_c)

    rw = max(8, int(round(cw * raster_scale)))
    rh = max(8, int(round(ch * raster_scale)))
    buf = np.zeros((rh, rw), dtype=np.uint8)

    pts_scaled = np.round((pts + np.array([pad_x, pad_y])) * raster_scale).astype(np.int32)
    tri_polys = [pts_scaled[t] for t in tris]
    cv2.fillPoly(buf, tri_polys, 1)

    # Crop corresponding image region in buf
    cx0 = int(round(pad_x * raster_scale))
    cy0 = int(round(pad_y * raster_scale))
    cx1 = min(rw, max(cx0 + 1, int(round((pad_x + w) * raster_scale))))
    cy1 = min(rh, max(cy0 + 1, int(round((pad_y + h) * raster_scale))))
    crop_w = cx1 - cx0
    crop_h = cy1 - cy0
    cov_crop = buf[cy0:cy1, cx0:cx1] > 0

    if crop_w == w and crop_h == h:
        mask_thresh = mask_thresh_full
        mask_soft = mask_soft_full
    else:
        mask_thresh = _downsample_mask_max(mask_thresh_full, crop_w, crop_h)
        mask_soft = _downsample_mask_max(mask_soft_full, crop_w, crop_h)

    n_thresh = int(np.count_nonzero(mask_thresh))
    n_soft = int(np.count_nonzero(mask_soft))
    alpha_cov = float(np.count_nonzero(cov_crop & mask_thresh)) / n_thresh if n_thresh > 0 else 1.0
    soft_cov = float(np.count_nonzero(cov_crop & mask_soft)) / n_soft if n_soft > 0 else 1.0

    total_tri_area = float(0.5 * np.sum(abs_area2))
    union_area = float(np.count_nonzero(buf)) / (raster_scale * raster_scale)
    overlap_ratio = max(0.0, (total_tri_area - union_area) / max(1.0, total_tri_area))

    if n_thresh > 0 and alpha_cov < 0.985:
        failures.append(f"alpha_coverage_ratio={alpha_cov:.4f} < 0.985")
    if params.alpha_threshold <= 7 and n_soft > 0 and soft_cov < 0.98:
        failures.append(f"soft_alpha_coverage_ratio={soft_cov:.4f} < 0.980")
    if overlap_ratio > 0.025:
        failures.append(f"overlap_ratio={overlap_ratio:.4f} > 0.025")

    return MeshMetrics(
        vertex_count=n_verts,
        triangle_count=n_tris,
        min_angle_deg=min_angle_deg,
        p5_angle_deg=p5_angle_deg,
        max_aspect_ratio=max_aspect_ratio,
        alpha_coverage_ratio=alpha_cov,
        soft_alpha_coverage_ratio=soft_cov,
        overlap_ratio=overlap_ratio,
        flipped_triangle_count=flipped_count,
        elapsed_ms=elapsed_ms,
        outer_rim_active=outer_rim_active,
        fallback_stage=fallback_stage,
        passed_contract=len(failures) == 0,
        contract_failures=failures,
        auto_feature_line_count=auto_feature_line_count,
    )
