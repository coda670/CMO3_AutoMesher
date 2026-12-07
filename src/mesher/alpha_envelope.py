"""Channel 1: Low-Alpha soft-edge SDF envelope, explicit outer rim, and 1024px working cap."""

from __future__ import annotations

import math
import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .contour_smooth import build_staggered_double_ring, build_staggered_double_rings, smooth_and_resample_loop
from .params import MesherParams, resolve_effective_spacing

MAX_WORK_SIDE = 1024

_ENV_LOCK = threading.Lock()
_ENV_RESULT_CACHE: OrderedDict[tuple, tuple[list["IslandEnvelope"], "EnvelopeResult"]] = OrderedDict()
_ALPHA_PREP_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, float, int, int, float]] = OrderedDict()
_SDF_LOCAL_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_GLOBAL_SDF_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_MS_LOOP_CACHE: OrderedDict[tuple, list[np.ndarray]] = OrderedDict()


def clear_alpha_envelope_caches() -> None:
    """Clear Alpha envelope L1/L2 caches."""
    with _ENV_LOCK:
        _ENV_RESULT_CACHE.clear()
        _ALPHA_PREP_CACHE.clear()
        _SDF_LOCAL_CACHE.clear()
        _GLOBAL_SDF_CACHE.clear()
        _MS_LOOP_CACHE.clear()


def _alpha_fingerprint(alpha: np.ndarray) -> tuple:
    """Full-content blake2b fingerprint (shape + dtype + data hash)."""
    digest = hashlib.blake2b(np.ascontiguousarray(alpha).data, digest_size=16).digest()
    return (tuple(int(s) for s in alpha.shape), str(alpha.dtype), digest)


def _crop_island_mask(mask: np.ndarray) -> dict:
    """Crop *mask* to its nonzero bbox; return IslandEnvelope kwargs."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        x0 = y0 = x1 = y1 = 0
    else:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    return {
        "mask_crop": np.array(mask[y0:y1, x0:x1], dtype=bool, copy=True),
        "mask_bbox_work": (x0, y0, x1, y1),
        "mask_work_shape": (int(mask.shape[0]), int(mask.shape[1])),
    }


@dataclass
class EnvelopeResult:
    """Extracted outer, rim, tight-primary, hole, and inner contours in full Raster px space."""

    outer_contours: list[np.ndarray]  # Outermost enclosing contour(s)
    primary_contours: list[np.ndarray]  # Tight boundary contour(s)
    outer_rim_contours: list[np.ndarray]  # Sparse outer protection rim (empty if rim disabled)
    hole_contours: list[np.ndarray]
    hole_points: list[tuple[float, float]]
    inner_contours: list[np.ndarray]
    sdf_raw: np.ndarray  # Working-resolution SDF
    envelope_mask_padded: np.ndarray  # Working-resolution mask of outermost envelope
    active_mask_padded: np.ndarray  # Working-resolution active alpha mask
    pad: int  # Working-resolution padding
    work_scale: float  # <= 1.0 (work_coord = full_coord * work_scale)
    bbox_max_side: float  # Full-resolution active bbox max side
    eff_outline_spacing_px: float  # Full-resolution effective outline spacing
    eff_interior_spacing_px: float  # Full-resolution effective interior spacing
    outer_rim_active: bool


@dataclass
class IslandEnvelope:
    """Independent per-island shell geometry in full Raster pixel coordinates."""

    island_id: int
    bbox_full: tuple[int, int, int, int]  # (x0, y0, x1, y1) inclusive-exclusive
    bbox_max_side: float
    area_px: float
    aspect_ratio: float  # OBB major / minor >= 1.0
    outer_contour: np.ndarray  # (N, 2) CCW outer shell in full px
    hole_contours: list[np.ndarray]
    hole_points: list[tuple[float, float]]
    inner_ring: np.ndarray | None  # Optional staggered inner ring in full px
    mask_crop: np.ndarray  # bbox-cropped bool mask of original alpha island (work res)
    mask_bbox_work: tuple[int, int, int, int]  # (x0, y0, x1, y1) of mask_crop in work grid
    mask_work_shape: tuple[int, int]  # (work_h, work_w)
    envelope_mask_padded: np.ndarray  # (mh, mw) uint8 mask of outer shell
    sdf_raw: np.ndarray  # (mh, mw) float32 SDF for this island
    pad: int
    work_scale: float
    eff_outline_spacing_px: float
    eff_interior_spacing_px: float
    shell_tris: list[tuple[int, int, int]] = field(default_factory=list)
    extra_inner_rings: list[np.ndarray] = field(default_factory=list)

    @property
    def island_mask_work(self) -> np.ndarray:
        """Restore full (work_h, work_w) bool mask (transient allocation)."""
        out = np.zeros(self.mask_work_shape, dtype=bool)
        x0, y0, x1, y1 = self.mask_bbox_work
        out[y0:y1, x0:x1] = self.mask_crop
        return out

    def island_mask_window(self, wy0: int, wy1: int, wx0: int, wx1: int) -> np.ndarray:
        """Return full-grid mask window [wy0:wy1, wx0:wx1] without allocating the full mask."""
        out = np.zeros((max(0, wy1 - wy0), max(0, wx1 - wx0)), dtype=bool)
        x0, y0, x1, y1 = self.mask_bbox_work
        ix0, iy0 = max(x0, wx0), max(y0, wy0)
        ix1, iy1 = min(x1, wx1), min(y1, wy1)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = self.mask_crop[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        return out

    @property
    def core_contour(self) -> np.ndarray:
        """Return inner ring boundary when explicit double-ring shell is active, else outer_contour."""
        if self.inner_ring is not None and self.shell_tris:
            return self.inner_ring
        return self.outer_contour

    @property
    def core_contours(self) -> list[np.ndarray]:
        """Return all active inner core boundary loops, or `[outer_contour]` if single-ring."""
        if self.inner_ring is not None and self.shell_tris:
            return [self.inner_ring] + list(self.extra_inner_rings)
        return [self.outer_contour]


def _bilinear_sample(grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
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
    v00 = grid[y0, x0]
    v10 = grid[y0, x1]
    v01 = grid[y1, x0]
    v11 = grid[y1, x1]
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


def _marching_squares_closed(field: np.ndarray, level: float) -> list[np.ndarray]:
    """Extract closed iso-contours at ``field == level`` using Marching Squares."""
    f = field.astype(np.float64) - float(level)
    f = np.where(np.abs(f) < 1e-7, 1e-7, f)

    tl = f[:-1, :-1] <= 0.0
    tr = f[:-1, 1:] <= 0.0
    br = f[1:, 1:] <= 0.0
    bl = f[1:, :-1] <= 0.0
    code = (
        (tl.astype(np.uint8) << 3)
        | (tr.astype(np.uint8) << 2)
        | (br.astype(np.uint8) << 1)
        | bl.astype(np.uint8)
    )

    seg_table: dict[int, list[tuple[int, int]]] = {
        1: [(3, 2)],
        2: [(2, 1)],
        3: [(3, 1)],
        4: [(1, 0)],
        5: [(3, 0), (1, 2)],
        6: [(2, 0)],
        7: [(3, 0)],
        8: [(0, 3)],
        9: [(0, 2)],
        10: [(0, 1), (2, 3)],
        11: [(0, 1)],
        12: [(1, 3)],
        13: [(1, 2)],
        14: [(2, 3)],
    }

    def edge_key_and_pos(cx: int, cy: int, edge: int) -> tuple[tuple[int, int, int], tuple[float, float]]:
        if edge == 0:
            v0, v1 = f[cy, cx], f[cy, cx + 1]
            t = v0 / (v0 - v1)
            return (0, cy, cx), (cx + t, float(cy))
        if edge == 1:
            v0, v1 = f[cy, cx + 1], f[cy + 1, cx + 1]
            t = v0 / (v0 - v1)
            return (1, cy, cx + 1), (float(cx + 1), cy + t)
        if edge == 2:
            v0, v1 = f[cy + 1, cx], f[cy + 1, cx + 1]
            t = v0 / (v0 - v1)
            return (0, cy + 1, cx), (cx + t, float(cy + 1))
        v0, v1 = f[cy, cx], f[cy + 1, cx]
        t = v0 / (v0 - v1)
        return (1, cy, cx), (float(cx), cy + t)

    ys, xs = np.nonzero((code != 0) & (code != 15))
    if len(xs) == 0:
        return []

    adj: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    pos_map: dict[tuple[int, int, int], tuple[float, float]] = {}

    for cy_i, cx_i in zip(ys.tolist(), xs.tolist()):
        c = int(code[cy_i, cx_i])
        pairs = seg_table.get(c)
        if not pairs:
            continue
        if c in (5, 10):
            center_val = 0.25 * (
                f[cy_i, cx_i] + f[cy_i, cx_i + 1] + f[cy_i + 1, cx_i + 1] + f[cy_i + 1, cx_i]
            )
            if c == 5 and center_val > 0.0:
                pairs = [(3, 2), (1, 0)]
            elif c == 10 and center_val > 0.0:
                pairs = [(0, 3), (2, 1)]
        for e_a, e_b in pairs:
            ka, pa = edge_key_and_pos(cx_i, cy_i, e_a)
            kb, pb = edge_key_and_pos(cx_i, cy_i, e_b)
            pos_map[ka] = pa
            pos_map[kb] = pb
            adj.setdefault(ka, []).append(kb)
            adj.setdefault(kb, []).append(ka)

    visited_edges: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    loops: list[np.ndarray] = []

    for start_node in list(adj.keys()):
        for nxt in adj[start_node]:
            ekey = (start_node, nxt) if start_node < nxt else (nxt, start_node)
            if ekey in visited_edges:
                continue
            loop_pts: list[tuple[float, float]] = [pos_map[start_node]]
            visited_edges.add(ekey)
            prev = start_node
            curr = nxt
            guard = 0
            max_steps = len(adj) + 4
            while curr != start_node and guard < max_steps:
                guard += 1
                loop_pts.append(pos_map[curr])
                neighbors = adj.get(curr, [])
                chosen = None
                for cand in neighbors:
                    if cand == prev and len(neighbors) > 1:
                        continue
                    ce = (curr, cand) if curr < cand else (cand, curr)
                    if ce not in visited_edges:
                        chosen = cand
                        visited_edges.add(ce)
                        break
                if chosen is None:
                    break
                prev, curr = curr, chosen
            if len(loop_pts) >= 4 and curr == start_node:
                loops.append(np.array(loop_pts, dtype=np.float64))

    return loops


def _polygon_signed_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(pts: np.ndarray) -> np.ndarray:
    return pts if _polygon_signed_area(pts) >= 0.0 else pts[::-1].copy()


def _point_to_segment_dist_sq(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab[0] * ab[0] + ab[1] * ab[1])
    if denom < 1e-12:
        d = p - a
        return float(d[0] * d[0] + d[1] * d[1])
    t = max(0.0, min(1.0, float(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / denom)))
    proj = a + t * ab
    d = p - proj
    return float(d[0] * d[0] + d[1] * d[1])


def _simplify_closed_with_indices(
    dense_loop: np.ndarray,
    tol_px: float,
    max_step_px: float,
) -> list[int]:
    """Corner-preserving Douglas-Peucker + max-edge-length subdivision returning indices into dense_loop."""
    n = len(dense_loop)
    if n <= 4:
        return list(range(n))

    k = max(2, min(6, n // 12))
    p_prev = np.roll(dense_loop, k, axis=0)
    p_next = np.roll(dense_loop, -k, axis=0)
    v1 = dense_loop - p_prev
    v2 = p_next - dense_loop
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-6) & (n2 > 1e-6)
    cos_a = np.ones(n, dtype=np.float64)
    cos_a[valid] = np.clip(
        np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid]),
        -1.0,
        1.0,
    )
    angles = np.degrees(np.arccos(cos_a))
    anchors: list[int] = []
    for i in range(n):
        if angles[i] >= 35.0:
            if angles[i] >= angles[(i - 1) % n] and angles[i] >= angles[(i + 1) % n]:
                if not anchors or (i - anchors[-1]) >= k:
                    anchors.append(i)

    if len(anchors) < 2:
        i0 = int(np.argmin(dense_loop[:, 0] + dense_loop[:, 1]))
        d2 = np.sum((dense_loop - dense_loop[i0]) ** 2, axis=1)
        i1 = int(np.argmax(d2))
        anchors = sorted({i0, i1})
        if len(anchors) < 2:
            anchors = [0, n // 2]

    tol_sq = float(tol_px) * float(tol_px)
    split_sq = (0.35 * float(tol_px)) ** 2

    def _dp_range(pts_arr: np.ndarray, si: int, ei: int) -> list[int]:
        if ei <= si + 1:
            return [si, ei]
        a = pts_arr[si]
        b = pts_arr[ei]
        ab = b - a
        ab_len2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        ab_len = math.sqrt(ab_len2)
        sub = pts_arr[si + 1 : ei]
        if ab_len2 < 1e-12:
            diff = sub - a[None, :]
            d2s = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        else:
            ap = sub - a[None, :]
            t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab_len2, 0.0, 1.0)
            dx = ap[:, 0] - t * ab[0]
            dy = ap[:, 1] - t * ab[1]
            d2s = dx * dx + dy * dy
        rel_i = int(np.argmax(d2s))
        max_d2 = float(d2s[rel_i])
        max_i = si + 1 + rel_i
        if max_d2 > tol_sq or ab_len > max_step_px:
            mid = max_i if (si < max_i < ei and max_d2 > split_sq) else (si + ei) // 2
            return _dp_range(pts_arr, si, mid)[:-1] + _dp_range(pts_arr, mid, ei)
        return [si, ei]

    selected: list[int] = []
    m = len(anchors)
    for j in range(m):
        s = anchors[j]
        e = anchors[(j + 1) % m]
        if e > s:
            arc_indices = _dp_range(dense_loop, s, e)
        else:
            wrapped = list(range(s, n)) + list(range(0, e + 1))
            sub_pts = dense_loop[wrapped]
            arc_indices = [wrapped[idx] for idx in _dp_range(sub_pts, 0, len(wrapped) - 1)]

        selected.extend(arc_indices[:-1])

    dedup: list[int] = []
    for idx in selected:
        if not dedup or dedup[-1] != idx:
            dedup.append(idx)
    if len(dedup) >= 2 and dedup[0] == dedup[-1]:
        dedup.pop()
    return dedup


def _enforce_chord_clearance(
    dense_loop: np.ndarray,
    indices: list[int],
    sdf_raw: np.ndarray,
    target_clearance_px: float,
    min_seg_len_px: float = 4.0,
    max_iters: int = 4,
) -> list[int]:
    """Subdivide chords violating minimum clearance from active Alpha pixels."""
    n = len(dense_loop)
    if len(indices) < 3 or n < 6:
        return indices

    curr = list(indices)
    for _ in range(max_iters):
        new_indices: list[int] = []
        changed = False
        m = len(curr)
        for i in range(m):
            i0 = curr[i]
            i1 = curr[(i + 1) % m]
            new_indices.append(i0)

            p0 = dense_loop[i0]
            p1 = dense_loop[i1]
            seg_len = float(np.linalg.norm(p1 - p0))
            if seg_len <= min_seg_len_px:
                continue

            steps = max(3, min(24, int(math.ceil(seg_len / 2.0))))
            ts = np.linspace(0.12, 0.88, steps)[:, None]
            samples = p0[None, :] * (1.0 - ts) + p1[None, :] * ts
            dists = _bilinear_sample(sdf_raw, samples)
            if float(np.min(dists)) < target_clearance_px - 1e-3:
                span = (i1 - i0) % n
                if span > 1:
                    mid = (i0 + span // 2) % n
                    if mid != i0 and mid != i1:
                        new_indices.append(mid)
                        changed = True
        curr = new_indices
        if not changed:
            break
    return curr


def _resample_closed_loop(pts: np.ndarray, spacing_px: float) -> np.ndarray:
    if len(pts) < 3:
        return pts
    out: list[np.ndarray] = []
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        out.append(p0)
        d = float(np.linalg.norm(p1 - p0))
        if d > spacing_px * 1.35:
            k = max(2, int(round(d / spacing_px)))
            for s in range(1, k):
                t = s / k
                out.append(p0 * (1.0 - t) + p1 * t)
    return np.array(out, dtype=np.float64)


def _filter_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= min_area)[0] + 1
    if len(keep) == 0:
        largest = int(np.argmax(areas)) + 1
        return labels == largest
    return np.isin(labels, keep)


def _downsample_alpha_safe(alpha: np.ndarray, work_w: int, work_h: int) -> np.ndarray:
    """Downsample alpha to (work_h, work_w) quickly while preserving any alpha >= 1 pixels."""
    area_ds = cv2.resize(alpha, (work_w, work_h), interpolation=cv2.INTER_AREA)
    _, soft_u8 = cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY)
    soft_ds = cv2.resize(soft_u8, (work_w, work_h), interpolation=cv2.INTER_AREA) > 0
    return np.where(soft_ds & (area_ds == 0), 1, area_ds)


def _detect_soft_alpha_edge(alpha_work: np.ndarray, work_scale: float) -> tuple[bool, float, float]:
    """Detect whether the layer has noticeable soft-alpha feathering (1..64)."""
    mask1 = alpha_work >= 1
    area1 = int(np.count_nonzero(mask1))
    if area1 < 16:
        return False, 0.0, 0.0
    soft_cnt = int(np.count_nonzero((alpha_work >= 1) & (alpha_work <= 64)))
    soft_frac = soft_cnt / area1

    mask128 = alpha_work >= 128
    soft_band_px = 0.0
    if np.any(mask128) and np.any(mask1 & (~mask128)):
        dist_to_128 = cv2.distanceTransform((~mask128).astype(np.uint8), cv2.DIST_L2, 3)
        band_vals = dist_to_128[mask1 & (~mask128)]
        if len(band_vals) > 0:
            soft_band_px = float(np.percentile(band_vals, 85)) / max(1e-6, work_scale)
    elif not np.any(mask128):
        # Entire layer is translucent -> definitely soft
        soft_band_px = 8.0

    has_soft = (soft_frac >= 0.14) or (soft_band_px >= 3.0)
    return has_soft, soft_frac, soft_band_px


def _extract_loops_at_level(
    sdf_smooth: np.ndarray,
    sdf_raw: np.ndarray,
    level: float,
    simplify_tol_w: float,
    step_w: float,
    target_clearance_w: float,
    fill_holes: bool,
    min_hole_area_w: float,
    pad: int,
    work_scale: float,
    enforce_clearance: bool = True,
    ms_cache_key: tuple | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[float, float]]]:
    """Extract outer & hole loops from smoothed SDF at *level*, returning full-res coords."""
    raw_loops: list[np.ndarray] | None = None
    if ms_cache_key is not None:
        full_ms_key = (ms_cache_key, round(float(level), 4))
        with _ENV_LOCK:
            raw_loops = _MS_LOOP_CACHE.get(full_ms_key)
            if raw_loops is not None:
                _MS_LOOP_CACHE.move_to_end(full_ms_key)
    if raw_loops is None:
        raw_loops = _marching_squares_closed(sdf_smooth, level=level)
        if ms_cache_key is not None:
            full_ms_key = (ms_cache_key, round(float(level), 4))
            with _ENV_LOCK:
                _MS_LOOP_CACHE[full_ms_key] = raw_loops
                while len(_MS_LOOP_CACHE) > 16:
                    _MS_LOOP_CACHE.popitem(last=False)
    outers: list[np.ndarray] = []
    holes: list[np.ndarray] = []
    hole_pts: list[tuple[float, float]] = []

    inv_scale = 1.0 / work_scale
    for loop in raw_loops:
        area = _polygon_signed_area(loop)
        if abs(area) < 9.0:
            continue
        is_hole = area < 0.0
        if is_hole and fill_holes:
            continue

        ordered = _ensure_ccw(loop)
        if len(ordered) >= 8:
            simplified = smooth_and_resample_loop(
                raw_loop=ordered,
                sdf_raw=sdf_raw,
                base_step_w=step_w,
                target_clearance_w=target_clearance_w if (not is_hole and enforce_clearance) else -1e4,
                is_hole=is_hole,
            )
        else:
            idxs = _simplify_closed_with_indices(ordered, tol_px=simplify_tol_w, max_step_px=step_w)
            if not is_hole and enforce_clearance:
                idxs = _enforce_chord_clearance(
                    ordered,
                    idxs,
                    sdf_raw,
                    target_clearance_px=target_clearance_w,
                    min_seg_len_px=max(4.0, step_w * 0.35),
                )
            simplified = ordered[idxs]
        if len(simplified) < 3:
            continue
        unpadded_full = (simplified - float(pad)) * inv_scale

        if is_hole:
            if abs(_polygon_signed_area(simplified)) < max(16.0, min_hole_area_w * 0.25):
                continue
            hx_min = max(0, int(math.floor(np.min(simplified[:, 0]))) - 1)
            hx_max = min(sdf_raw.shape[1] - 1, int(math.ceil(np.max(simplified[:, 0]))) + 1)
            hy_min = max(0, int(math.floor(np.min(simplified[:, 1]))) - 1)
            hy_max = min(sdf_raw.shape[0] - 1, int(math.ceil(np.max(simplified[:, 1]))) + 1)
            sub_mask = np.zeros((hy_max - hy_min + 1, hx_max - hx_min + 1), dtype=np.uint8)
            shifted_poly = np.round(simplified - np.array([hx_min, hy_min])).astype(np.int32)
            cv2.fillPoly(sub_mask, [shifted_poly], 1)
            if np.any(sub_mask):
                h_dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
                my, mx = np.unravel_index(int(np.argmax(h_dist)), h_dist.shape)
                if h_dist[my, mx] >= 0.5:
                    holes.append(unpadded_full)
                    hole_pts.append(
                        (float((mx + hx_min - pad) * inv_scale), float((my + hy_min - pad) * inv_scale))
                    )
        else:
            outers.append(unpadded_full)

    return outers, holes, hole_pts


def extract_alpha_envelope(alpha: np.ndarray, params: MesherParams) -> EnvelopeResult:
    """Extract tight primary contour, optional sparse outer rim, holes, and inner contours."""
    full_h, full_w = alpha.shape
    max_side = max(full_h, full_w)
    if max_side <= MAX_WORK_SIDE:
        work_scale = 1.0
        work_w = max(1, full_w)
        work_h = max(1, full_h)
        alpha_work = alpha
    else:
        scale_raw = float(MAX_WORK_SIDE) / float(max_side)
        work_w = max(1, int(round(full_w * scale_raw)))
        work_h = max(1, int(round(full_h * scale_raw)))
        work_scale = (work_w / float(full_w)) if full_w >= full_h else (work_h / float(full_h))
        alpha_work = _downsample_alpha_safe(alpha, work_w, work_h)

    primary_raw = alpha_work >= params.alpha_threshold
    if not np.any(primary_raw):
        primary_raw = alpha_work >= 1

    if not np.any(primary_raw):
        outer = np.array(
            [[0.0, 0.0], [float(full_w), 0.0], [float(full_w), float(full_h)], [0.0, float(full_h)]],
            dtype=np.float64,
        )
        pad = 12
        sdf_empty = np.full((work_h + 2 * pad, work_w + 2 * pad), 100.0, dtype=np.float32)
        env_empty = np.zeros((work_h + 2 * pad, work_w + 2 * pad), dtype=np.uint8)
        eff_out, eff_int = resolve_effective_spacing(float(max_side), params)
        return EnvelopeResult(
            outer_contours=[outer],
            primary_contours=[outer],
            outer_rim_contours=[],
            hole_contours=[],
            hole_points=[],
            inner_contours=[],
            sdf_raw=sdf_empty,
            envelope_mask_padded=env_empty,
            active_mask_padded=env_empty,
            pad=pad,
            work_scale=work_scale,
            bbox_max_side=float(max_side),
            eff_outline_spacing_px=eff_out,
            eff_interior_spacing_px=eff_int,
            outer_rim_active=False,
        )

    min_island_w = int(round(params.min_island_area_px * work_scale * work_scale))
    primary_filtered = _filter_small_components(primary_raw, min_island_w)

    ys_w, xs_w = np.nonzero(primary_filtered)
    bbox_max_side = float(max(xs_w.max() - xs_w.min() + 1, ys_w.max() - ys_w.min() + 1)) / work_scale
    eff_outline_full, eff_interior_full = resolve_effective_spacing(bbox_max_side, params)

    has_soft_edge, _, _ = _detect_soft_alpha_edge(alpha_work, work_scale)
    outer_rim_active = bool(
        params.enable_outer_rim or (params.auto_rim_on_soft_alpha and has_soft_edge)
    )

    # Protect ultra-low alpha (1..7) pixels near primary when alpha_threshold <= 7
    if params.alpha_threshold <= 7:
        soft = alpha_work >= 1
        dil_r = max(3, int(round(12 * work_scale)))
        dilated = cv2.dilate(
            primary_filtered.astype(np.uint8),
            np.ones((2 * dil_r + 1, 2 * dil_r + 1), np.uint8),
            iterations=1,
        ) > 0
        active = primary_filtered | (soft & dilated)
    else:
        active = primary_filtered

    eff_rim_margin_full = max(2.5, params.outer_margin_px) if outer_rim_active else max(
        0.5, min(2.0, params.min_boundary_margin_px + 0.5)
    )
    pad = int(math.ceil(max(eff_rim_margin_full, params.min_boundary_margin_px) * work_scale + 10))

    active_padded = np.zeros((work_h + 2 * pad, work_w + 2 * pad), dtype=np.uint8)
    active_padded[pad : pad + work_h, pad : pad + work_w] = active.astype(np.uint8)

    contours, hierarchy = cv2.findContours(active_padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    mask_with_holes = np.zeros_like(active_padded)
    min_hole_w = params.min_hole_area_px * work_scale * work_scale
    if hierarchy is not None and len(contours) > 0:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] == -1:
                cv2.drawContours(mask_with_holes, [cnt], -1, 1, thickness=-1)
            else:
                if not params.fill_holes and cv2.contourArea(cnt) >= min_hole_w:
                    cv2.drawContours(mask_with_holes, [cnt], -1, 0, thickness=-1)
    else:
        mask_with_holes = active_padded.copy()

    dist_out = cv2.distanceTransform(1 - mask_with_holes, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dist_in = cv2.distanceTransform(mask_with_holes, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sdf_raw = (dist_out - dist_in).astype(np.float32)
    sdf_smooth = cv2.GaussianBlur(sdf_raw, (0, 0), 0.9)

    outline_step_w = max(4.0, eff_outline_full * work_scale)
    eff_tol_full = (
        max(params.outline_simplify_tol_px, 0.055 * eff_outline_full)
        if params.auto_spacing
        else params.outline_simplify_tol_px
    )
    simplify_tol_w = max(0.65, eff_tol_full * work_scale)
    min_clear_w = max(0.25, params.min_boundary_margin_px * work_scale)

    # Tight primary boundary (always extracted at >= 0.85 working px so Gaussian blur never cuts inside)
    tight_level_w = max(0.85, min(2.0, params.min_boundary_margin_px + 0.4) * work_scale)
    tight_clear_w = max(0.15, min(min_clear_w, tight_level_w - 0.60))

    primary_contours, hole_contours, hole_points = _extract_loops_at_level(
        sdf_smooth=sdf_smooth,
        sdf_raw=sdf_raw,
        level=tight_level_w,
        simplify_tol_w=simplify_tol_w,
        step_w=outline_step_w,
        target_clearance_w=tight_clear_w,
        fill_holes=params.fill_holes,
        min_hole_area_w=min_hole_w,
        pad=pad,
        work_scale=work_scale,
        enforce_clearance=not outer_rim_active,
    )

    if not primary_contours:
        inv_s = 1.0 / work_scale
        x0 = (float(xs_w.min()) - 1.0) * inv_s
        x1 = (float(xs_w.max() + 1) + 1.0) * inv_s
        y0 = (float(ys_w.min()) - 1.0) * inv_s
        y1 = (float(ys_w.max() + 1) + 1.0) * inv_s
        primary_contours.append(
            _resample_closed_loop(
                np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64),
                eff_outline_full,
            )
        )

    outer_rim_contours: list[np.ndarray] = []
    if outer_rim_active:
        rim_level_w = max(1.25, eff_rim_margin_full * work_scale)
        rim_clear_w = max(0.20, min(min_clear_w, rim_level_w - 0.65))
        # Outer rim is slightly sparser (1.3x) like hand-drawn protection rings
        outer_rim_contours, rim_holes, rim_hole_pts = _extract_loops_at_level(
            sdf_smooth=sdf_smooth,
            sdf_raw=sdf_raw,
            level=rim_level_w,
            simplify_tol_w=max(0.5, simplify_tol_w * 1.25),
            step_w=outline_step_w * 1.3,
            target_clearance_w=rim_clear_w,
            fill_holes=params.fill_holes,
            min_hole_area_w=min_hole_w,
            pad=pad,
            work_scale=work_scale,
            enforce_clearance=True,
        )
        if not outer_rim_contours:
            outer_rim_contours = [c.copy() for c in primary_contours]
        if rim_holes and not hole_contours:
            hole_contours, hole_points = rim_holes, rim_hole_pts
        outer_contours = outer_rim_contours
        envelope_mask_padded = (sdf_raw <= rim_level_w).astype(np.uint8)
    else:
        outer_contours = primary_contours
        envelope_mask_padded = (sdf_raw <= tight_level_w).astype(np.uint8)

    # Inner contours:
    # 1. When outer_rim_active and rim separation >= 3.5 px, add tight primary contour as inner constraint
    #    for CDT so the rim forms a clean protection ring outside the silhouette.
    # 2. Optional user inner_margin_px ring (default 0.0 = disabled).
    inner_contours: list[np.ndarray] = []
    allow_tight_inner = (
        outer_rim_active
        and params.topology_mode == "cdt"
        and eff_rim_margin_full >= 3.5
        and (params.min_angle_deg < 10.0 or eff_rim_margin_full >= 0.14 * eff_outline_full)
    )
    if allow_tight_inner:
        # Use main alpha (>= max(alpha_threshold, 16)) contour when soft halo is wide, else tight primary
        if np.any(alpha_work >= max(params.alpha_threshold, 24)):
            inner_tight, _, _ = _extract_loops_at_level(
                sdf_smooth=sdf_smooth,
                sdf_raw=sdf_raw,
                level=-1.0 * work_scale if has_soft_edge else 0.0,
                simplify_tol_w=simplify_tol_w * 1.1,
                step_w=outline_step_w,
                target_clearance_w=0.0,
                fill_holes=True,
                min_hole_area_w=min_hole_w,
                pad=pad,
                work_scale=work_scale,
                enforce_clearance=False,
            )
            if inner_tight:
                inner_contours.extend(inner_tight)
        else:
            inner_contours.extend(primary_contours)

    if params.inner_margin_px > 0.5 and params.topology_mode == "cdt":
        inner_level_w = -params.inner_margin_px * work_scale
        inner_step_w = max(outline_step_w, eff_interior_full * work_scale * 0.85)
        extra_inner, _, _ = _extract_loops_at_level(
            sdf_smooth=sdf_smooth,
            sdf_raw=sdf_raw,
            level=inner_level_w,
            simplify_tol_w=max(0.5, simplify_tol_w * 1.2),
            step_w=inner_step_w,
            target_clearance_w=0.0,
            fill_holes=True,
            min_hole_area_w=min_hole_w,
            pad=pad,
            work_scale=work_scale,
            enforce_clearance=False,
        )
        inner_contours.extend(extra_inner)

    return EnvelopeResult(
        outer_contours=outer_contours,
        primary_contours=primary_contours,
        outer_rim_contours=outer_rim_contours,
        hole_contours=hole_contours,
        hole_points=hole_points,
        inner_contours=inner_contours,
        sdf_raw=sdf_raw,
        envelope_mask_padded=envelope_mask_padded,
        active_mask_padded=mask_with_holes,
        pad=pad,
        work_scale=work_scale,
        bbox_max_side=bbox_max_side,
        eff_outline_spacing_px=eff_outline_full,
        eff_interior_spacing_px=eff_interior_full,
        outer_rim_active=outer_rim_active,
    )


def _resample_staggered_ring(loop: np.ndarray, target_count: int, ref_point: np.ndarray) -> np.ndarray:
    """Resample a closed loop to *target_count* vertices shifted by half a step relative to *ref_point*."""
    n = len(loop)
    if n < 3 or target_count < 4:
        return loop
    pts = np.vstack([loop, loop[0:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(seg))
    if total < 1e-6:
        return loop
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    # Align start to point closest to ref_point, then shift by +0.5 step for staggered interleaving
    d2 = np.sum((loop - ref_point[None, :]) ** 2, axis=1)
    start_idx = int(np.argmin(d2))
    s0 = float(cum[start_idx])
    step = total / float(target_count)
    targets = (s0 + (np.arange(target_count, dtype=np.float64) + 0.5) * step) % total
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def _compute_obb_aspect(contour: np.ndarray) -> float:
    if len(contour) < 3:
        return 1.0
    _center, (bw, bh), _ang = cv2.minAreaRect(contour.astype(np.float32))
    short_s = max(1.0, min(float(bw), float(bh)))
    long_s = max(float(bw), float(bh))
    return long_s / short_s


def _prune_dust_speckles(
    active: np.ndarray,
    alpha_work: np.ndarray,
    alpha_threshold: int,
    inv_scale: float,
) -> np.ndarray:
    """Filter tiny faint PSD eraser/dust islands while strictly protecting >=99.3% coverage."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(active.astype(np.uint8), connectivity=8)
    if num_labels <= 2:
        return active

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_lbl = 1 + int(np.argmax(areas))
    area_scale = inv_scale * inv_scale
    main_area_full = float(areas[main_lbl - 1]) * area_scale

    hard_mask = alpha_work >= alpha_threshold
    soft_mask = alpha_work >= 1
    total_hard = int(np.count_nonzero(hard_mask))
    total_soft = int(np.count_nonzero(soft_mask))
    budget_hard = int(0.005 * total_hard)
    budget_soft = int(0.007 * total_soft)

    candidates: list[tuple[int, float, int, int, int]] = []
    for lbl in range(1, num_labels):
        if lbl == main_lbl:
            continue
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_sub = labels[y0 : y0 + bh, x0 : x0 + bw] == lbl
        alpha_sub = alpha_work[y0 : y0 + bh, x0 : x0 + bw]
        comp_a = alpha_sub[comp_sub]
        peak_a = int(np.max(comp_a)) if comp_a.size else 0
        area_full = float(stats[lbl, cv2.CC_STAT_AREA]) * area_scale

        is_faint_smudge = (
            area_full <= 280.0
            and peak_a <= max(32, alpha_threshold + 24)
            and area_full < 0.01 * main_area_full
        )
        is_stray_dust = (
            area_full <= 36.0
            and peak_a < 140
            and area_full < 0.002 * main_area_full
        )
        is_splinter = area_full <= 12.0 and area_full < 0.001 * main_area_full
        is_tiny_satellite = (
            area_full < 0.003 * main_area_full
            and area_full <= 600.0
            and peak_a < max(180, alpha_threshold + 160)
        )
        if is_faint_smudge or is_stray_dust or is_splinter or is_tiny_satellite:
            h_cnt = int(np.count_nonzero(comp_sub & (alpha_sub >= alpha_threshold)))
            s_cnt = int(np.count_nonzero(comp_sub & (alpha_sub >= 1)))
            candidates.append((peak_a, area_full, lbl, h_cnt, s_cnt))

    if not candidates:
        return active

    candidates.sort(key=lambda item: (item[0], item[1]))
    drop_labels: list[int] = []
    used_h = 0
    used_s = 0
    for _pa, _af, lbl, h_cnt, s_cnt in candidates:
        if used_h + h_cnt <= budget_hard and used_s + s_cnt <= budget_soft:
            drop_labels.append(lbl)
            used_h += h_cnt
            used_s += s_cnt

    if not drop_labels:
        return active
    out = active.copy()
    out[np.isin(labels, drop_labels)] = False
    return out


def _simplify_hull_with_outward_pad(
    hull_pts: np.ndarray,
    pad_out: float,
    max_verts: int = 6,
) -> np.ndarray:
    """Simplify a convex hull to <= *max_verts* vertices and push outward strictly enclosing *hull_pts*."""
    orig_hull = _ensure_ccw(np.asarray(hull_pts, dtype=np.float64))
    pts = orig_hull
    if len(pts) < 3:
        return pts
    if len(pts) > max_verts:
        perim = float(np.sum(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))
        tol = max(0.3, 0.015 * perim)
        best = pts
        for _ in range(16):
            approx = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), epsilon=tol, closed=True)
            cand = approx.reshape(-1, 2).astype(np.float64)
            if 3 <= len(cand) <= max_verts:
                best = cand
                break
            if len(cand) > max_verts:
                best = cand
            tol *= 1.38
        if len(best) > max_verts:
            step = len(best) / float(max_verts)
            idxs = [int(round(i * step)) % len(best) for i in range(max_verts)]
            best = best[sorted(set(idxs))]
        if len(best) >= 3:
            pts = _ensure_ccw(best)

    # Compute exact edge-normal sag from dropped hull vertices so expanded edges strictly enclose orig_hull
    m = len(pts)
    if m < 3:
        return pts
    area = _polygon_signed_area(pts)
    sign = 1.0 if area >= 0.0 else -1.0
    edge_dirs = np.zeros((m, 2), dtype=np.float64)
    edge_norms = np.zeros((m, 2), dtype=np.float64)
    edge_sags = np.zeros(m, dtype=np.float64)
    for i in range(m):
        e = pts[(i + 1) % m] - pts[i]
        el = float(np.linalg.norm(e))
        if el > 1e-6:
            u = e / el
            edge_dirs[i] = u
            n_i = np.array([u[1], -u[0]], dtype=np.float64) * sign
            edge_norms[i] = n_i
            sag_i = float(np.max(np.dot(orig_hull - pts[i][None, :], n_i)))
            edge_sags[i] = max(0.0, sag_i)

    out = np.zeros_like(pts)
    for i in range(m):
        p_cur = pts[i]
        n0 = edge_norms[(i - 1) % m]
        n1 = edge_norms[i]
        if float(np.linalg.norm(n0)) < 1e-6 or float(np.linalg.norm(n1)) < 1e-6:
            out[i] = p_cur
            continue
        local_pad = float(pad_out) + max(float(edge_sags[(i - 1) % m]), float(edge_sags[i]))
        if local_pad <= 1e-6:
            out[i] = p_cur
            continue
        bis = n0 + n1
        bl = float(np.linalg.norm(bis))
        if bl < 1e-6:
            n_u = n0
            denom = 1.0
        else:
            n_u = bis / bl
            denom = max(0.35, float(np.dot(n_u, n0)))
        out[i] = p_cur + n_u * (local_pad / denom)
    return _ensure_ccw(out)


def _build_micro_island_polygon(
    isl_mask_crop: np.ndarray,
    crop_x0: int,
    crop_y0: int,
    inv_scale: float,
    margin_full: float,
    max_verts: int = 6,
) -> np.ndarray:
    """Build a minimal 4..6 vertex single-layer convex polygon strictly covering a tiny island."""
    ys, xs = np.nonzero(isl_mask_crop)
    if len(xs) == 0:
        return np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], dtype=np.float64)
    gx0 = (xs.astype(np.float64) + float(crop_x0)) * inv_scale
    gy0 = (ys.astype(np.float64) + float(crop_y0)) * inv_scale
    gx1 = (xs.astype(np.float64) + 1.0 + float(crop_x0)) * inv_scale
    gy1 = (ys.astype(np.float64) + 1.0 + float(crop_y0)) * inv_scale
    corners = np.vstack(
        [
            np.column_stack([gx0, gy0]),
            np.column_stack([gx1, gy0]),
            np.column_stack([gx1, gy1]),
            np.column_stack([gx0, gy1]),
        ]
    )
    pad_out = max(1.2, min(float(margin_full), 3.5))
    try:
        hull = cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        if len(hull) >= 3 and abs(_polygon_signed_area(hull)) > 1e-3:
            poly = _simplify_hull_with_outward_pad(hull, pad_out=pad_out, max_verts=max_verts)
            if len(poly) >= 3:
                return poly
    except Exception:
        pass
    fx0 = float(gx0.min()) - pad_out
    fx1 = float(gx1.max()) + pad_out
    fy0 = float(gy0.min()) - pad_out
    fy1 = float(gy1.max()) + pad_out
    return np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]], dtype=np.float64)


def extract_island_envelopes(
    alpha: np.ndarray,
    params: MesherParams,
) -> tuple[list[IslandEnvelope], EnvelopeResult]:
    """Split *alpha* into non-overlapping connected islands and build staggered double-ring shells."""
    full_h, full_w = alpha.shape
    max_side = max(full_h, full_w)
    alpha_fp = _alpha_fingerprint(alpha)

    env_key = (
        alpha_fp,
        int(params.alpha_threshold),
        round(float(params.outer_margin_px), 2),
        round(float(params.inner_margin_px), 2),
        round(float(params.outline_spacing_px), 2),
        round(float(params.min_boundary_margin_px), 2),
        bool(params.fill_holes),
        round(float(params.interior_spacing_px), 2),
        round(float(params.interior_density), 3),
        bool(params.auto_spacing),
        round(float(params.outline_simplify_tol_px), 2),
        bool(params.smart_auto_preset),
        round(float(params.character_ref_side_px), 0),
    )
    with _ENV_LOCK:
        cached_env = _ENV_RESULT_CACHE.get(env_key)
        if cached_env is not None:
            _ENV_RESULT_CACHE.move_to_end(env_key)
            return cached_env

    prep_key = (alpha_fp, int(params.alpha_threshold))
    with _ENV_LOCK:
        prep = _ALPHA_PREP_CACHE.get(prep_key)
        if prep is not None:
            _ALPHA_PREP_CACHE.move_to_end(prep_key)

    if prep is None:
        if max_side <= MAX_WORK_SIDE:
            work_scale = 1.0
            work_w = max(1, full_w)
            work_h = max(1, full_h)
            alpha_work = alpha
        else:
            scale_raw = float(MAX_WORK_SIDE) / float(max_side)
            work_w = max(1, int(round(full_w * scale_raw)))
            work_h = max(1, int(round(full_h * scale_raw)))
            work_scale = (work_w / float(full_w)) if full_w >= full_h else (work_h / float(full_h))
            alpha_work = _downsample_alpha_safe(alpha, work_w, work_h)
        inv_scale = 1.0 / work_scale

        primary_raw = alpha_work >= params.alpha_threshold
        if not np.any(primary_raw):
            primary_raw = alpha_work >= 1

        if not np.any(primary_raw):
            fallback = extract_alpha_envelope(alpha, params)
            isl = IslandEnvelope(
                island_id=1,
                bbox_full=(0, 0, full_w, full_h),
                bbox_max_side=float(max_side),
                area_px=float(full_w * full_h),
                aspect_ratio=max(full_w, full_h) / max(1.0, float(min(full_w, full_h))),
                outer_contour=fallback.outer_contours[0],
                hole_contours=[],
                hole_points=[],
                inner_ring=None,
                **_crop_island_mask(np.ones((work_h, work_w), dtype=bool)),
                envelope_mask_padded=fallback.envelope_mask_padded,
                sdf_raw=fallback.sdf_raw,
                pad=fallback.pad,
                work_scale=work_scale,
                eff_outline_spacing_px=fallback.eff_outline_spacing_px,
                eff_interior_spacing_px=fallback.eff_interior_spacing_px,
            )
            res_empty = ([isl], fallback)
            with _ENV_LOCK:
                _ENV_RESULT_CACHE[env_key] = res_empty
                while len(_ENV_RESULT_CACHE) > 2:
                    _ENV_RESULT_CACHE.popitem(last=False)
            return res_empty

        # Auto-filter tiny 1-2px eraser speckles while never removing the largest island
        total_active = int(np.count_nonzero(primary_raw))
        auto_min_area_full = max(2, min(48, int(0.002 * (total_active / (work_scale * work_scale)))))
        min_island_w = max(2, int(round(auto_min_area_full * work_scale * work_scale)))
        primary_filtered = _filter_small_components(primary_raw, min_island_w)

        # Protect alpha 1..7 feathering around primary islands when alpha_threshold <= 7
        if params.alpha_threshold <= 7:
            soft = alpha_work >= 1
            dil_r = max(3, int(round(12 * work_scale)))
            dilated = (
                cv2.dilate(
                    primary_filtered.astype(np.uint8),
                    np.ones((2 * dil_r + 1, 2 * dil_r + 1), np.uint8),
                    iterations=1,
                )
                > 0
            )
            active = primary_filtered | (soft & dilated)
        else:
            active = primary_filtered

        active = _prune_dust_speckles(active, alpha_work, int(params.alpha_threshold), inv_scale)

        prep = (alpha_work, active, work_scale, work_w, work_h, inv_scale)
        with _ENV_LOCK:
            _ALPHA_PREP_CACHE[prep_key] = prep
            while len(_ALPHA_PREP_CACHE) > 8:
                _ALPHA_PREP_CACHE.popitem(last=False)
    else:
        alpha_work, active, work_scale, work_w, work_h, inv_scale = prep

    # Determine shell margin (auto-ensure clearance >= min_boundary_margin_px + 0.5)
    eff_margin_full = max(float(params.outer_margin_px), float(params.min_boundary_margin_px) + 0.5)
    margin_w = max(0.90, eff_margin_full * work_scale)
    pad = int(math.ceil(max(eff_margin_full, params.min_boundary_margin_px) * work_scale + 10))

    # Group pixels whose expanded outer envelopes would touch/overlap so islands stay strictly disjoint.
    # When fill_holes=True, fill interior cavities of external contours so nested sub-islands inside
    # an enclosing outline merge cleanly instead of double-meshing on top of the solid outer mesh.
    group_r = max(1, int(math.ceil(margin_w + 1.0)))
    k_grp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * group_r + 1, 2 * group_r + 1))
    grouped_mask = cv2.dilate(active.astype(np.uint8), k_grp, iterations=1)
    if params.fill_holes:
        ext_cnts, _ = cv2.findContours(grouped_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if ext_cnts:
            grouped_filled = np.zeros_like(grouped_mask)
            cv2.drawContours(grouped_filled, ext_cnts, -1, 1, thickness=-1)
            grouped_mask = grouped_filled
    n_labels, group_labels = cv2.connectedComponents(grouped_mask, connectivity=8)

    # Pre-compute main island scale for scale-relative satellite micro-island gating
    main_group_area_full = 0.0
    main_group_eff_out_full = float(params.outline_spacing_px)
    inv_scale2 = inv_scale * inv_scale
    for lbl_scan in range(1, n_labels):
        ys_s, xs_s = np.nonzero(active & (group_labels == lbl_scan))
        if len(xs_s) < 2:
            continue
        cur_area_f = float(len(xs_s)) * inv_scale2
        if cur_area_f > main_group_area_full:
            main_group_area_full = cur_area_f
            side_s = float(max(int(xs_s.max()) - int(xs_s.min()) + 1, int(ys_s.max()) - int(ys_s.min()) + 1)) * inv_scale
            main_group_eff_out_full, _ = resolve_effective_spacing(side_s, params)

    islands: list[IslandEnvelope] = []
    all_outer: list[np.ndarray] = []
    all_holes: list[np.ndarray] = []
    all_hole_pts: list[tuple[float, float]] = []
    all_inner: list[np.ndarray] = []

    global_env_padded = np.zeros((work_h + 2 * pad, work_w + 2 * pad), dtype=np.uint8)
    global_active_padded = np.zeros((work_h + 2 * pad, work_w + 2 * pad), dtype=np.uint8)
    global_sdf_raw: np.ndarray | None = None

    for lbl in range(1, n_labels):
        isl_active = active & (group_labels == lbl)
        ys_i, xs_i = np.nonzero(isl_active)
        if len(xs_i) < 2:
            continue

        x0_w, x1_w = int(xs_i.min()), int(xs_i.max()) + 1
        y0_w, y1_w = int(ys_i.min()), int(ys_i.max()) + 1
        bbox_max_side = float(max(x1_w - x0_w, y1_w - y0_w)) * inv_scale
        eff_out_full, eff_int_full = resolve_effective_spacing(bbox_max_side, params)

        # Build local padded crop for this island (fast even when layer has multiple islands!)
        crop_x0 = max(0, x0_w)
        crop_y0 = max(0, y0_w)
        crop_x1 = min(work_w, x1_w)
        crop_y1 = min(work_h, y1_w)
        cw = crop_x1 - crop_x0
        ch = crop_y1 - crop_y0
        min_hole_w = max(16.0, 0.002 * len(xs_i))

        sdf_key = (alpha_fp, int(params.alpha_threshold), crop_x0, crop_y0, crop_x1, crop_y1, pad, bool(params.fill_holes))
        with _ENV_LOCK:
            cached_sdf = _SDF_LOCAL_CACHE.get(sdf_key)
            if cached_sdf is not None:
                _SDF_LOCAL_CACHE.move_to_end(sdf_key)

        if cached_sdf is None:
            local_padded = np.zeros((ch + 2 * pad, cw + 2 * pad), dtype=np.uint8)
            local_padded[pad : pad + ch, pad : pad + cw] = isl_active[crop_y0:crop_y1, crop_x0:crop_x1].astype(np.uint8)

            contours, hierarchy = cv2.findContours(local_padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            mask_with_holes = np.zeros_like(local_padded)
            if hierarchy is not None and len(contours) > 0:
                hier = hierarchy[0]
                for idx, cnt in enumerate(contours):
                    if hier[idx][3] == -1:
                        cv2.drawContours(mask_with_holes, [cnt], -1, 1, thickness=-1)
                    elif not params.fill_holes and cv2.contourArea(cnt) >= min_hole_w:
                        cv2.drawContours(mask_with_holes, [cnt], -1, 0, thickness=-1)
            else:
                mask_with_holes = local_padded.copy()

            dist_out = cv2.distanceTransform(1 - mask_with_holes, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            dist_in = cv2.distanceTransform(mask_with_holes, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            sdf_local = (dist_out - dist_in).astype(np.float32)
            sdf_smooth = cv2.GaussianBlur(sdf_local, (0, 0), 0.9)
            with _ENV_LOCK:
                _SDF_LOCAL_CACHE[sdf_key] = (mask_with_holes, dist_in, sdf_local, sdf_smooth)
                while len(_SDF_LOCAL_CACHE) > 16:
                    _SDF_LOCAL_CACHE.popitem(last=False)
        else:
            mask_with_holes, dist_in, sdf_local, sdf_smooth = cached_sdf

        step_w = max(4.0, eff_out_full * work_scale)
        eff_tol_full = (
            max(params.outline_simplify_tol_px, 0.055 * eff_out_full)
            if params.auto_spacing
            else params.outline_simplify_tol_px
        )
        tol_w = max(0.60, eff_tol_full * work_scale)
        clear_w = max(0.20, min(params.min_boundary_margin_px * work_scale, margin_w - 0.55))

        # Canonical horizontal orientation ensures mirrored parts produce strictly mirror-symmetric topology
        canonical_flip = mask_with_holes.tobytes() > mask_with_holes[:, ::-1].tobytes()
        sdf_local_c = sdf_local[:, ::-1] if canonical_flip else sdf_local
        sdf_smooth_c = sdf_smooth[:, ::-1] if canonical_flip else sdf_smooth
        dist_in_c = dist_in[:, ::-1] if canonical_flip else dist_in
        ms_key_c = (sdf_key, canonical_flip)

        outers, holes, hole_pts = _extract_loops_at_level(
            sdf_smooth=sdf_smooth_c,
            sdf_raw=sdf_local_c,
            level=margin_w,
            simplify_tol_w=tol_w,
            step_w=step_w,
            target_clearance_w=clear_w,
            fill_holes=params.fill_holes,
            min_hole_area_w=min_hole_w,
            pad=pad - 0,  # canonical local coords shifted by flip + crop origin below
            work_scale=work_scale,
            enforce_clearance=True,
            ms_cache_key=ms_key_c,
        )

        off_x = crop_x0 * inv_scale
        off_y = crop_y0 * inv_scale
        flip_x_full = float(cw - 1) * inv_scale

        if not outers:
            fx0 = max(0.0, (crop_x0 - 1.5) * inv_scale - eff_margin_full)
            fx1 = min(float(full_w), (crop_x1 + 1.5) * inv_scale + eff_margin_full)
            fy0 = max(0.0, (crop_y0 - 1.5) * inv_scale - eff_margin_full)
            fy1 = min(float(full_h), (crop_y1 + 1.5) * inv_scale + eff_margin_full)
            outers = [
                _resample_closed_loop(
                    np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]], dtype=np.float64),
                    eff_out_full,
                )
            ]
            outers_pre_shifted = True
        else:
            outers_pre_shifted = False

        # Keep all valid outer loops under this group label (primary keeps holes, siblings become independent islands)
        outers_sorted = sorted(outers, key=lambda c: abs(_polygon_signed_area(c)), reverse=True)
        valid_outers = [c for c in outers_sorted if abs(_polygon_signed_area(c)) >= 16.0]
        if not valid_outers:
            valid_outers = [outers_sorted[0]]

        isl_crop_mask = isl_active[crop_y0:crop_y1, crop_x0:crop_x1]
        isl_area_full = float(len(xs_i)) * inv_scale * inv_scale
        act_w_full = float(cw) * inv_scale
        act_h_full = float(ch) * inv_scale
        max_in_full = float(np.max(dist_in)) * inv_scale
        is_base_micro = (
            (isl_area_full <= 320.0)
            or (max(act_w_full, act_h_full) <= 22.0)
            or (min(act_w_full, act_h_full) <= 10.0 and max(act_w_full, act_h_full) <= 36.0)
        )
        is_satellite_micro = (
            main_group_area_full > 0.0
            and isl_area_full < 0.04 * main_group_area_full
            and max(act_w_full, act_h_full) <= max(28.0, 0.55 * main_group_eff_out_full)
        )

        for outer_idx, primary_outer_raw in enumerate(valid_outers):
            cur_holes = [h.copy() for h in holes] if outer_idx == 0 else []
            cur_hole_pts = list(hole_pts) if outer_idx == 0 else []

            if outers_pre_shifted:
                primary_outer = primary_outer_raw
            else:
                primary_outer_c = primary_outer_raw

            loop_area = abs(_polygon_signed_area(primary_outer_raw))

            if not outers_pre_shifted and outer_idx > 0 and loop_area < 120.0:
                if canonical_flip:
                    chk_local = primary_outer_raw.copy()
                    chk_local[:, 0] = flip_x_full - chk_local[:, 0]
                else:
                    chk_local = primary_outer_raw
                sh_poly = np.round(chk_local * work_scale).astype(np.int32)
                test_m = np.zeros((ch, cw), dtype=np.uint8)
                cv2.fillPoly(test_m, [sh_poly], 1)
                if int(np.count_nonzero((test_m > 0) & isl_crop_mask)) < 3:
                    continue

            is_micro = (
                ((is_base_micro or is_satellite_micro) and outer_idx == 0)
                or (outer_idx > 0 and (loop_area <= 450.0 or (main_group_area_full > 0.0 and loop_area < 0.04 * main_group_area_full)))
            )

            rings_c: list[np.ndarray] = []
            shell_tris: list[tuple[int, int, int]] = []

            if is_micro and not cur_holes:
                max_v_micro = 4 if is_satellite_micro else 6
                has_multi = (n_labels > 2) or (len(valid_outers) > 1)
                use_contour_micro = False
                if outer_idx == 0 and len(valid_outers) == 1:
                    micro_margin = min(eff_margin_full, 2.0) if has_multi else eff_margin_full
                    cand_micro = _build_micro_island_polygon(
                        isl_crop_mask,
                        crop_x0=crop_x0,
                        crop_y0=crop_y0,
                        inv_scale=inv_scale,
                        margin_full=micro_margin,
                        max_verts=max_v_micro,
                    )
                    if n_labels > 2 and not outers_pre_shifted:
                        poly_w = np.round(cand_micro * work_scale).astype(np.int32)
                        px0 = max(0, int(poly_w[:, 0].min()))
                        py0 = max(0, int(poly_w[:, 1].min()))
                        px1 = min(work_w, int(poly_w[:, 0].max()) + 1)
                        py1 = min(work_h, int(poly_w[:, 1].max()) + 1)
                        if px1 > px0 and py1 > py0:
                            tmp_m = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                            cv2.fillPoly(tmp_m, [poly_w - np.array([px0, py0], dtype=np.int32)], 1)
                            other_grp = (group_labels[py0:py1, px0:px1] != lbl) & (grouped_mask[py0:py1, px0:px1] > 0)
                            if np.any((tmp_m > 0) & other_grp):
                                use_contour_micro = True
                    if not use_contour_micro:
                        primary_outer = cand_micro
                        if not outers_pre_shifted and canonical_flip:
                            cur_holes = [h.copy() for h in cur_holes]
                else:
                    use_contour_micro = not outers_pre_shifted

                if use_contour_micro:
                    if not outers_pre_shifted and canonical_flip:
                        tmp_o = primary_outer_raw.copy()
                        tmp_o[:, 0] = flip_x_full - tmp_o[:, 0]
                        tmp_o = tmp_o[::-1].copy()
                    else:
                        tmp_o = primary_outer_raw
                    if not outers_pre_shifted:
                        tmp_o = tmp_o + np.array([off_x, off_y], dtype=np.float64)
                    primary_outer = tmp_o
                elif outer_idx > 0 or len(valid_outers) > 1:
                    primary_outer = primary_outer_raw
            else:
                # Canonical staggered double-ring construction BEFORE horizontal unflip
                outer_perim_full = (
                    float(
                        np.sum(
                            np.linalg.norm(
                                np.roll(primary_outer_c, -1, axis=0) - primary_outer_c,
                                axis=1,
                            )
                        )
                    )
                    if not outers_pre_shifted and len(primary_outer_c) >= 3
                    else 0.0
                )
                mean_r_full = 2.0 * isl_area_full / max(1.0, outer_perim_full)
                req_in_px = float(params.inner_margin_px)
                allow_double_ring = (
                    not outers_pre_shifted
                    and not is_micro
                    and req_in_px > 0.5
                    and not cur_holes
                    and isl_area_full >= 2000.0
                    and min(act_w_full, act_h_full) >= 15.0
                    and max_in_full >= max(12.0, 2.5 * req_in_px)
                    and mean_r_full >= max(9.0, 1.8 * req_in_px)
                )
                if allow_double_ring and params.auto_spacing and eff_out_full > 36.0:
                    if max_in_full < 0.45 * eff_out_full:
                        allow_double_ring = False
                if allow_double_ring and params.smart_auto_preset:
                    char_ref = (
                        float(params.character_ref_side_px)
                        if float(params.character_ref_side_px) > 128.0
                        else max(4096.0, float(max_side) * 2.2)
                    )
                    rel_side = max(act_w_full, act_h_full) / max(512.0, char_ref)
                    if (rel_side < 0.065 or isl_area_full < 0.00065 * char_ref * char_ref) and max_in_full < max(
                        72.0, 0.011 * char_ref
                    ):
                        allow_double_ring = False
                if allow_double_ring:
                    outer_work_c = primary_outer_c * work_scale + float(pad)
                    req_in_w = float(params.inner_margin_px) * work_scale
                    rings_c, shell_tris = build_staggered_double_rings(
                        outer_work=outer_work_c,
                        sdf_local=sdf_local_c,
                        dist_in=dist_in_c,
                        margin_w=margin_w,
                        req_in_w=req_in_w,
                        pad=pad,
                        inv_scale=inv_scale,
                        off_x=0.0,
                        off_y=0.0,
                    )

                if not outers_pre_shifted:
                    if canonical_flip:
                        primary_outer = primary_outer_c.copy()
                        primary_outer[:, 0] = flip_x_full - primary_outer[:, 0]
                        primary_outer = primary_outer[::-1].copy()

                        unflipped_holes: list[np.ndarray] = []
                        for hl in cur_holes:
                            hl_u = hl.copy()
                            hl_u[:, 0] = flip_x_full - hl_u[:, 0]
                            unflipped_holes.append(hl_u[::-1].copy())
                        cur_holes = unflipped_holes
                        cur_hole_pts = [(flip_x_full - hx, hy) for hx, hy in cur_hole_pts]

                        if rings_c and shell_tris:
                            # Remap shell_tris vertex indices for reversed loops and flip winding (a, c, b)
                            idx_map: list[int] = []
                            n_po = len(primary_outer_c)
                            idx_map.extend(range(n_po - 1, -1, -1))
                            base_v = n_po
                            unflipped_rings: list[np.ndarray] = []
                            for rc_idx, rc in enumerate(rings_c):
                                m_rc = len(rc)
                                rc_u = rc.copy()
                                rc_u[:, 0] = flip_x_full - rc_u[:, 0]
                                if rc_idx == 0 and m_rc == n_po:
                                    # Preserve exact 1-to-1 half-step stagger alignment I'_j <-> midpoint(O'_j, O'_{j+1})
                                    new_ord = [(m_rc - 2 - j) % m_rc for j in range(m_rc)]
                                    unflipped_rings.append(rc_u[new_ord].copy())
                                    idx_map.extend(base_v + ((m_rc - 2 - k) % m_rc) for k in range(m_rc))
                                else:
                                    unflipped_rings.append(rc_u[::-1].copy())
                                    idx_map.extend(range(base_v + m_rc - 1, base_v - 1, -1))
                                base_v += m_rc
                            rings_c = unflipped_rings
                            shell_tris = [(idx_map[a], idx_map[c], idx_map[b]) for a, b, c in shell_tris]
                    else:
                        primary_outer = primary_outer_c

                    shift_xy = np.array([off_x, off_y], dtype=np.float64)
                    primary_outer = primary_outer + shift_xy
                    cur_holes = [hl + shift_xy for hl in cur_holes]
                    cur_hole_pts = [(hx + off_x, hy + off_y) for hx, hy in cur_hole_pts]
                    rings_c = [rg + shift_xy for rg in rings_c]
                else:
                    primary_outer = primary_outer_raw

            inner_ring: np.ndarray | None = rings_c[0] if rings_c else None
            extra_inner_rings: list[np.ndarray] = list(rings_c[1:]) if len(rings_c) > 1 else []
            if inner_ring is not None:
                all_inner.append(inner_ring)

            if outer_idx == 0:
                # Stamp into global masks once per label
                env_local = (sdf_local <= margin_w).astype(np.uint8)
                global_env_padded[crop_y0 : crop_y0 + ch + 2 * pad, crop_x0 : crop_x0 + cw + 2 * pad] |= env_local
                global_active_padded[crop_y0 : crop_y0 + ch + 2 * pad, crop_x0 : crop_x0 + cw + 2 * pad] |= mask_with_holes
            else:
                env_local = (sdf_local <= margin_w).astype(np.uint8)

            bbox_full = (
                max(0, int(math.floor(crop_x0 * inv_scale))),
                max(0, int(math.floor(crop_y0 * inv_scale))),
                min(full_w, int(math.ceil(crop_x1 * inv_scale))),
                min(full_h, int(math.ceil(crop_y1 * inv_scale))),
            )
            all_outer.append(primary_outer)
            all_holes.extend(cur_holes)
            all_hole_pts.extend(cur_hole_pts)

            islands.append(
                IslandEnvelope(
                    island_id=len(islands) + 1,
                    bbox_full=bbox_full,
                    bbox_max_side=bbox_max_side,
                    area_px=abs(_polygon_signed_area(primary_outer)) if outer_idx > 0 else float(len(xs_i)) * inv_scale * inv_scale,
                    aspect_ratio=_compute_obb_aspect(primary_outer),
                    outer_contour=primary_outer,
                    hole_contours=cur_holes,
                    hole_points=cur_hole_pts,
                    inner_ring=inner_ring,
                    **_crop_island_mask(isl_active),
                    envelope_mask_padded=env_local,
                    sdf_raw=sdf_local,
                    pad=pad,
                    work_scale=work_scale,
                    eff_outline_spacing_px=eff_out_full,
                    eff_interior_spacing_px=eff_int_full,
                    shell_tris=shell_tris,
                    extra_inner_rings=extra_inner_rings,
                )
            )

    if not islands:
        fallback = extract_alpha_envelope(alpha, params)
        isl = IslandEnvelope(
            island_id=1,
            bbox_full=(0, 0, full_w, full_h),
            bbox_max_side=float(max_side),
            area_px=float(full_w * full_h),
            aspect_ratio=1.0,
            outer_contour=fallback.outer_contours[0],
            hole_contours=[],
            hole_points=[],
            inner_ring=None,
            **_crop_island_mask(active),
            envelope_mask_padded=fallback.envelope_mask_padded,
            sdf_raw=fallback.sdf_raw,
            pad=fallback.pad,
            work_scale=work_scale,
            eff_outline_spacing_px=fallback.eff_outline_spacing_px,
            eff_interior_spacing_px=fallback.eff_interior_spacing_px,
        )
        return [isl], fallback

    if global_sdf_raw is None:
        gsdf_key = (alpha_fp, int(params.alpha_threshold), pad, bool(params.fill_holes), n_labels, round(float(margin_w), 3), int(group_r), tuple(alpha.shape))
        with _ENV_LOCK:
            cached_g = _GLOBAL_SDF_CACHE.get(gsdf_key)
            if cached_g is not None:
                _GLOBAL_SDF_CACHE.move_to_end(gsdf_key)
        if cached_g is None:
            dist_out_g = cv2.distanceTransform(1 - global_active_padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            dist_in_g = cv2.distanceTransform(global_active_padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            global_sdf_raw = (dist_out_g - dist_in_g).astype(np.float32)
            with _ENV_LOCK:
                _GLOBAL_SDF_CACHE[gsdf_key] = global_sdf_raw
                while len(_GLOBAL_SDF_CACHE) > 8:
                    _GLOBAL_SDF_CACHE.popitem(last=False)
        else:
            global_sdf_raw = cached_g

    main_isl = max(islands, key=lambda x: x.area_px)
    combined = EnvelopeResult(
        outer_contours=all_outer,
        primary_contours=all_outer,
        outer_rim_contours=all_outer if params.outer_margin_px >= 2.0 else [],
        hole_contours=all_holes,
        hole_points=all_hole_pts,
        inner_contours=all_inner,
        sdf_raw=global_sdf_raw,
        envelope_mask_padded=global_env_padded,
        active_mask_padded=global_active_padded,
        pad=pad,
        work_scale=work_scale,
        bbox_max_side=main_isl.bbox_max_side,
        eff_outline_spacing_px=main_isl.eff_outline_spacing_px,
        eff_interior_spacing_px=main_isl.eff_interior_spacing_px,
        outer_rim_active=params.outer_margin_px >= 2.0,
    )
    res_final = (islands, combined)
    with _ENV_LOCK:
        _ENV_RESULT_CACHE[env_key] = res_final
        while len(_ENV_RESULT_CACHE) > 2:
            _ENV_RESULT_CACHE.popitem(last=False)
    return res_final
