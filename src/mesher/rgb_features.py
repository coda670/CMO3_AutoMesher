"""Channel 2: 4-mode CIELAB RGB texture analyzer with 1024px working-resolution cap."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .alpha_envelope import MAX_WORK_SIDE
from .params import MesherParams, resolve_effective_spacing


@dataclass
class RgbFeatureResult:
    """Extracted RGB texture importance map and optional hard structural polylines."""

    gradient_map: np.ndarray  # Working-resolution (wh, ww) float32 in [0, 1]
    feature_lines: list[np.ndarray]  # Full-resolution list of (K, 2) float64 polylines
    safe_mask: np.ndarray  # Working-resolution (wh, ww) bool
    work_scale: float  # gradient_coords = full_coords * work_scale


def _compute_ridge_salience(lab: np.ndarray, safe_mask: np.ndarray) -> np.ndarray:
    """Detect single-pixel stroke/crease centerlines across 4 orientations and 2 half-widths."""
    h, w = lab.shape[:2]
    if h < 6 or w < 6:
        return np.zeros((h, w), dtype=np.float32)

    sal = np.zeros((h, w), dtype=np.float32)
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))
    padded = np.pad(lab, ((3, 3), (3, 3), (0, 0)), mode="edge")

    for r in (1, 2, 3):
        for dx, dy in directions:
            ox, oy = dx * r, dy * r
            c = padded[3 : 3 + h, 3 : 3 + w]
            p = padded[3 + oy : 3 + oy + h, 3 + ox : 3 + ox + w]
            m = padded[3 - oy : 3 - oy + h, 3 - ox : 3 - ox + w]

            dl_p = c[:, :, 0] - p[:, :, 0]
            dl_m = c[:, :, 0] - m[:, :, 0]
            same_sign_l = (dl_p * dl_m) > 0.0
            ridge_l = np.where(same_sign_l, np.minimum(np.abs(dl_p), np.abs(dl_m)), 0.0)

            da_p = c[:, :, 1] - p[:, :, 1]
            da_m = c[:, :, 1] - m[:, :, 1]
            db_p = c[:, :, 2] - p[:, :, 2]
            db_m = c[:, :, 2] - m[:, :, 2]
            same_sign_c = (da_p * da_m + db_p * db_m) > 0.0
            d_cp = np.sqrt(da_p * da_p + db_p * db_p)
            d_cm = np.sqrt(da_m * da_m + db_m * db_m)
            ridge_c = np.where(same_sign_c, 0.7 * np.minimum(d_cp, d_cm), 0.0)

            sal = np.maximum(sal, np.maximum(ridge_l, ridge_c))

    sal[~safe_mask] = 0.0
    return sal


def _build_zhang_suen_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute 256-entry lookup tables for Zhang-Suen thinning step 1 & step 2."""
    lut1 = np.zeros(256, dtype=bool)
    lut2 = np.zeros(256, dtype=bool)
    for code in range(256):
        p = [(code >> i) & 1 for i in range(8)]  # p2..p9
        neighbors = sum(p)
        if 2 <= neighbors <= 6:
            seq = sum((p[i] == 0 and p[(i + 1) % 8] == 1) for i in range(8))
            if seq == 1:
                p2, _p3, p4, _p5, p6, _p7, p8, _p9 = p
                if (p2 * p4 * p6 == 0) and (p4 * p6 * p8 == 0):
                    lut1[code] = True
                if (p2 * p4 * p8 == 0) and (p2 * p6 * p8 == 0):
                    lut2[code] = True
    return lut1, lut2


_ZS_LUT1, _ZS_LUT2 = _build_zhang_suen_luts()


def _zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Fast LUT-based active-pixel Zhang-Suen skeletonization."""
    ys0, xs0 = np.nonzero(binary)
    if len(xs0) == 0:
        return np.zeros_like(binary, dtype=bool)

    y0 = max(0, int(ys0.min()) - 1)
    y1 = min(binary.shape[0], int(ys0.max()) + 2)
    x0 = max(0, int(xs0.min()) - 1)
    x1 = min(binary.shape[1], int(xs0.max()) + 2)

    pad = np.pad(binary[y0:y1, x0:x1].astype(np.uint8), 1, mode="constant", constant_values=0)
    ys, xs = np.nonzero(pad)
    for _ in range(80):
        changed = False
        for lut in (_ZS_LUT1, _ZS_LUT2):
            code = (
                pad[ys - 1, xs]
                | (pad[ys - 1, xs + 1] << 1)
                | (pad[ys, xs + 1] << 2)
                | (pad[ys + 1, xs + 1] << 3)
                | (pad[ys + 1, xs] << 4)
                | (pad[ys + 1, xs - 1] << 5)
                | (pad[ys, xs - 1] << 6)
                | (pad[ys - 1, xs - 1] << 7)
            )
            rem = lut[code]
            if np.any(rem):
                pad[ys[rem], xs[rem]] = 0
                keep = ~rem
                ys, xs = ys[keep], xs[keep]
                changed = True
                if len(ys) == 0:
                    return np.zeros_like(binary, dtype=bool)
        if not changed:
            break

    out = np.zeros_like(binary, dtype=bool)
    out[y0:y1, x0:x1] = pad[1:-1, 1:-1] > 0
    return out


def _trace_skeleton_polylines(skel: np.ndarray) -> list[np.ndarray]:
    """Trace 8-connected skeleton pixels into open polylines split at junctions."""
    ys, xs = np.nonzero(skel)
    if len(xs) < 2:
        return []

    nodes = set(zip(xs.tolist(), ys.tolist()))
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in nodes:
        nbrs = [(x + dx, y + dy) for dx, dy in offsets if (x + dx, y + dy) in nodes]
        if nbrs:
            adj[(x, y)] = nbrs

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[np.ndarray] = []

    def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a < b else (b, a)

    specials = [pt for pt, nbrs in adj.items() if len(nbrs) != 2]
    for start in specials:
        for nxt in adj[start]:
            ek = _edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nxt]
            curr = nxt
            while len(adj.get(curr, [])) == 2:
                n0, n1 = adj[curr]
                ek0 = _edge_key(curr, n0)
                ek1 = _edge_key(curr, n1)
                if ek0 not in visited_edges:
                    visited_edges.add(ek0)
                    curr = n0
                    chain.append(curr)
                elif ek1 not in visited_edges:
                    visited_edges.add(ek1)
                    curr = n1
                    chain.append(curr)
                else:
                    break
            if len(chain) >= 3:
                polylines.append(np.array(chain, dtype=np.float64))

    for start in list(adj.keys()):
        for nxt in adj[start]:
            ek = _edge_key(start, nxt)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            chain = [start, nxt]
            curr = nxt
            while True:
                nbrs = adj.get(curr, [])
                moved = False
                for cand in nbrs:
                    cek = _edge_key(curr, cand)
                    if cek not in visited_edges:
                        visited_edges.add(cek)
                        curr = cand
                        chain.append(curr)
                        moved = True
                        break
                if not moved or curr == start:
                    break
            if len(chain) >= 4:
                polylines.append(np.array(chain, dtype=np.float64))

    return polylines


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _simplify_and_resample_polyline(
    pts: np.ndarray,
    simplify_tol_px: float,
    max_step_px: float,
) -> np.ndarray:
    """Simplify polyline with Douglas-Peucker and subdivide only segments exceeding max_step_px."""
    is_closed = len(pts) >= 4 and float(np.linalg.norm(pts[0] - pts[-1])) < 1.5
    approx_in = pts[:-1] if is_closed else pts
    if len(approx_in) < 2:
        return pts

    cv_pts = approx_in.astype(np.float32).reshape(-1, 1, 2)
    simplified = cv2.approxPolyDP(cv_pts, epsilon=float(simplify_tol_px), closed=is_closed)
    s_pts = simplified.reshape(-1, 2).astype(np.float64)
    if is_closed and len(s_pts) >= 3:
        s_pts = np.vstack([s_pts, s_pts[0:1]])

    if len(s_pts) < 2:
        return s_pts

    out: list[np.ndarray] = [s_pts[0]]
    for i in range(len(s_pts) - 1):
        p0 = s_pts[i]
        p1 = s_pts[i + 1]
        d = float(np.linalg.norm(p1 - p0))
        if d > max_step_px * 1.45:
            k = max(2, int(round(d / max_step_px)))
            for j in range(1, k):
                t = j / k
                out.append(p0 * (1.0 - t) + p1 * t)
        out.append(p1)
    return np.array(out, dtype=np.float64)


def extract_rgb_features(
    rgba: np.ndarray,
    params: MesherParams,
    bbox_max_side: float | None = None,
) -> RgbFeatureResult:
    """Extract CIELAB soft density gradient map and optional hard structural polylines."""
    full_h, full_w = rgba.shape[:2]
    max_side = max(full_h, full_w)
    rgb_cap = 768 if params.rgb_mode == "density_weight" else MAX_WORK_SIDE
    work_scale = min(1.0, float(rgb_cap) / max(1, max_side))
    ww = max(8, int(round(full_w * work_scale)))
    wh = max(8, int(round(full_h * work_scale)))
    work_scale = ww / max(1.0, float(full_w))

    if params.rgb_mode == "off" or params.topology_mode != "cdt":
        return RgbFeatureResult(
            gradient_map=np.zeros((wh, ww), dtype=np.float32),
            feature_lines=[],
            safe_mask=np.zeros((wh, ww), dtype=bool),
            work_scale=work_scale,
        )

    if work_scale < 0.999:
        rgb_w = cv2.resize(rgba[:, :, :3], (ww, wh), interpolation=cv2.INTER_AREA)
        alpha_w = cv2.resize(rgba[:, :, 3], (ww, wh), interpolation=cv2.INTER_AREA)
    else:
        rgb_w = rgba[:, :, :3]
        alpha_w = rgba[:, :, 3]

    high_alpha = alpha_w >= 128
    if np.count_nonzero(high_alpha) < 32:
        high_alpha = alpha_w >= max(8, params.alpha_threshold)

    erode_r = max(1, int(round(params.safe_alpha_erode_px * work_scale)))
    ksize = 2 * erode_r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    safe_mask = cv2.erode(high_alpha.astype(np.uint8), kernel, iterations=1) > 0

    if np.count_nonzero(safe_mask) < 16:
        return RgbFeatureResult(
            gradient_map=np.zeros((wh, ww), dtype=np.float32),
            feature_lines=[],
            safe_mask=safe_mask,
            work_scale=work_scale,
        )

    rgb_f32 = rgb_w.astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2LAB)

    if params.rgb_denoise_strength > 0.01:
        sigma_color = float(4.0 + 24.0 * params.rgb_denoise_strength)
        sigma_space = float(2.0 + 3.5 * params.rgb_denoise_strength)
        lab_proc = cv2.bilateralFilter(lab, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    else:
        lab_proc = lab

    gx = cv2.Scharr(lab_proc, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(lab_proc, cv2.CV_32F, 0, 1) / 32.0
    grad_mag = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))
    grad_mag[~safe_mask] = 0.0

    ridge_sal = _compute_ridge_salience(lab_proc, safe_mask)

    raw_energy = grad_mag + 0.8 * ridge_sal
    norm_scale = max(2.5, 22.0 * (1.10 - 0.90 * params.rgb_sensitivity))
    imp = np.clip(raw_energy / norm_scale, 0.0, 1.0)
    imp_smooth = cv2.GaussianBlur(imp, (0, 0), 4.0)
    max_imp = float(np.max(imp_smooth[safe_mask])) if np.any(safe_mask) else 0.0
    if max_imp > 1e-4:
        imp_smooth = np.clip(imp_smooth / max(0.35, max_imp * 0.95), 0.0, 1.0)
    imp_smooth[~safe_mask] = 0.0

    if bbox_max_side is None:
        ys_s, xs_s = np.nonzero(safe_mask)
        bbox_max_side = float(max(xs_s.max() - xs_s.min() + 1, ys_s.max() - ys_s.min() + 1)) / work_scale
    eff_outline_full, eff_interior_full = resolve_effective_spacing(bbox_max_side, params)

    feature_lines: list[np.ndarray] = []
    if params.rgb_mode in ("edge_snap", "hybrid"):
        mode_mult = 1.15 if params.rgb_mode == "hybrid" else 1.0
        grad_thresh = mode_mult * max(1.4, 8.5 * (1.10 - 0.90 * params.rgb_sensitivity))
        ridge_thresh = mode_mult * max(1.2, 5.0 * (1.10 - 0.90 * params.rgb_sensitivity))

        ridge_bin = (ridge_sal >= ridge_thresh) & safe_mask
        ridge_dilated = cv2.dilate(ridge_bin.astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        grad_bin = (grad_mag >= grad_thresh) & safe_mask & (~ridge_dilated)

        combined_u8 = cv2.morphologyEx(
            (ridge_bin | grad_bin).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        skel = _zhang_suen_thinning(combined_u8 > 0)
        raw_chains = _trace_skeleton_polylines(skel)

        max_seg_step_w = max(5.0, min(eff_outline_full, eff_interior_full) * work_scale)
        min_len_w = max(4.0, params.min_feature_length_px * work_scale * (1.15 if params.rgb_mode == "hybrid" else 1.0))
        simp_tol_w = max(0.5, params.feature_simplify_tol_px * work_scale)

        candidates: list[tuple[float, np.ndarray]] = []
        for ch in raw_chains:
            if _polyline_length(ch) < min_len_w:
                continue
            simp = _simplify_and_resample_polyline(
                ch,
                simplify_tol_px=simp_tol_w,
                max_step_px=max_seg_step_w,
            )
            slen = _polyline_length(simp)
            if len(simp) >= 2 and slen >= min_len_w * 0.85:
                candidates.append((slen, simp))

        candidates.sort(key=lambda item: -item[0])
        sep_px = max(4, int(round(0.32 * max_seg_step_w)))
        occ_mask = np.zeros((wh, ww), dtype=np.uint8)
        dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * sep_px + 1, 2 * sep_px + 1))
        inv_scale = 1.0 / work_scale
        for _length, simp in candidates:
            probe_pts = np.round(simp).astype(np.int32)
            px = np.clip(probe_pts[:, 0], 0, ww - 1)
            py = np.clip(probe_pts[:, 1], 0, wh - 1)
            if float(np.mean(occ_mask[py, px] > 0)) > 0.55:
                continue
            feature_lines.append(simp * inv_scale)
            line_buf = np.zeros((wh, ww), dtype=np.uint8)
            cv2.polylines(line_buf, [probe_pts.reshape(-1, 1, 2)], False, 1, thickness=1)
            occ_mask |= cv2.dilate(line_buf, dil_k, iterations=1)

    return RgbFeatureResult(
        gradient_map=imp_smooth.astype(np.float32),
        feature_lines=feature_lines,
        safe_mask=safe_mask,
        work_scale=work_scale,
    )
