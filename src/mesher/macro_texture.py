"""Macroscopic texture bone-line extractor with vectorized bridging and L1/L2 caching."""

from __future__ import annotations

import math
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .alpha_envelope import IslandEnvelope
from .params import MesherParams
from .rgb_features import _polyline_length, _trace_skeleton_polylines, _zhang_suen_thinning

MAX_TEX_WORK_SIDE = 768
MAX_LINE_WORK_SIDE = 1024
MAX_BLOCK_WORK_SIDE = 640

_CACHE_LOCK = threading.Lock()
_L1_CACHE: OrderedDict[tuple, "_L1BaseFeatures"] = OrderedDict()
_L2_CACHE: OrderedDict[tuple, "_L2RawFeatures"] = OrderedDict()
_MAX_L1_ENTRIES = 8
_MAX_L2_ENTRIES = 16


def clear_macro_texture_caches() -> None:
    """Clear L1/L2 texture feature caches."""
    with _CACHE_LOCK:
        _L1_CACHE.clear()
        _L2_CACHE.clear()


@dataclass
class MacroTextureResult:
    """Extracted macro structural bone lines in full Raster pixel coordinates."""

    feature_lines: list[np.ndarray]
    feature_ids: list[str]
    color_block_count: int = 0
    crease_line_count: int = 0


@dataclass
class _L1BaseFeatures:
    cw: int
    ch: int
    canonical_flip: bool
    # Pathway 1 base tensors
    lw: int
    lh: int
    inv_lx: float
    inv_ly: float
    safe_mask_l: np.ndarray | None
    safe_area_l: int
    dist_border_l: np.ndarray | None
    min_border_dist_l: float
    bh_resp_l: np.ndarray | None
    soft_valley_l: np.ndarray | None
    # Pathway 2 base tensors
    bw: int
    bh: int
    inv_bx: float
    inv_by: float
    safe_mask_b: np.ndarray | None
    safe_area_b: int
    l_f: np.ndarray | None
    a_f: np.ndarray | None
    b_f: np.ndarray | None
    c_f: np.ndarray | None
    grad_lab: np.ndarray | None
    l_dom: float
    a_dom: float
    b_dom: float
    de_dom: np.ndarray | None
    l_raw_l: np.ndarray | None = None
    mask_l: np.ndarray | None = None
    l_bg_l: np.ndarray | None = None
    is_translucent_glow: bool = False
    soft_valley_computed: bool = False
    kmeans_labels: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class _L2RawFeatures:
    raw_block_contours_b: list[tuple[np.ndarray, int]]
    raw_crease_chains_l: list[np.ndarray]


def _rgba_fingerprint(rgba: np.ndarray) -> tuple[int, int, int, int, int]:
    """Fast ~0.04 ms content fingerprint immune to pointer reuse and resilient across copies."""
    h, w = rgba.shape[:2]
    sy = max(1, h // 24)
    sx = max(1, w // 24)
    grid_crc = zlib.crc32(np.ascontiguousarray(rgba[::sy, ::sx]).data)
    mid_row_crc = zlib.crc32(np.ascontiguousarray(rgba[h // 2]).data)
    mid_col_crc = zlib.crc32(np.ascontiguousarray(rgba[:, w // 2]).data)
    return (h, w, grid_crc, mid_row_crc, mid_col_crc)


def _dp_open(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker simplification for an open polyline."""
    if len(pts) <= 2:
        return pts
    a = pts[0]
    b = pts[-1]
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 < 1e-12:
        dists = np.linalg.norm(pts - a[None, :], axis=1)
    else:
        t = np.clip(((pts - a[None, :]) @ ab) / ab_len2, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        dists = np.linalg.norm(pts - proj, axis=1)
    idx = int(np.argmax(dists))
    if float(dists[idx]) > tol:
        left = _dp_open(pts[: idx + 1], tol)
        right = _dp_open(pts[idx:], tol)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def _simplify_closed_loop_target(
    contour_xy: np.ndarray,
    base_tol: float,
    min_verts: int = 5,
    max_verts: int = 16,
) -> np.ndarray:
    """Simplify a closed contour via cv2.approxPolyDP into a clean [min_verts..max_verts] polygon."""
    pts = contour_xy.astype(np.float32).reshape(-1, 1, 2)
    tol = max(1.0, float(base_tol))
    approx = cv2.approxPolyDP(pts, epsilon=tol, closed=True)
    for _ in range(10):
        if len(approx) <= max_verts:
            break
        tol *= 1.32
        approx = cv2.approxPolyDP(pts, epsilon=tol, closed=True)
    if len(approx) < min_verts and len(contour_xy) >= min_verts:
        t_low = max(1.0, float(base_tol) * 0.45)
        approx_low = cv2.approxPolyDP(pts, epsilon=t_low, closed=True)
        if min_verts <= len(approx_low) <= max_verts + 2:
            approx = approx_low

    out = approx.reshape(-1, 2).astype(np.float64)
    if len(out) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack([out, out[0:1]])


def _prune_skeleton_stubs(skel: np.ndarray, max_stub_px: int) -> np.ndarray:
    """Iteratively peel short endpoint branches attached to skeleton junctions."""
    if max_stub_px <= 1 or not np.any(skel):
        return skel
    ys, xs = np.nonzero(skel)
    nodes = set(zip(xs.tolist(), ys.tolist()))
    offsets = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    adj: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for x, y in nodes:
        adj[(x, y)] = {(x + dx, y + dy) for dx, dy in offsets if (x + dx, y + dy) in nodes}

    changed = True
    while changed:
        changed = False
        endpoints = [pt for pt, nbrs in adj.items() if len(nbrs) == 1]
        for ep in endpoints:
            if ep not in adj or len(adj[ep]) != 1:
                continue
            branch = [ep]
            prev = ep
            curr = next(iter(adj[ep]))
            while len(adj.get(curr, ())) == 2 and len(branch) <= max_stub_px:
                branch.append(curr)
                n0, n1 = tuple(adj[curr])
                nxt = n1 if n0 == prev else n0
                prev, curr = curr, nxt
            if len(adj.get(curr, ())) >= 3 and len(branch) <= max_stub_px:
                for b in branch:
                    for nb in list(adj.get(b, ())):
                        adj[nb].discard(b)
                    adj.pop(b, None)
                changed = True

    out = np.zeros_like(skel, dtype=bool)
    for x, y in adj:
        out[y, x] = True
    return out


def _make_feature_id(kind: str, pts: np.ndarray) -> str:
    cx = int(round(float(np.mean(pts[:, 0]))))
    cy = int(round(float(np.mean(pts[:, 1]))))
    length = int(round(_polyline_length(pts)))
    return f"m_{kind}_{cx}_{cy}_{length}"


def _fill_exterior_smooth(arr_f32: np.ndarray, mask_bool: np.ndarray, ksize: int = 17) -> np.ndarray:
    """Extrapolate interior values smoothly outside mask_bool so boundary morphology has zero halo."""
    if not np.any(mask_bool):
        return arr_f32
    seed = mask_bool.astype(np.float32)
    med = float(np.median(arr_f32[mask_bool]))
    k = (ksize, ksize)
    num = cv2.boxFilter(arr_f32 * seed, -1, k, borderType=cv2.BORDER_REPLICATE)
    den = cv2.boxFilter(seed, -1, k, borderType=cv2.BORDER_REPLICATE)
    ext = np.where(den > 1e-5, num / np.maximum(den, 1e-5), med)
    return np.where(mask_bool, arr_f32, ext)


def _adaptive_erode(mask_bool: np.ndarray, target_r: int, min_keep_ratio: float = 0.45) -> tuple[np.ndarray, int]:
    """Erode mask cleanly by target_r, backing off on narrow ribbons so core area stays intact."""
    area0 = int(np.count_nonzero(mask_bool))
    if area0 == 0 or target_r <= 0:
        return mask_bool, 0
    r = target_r
    while r >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        eroded = cv2.erode(mask_bool.astype(np.uint8), k, iterations=1) > 0
        if int(np.count_nonzero(eroded)) >= int(area0 * min_keep_ratio) or r == 1:
            return eroded, r
        r = max(1, r // 2) if r > 2 else 1
        if r == 1:
            k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            eroded1 = cv2.erode(mask_bool.astype(np.uint8), k1, iterations=1) > 0
            return (eroded1, 1) if np.any(eroded1) else (mask_bool, 0)
    return mask_bool, 0


def _endpoint_outward_tangent(pts: np.ndarray, at_start: bool) -> np.ndarray:
    """Unit tangent vector pointing outward past the polyline endpoint."""
    span = min(5, len(pts) - 1)
    if at_start:
        v = pts[0] - pts[span]
    else:
        v = pts[-1] - pts[-1 - span]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros(2, dtype=np.float64)


def _bridge_aligned_polylines(
    chains: list[np.ndarray],
    max_gap_px: float,
    min_cos: float = 0.50,
) -> list[np.ndarray]:
    """Vectorized O(M^2) endpoint gap bridging aligned by tangent cosines (no side-bridging)."""
    polys = [np.asarray(c, dtype=np.float64) for c in chains if len(c) >= 2]
    if len(polys) <= 1 or max_gap_px <= 1.0:
        return polys

    closed_polys: list[np.ndarray] = []
    open_polys: list[np.ndarray] = []
    for p in polys:
        if len(p) > 5 and float(math.hypot(float(p[0, 0] - p[-1, 0]), float(p[0, 1] - p[-1, 1]))) < 2.0:
            closed_polys.append(p)
        else:
            open_polys.append(p)

    m = len(open_polys)
    if m <= 1:
        return closed_polys + open_polys

    ep_pos = np.empty((2 * m, 2), dtype=np.float64)
    ep_tan = np.empty((2 * m, 2), dtype=np.float64)
    ep_valid = np.empty(2 * m, dtype=bool)
    for k, p in enumerate(open_polys):
        ep_pos[2 * k] = p[0]
        ep_pos[2 * k + 1] = p[-1]
        t0 = _endpoint_outward_tangent(p, True)
        t1 = _endpoint_outward_tangent(p, False)
        ep_tan[2 * k] = t0
        ep_tan[2 * k + 1] = t1
        ep_valid[2 * k] = float(np.dot(t0, t0)) > 0.25
        ep_valid[2 * k + 1] = float(np.dot(t1, t1)) > 0.25

    idx_a, idx_b = np.triu_indices(2 * m, k=1)
    pair_mask = ((idx_a // 2) != (idx_b // 2)) & ep_valid[idx_a] & ep_valid[idx_b]
    if not np.any(pair_mask):
        return closed_polys + open_polys

    idx_a = idx_a[pair_mask]
    idx_b = idx_b[pair_mask]
    diff = ep_pos[idx_b] - ep_pos[idx_a]
    dist2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    max_g2 = max_gap_px * max_gap_px
    near = (dist2 > 1e-10) & (dist2 <= max_g2)
    if not np.any(near):
        return closed_polys + open_polys

    idx_a = idx_a[near]
    idx_b = idx_b[near]
    diff = diff[near]
    dist = np.sqrt(dist2[near])
    u = diff / dist[:, None]
    c1 = np.sum(ep_tan[idx_a] * u, axis=1)
    c2 = np.sum(ep_tan[idx_b] * (-u), axis=1)

    ok = ((dist <= 3.5) & (c1 >= 0.25) & (c2 >= 0.25)) | (
        (dist > 3.5) & (c1 >= min_cos) & (c2 >= min_cos)
    )
    if not np.any(ok):
        return closed_polys + open_polys

    cand_a = idx_a[ok]
    cand_b = idx_b[ok]
    cand_d = dist[ok]
    order = np.argsort(cand_d, kind="mergesort")

    # Single O(K) greedy chain-linking pass (strictly cycle-free via other_end tracking)
    other_end = [2 * (i // 2) + (1 - (i % 2)) for i in range(2 * m)]
    bridge_edge: dict[int, tuple[int, float]] = {}

    for pos_idx in order.tolist():
        ea = int(cand_a[pos_idx])
        eb = int(cand_b[pos_idx])
        if ea in bridge_edge or eb in bridge_edge:
            continue
        if other_end[ea] == eb:
            continue  # Would close an open chain into a loop
        d_val = float(cand_d[pos_idx])
        bridge_edge[ea] = (eb, d_val)
        bridge_edge[eb] = (ea, d_val)
        oa = other_end[ea]
        ob = other_end[eb]
        other_end[oa] = ob
        other_end[ob] = oa

    visited_poly = [False] * m
    merged_open: list[np.ndarray] = []
    for k in range(m):
        if visited_poly[k]:
            continue
        # Walk from whichever endpoint is an unbridged outer chain end
        start_ep = 2 * k if (2 * k not in bridge_edge) else (2 * k + 1 if (2 * k + 1 not in bridge_edge) else -1)
        if start_ep < 0:
            continue
        chunks: list[np.ndarray] = []
        cur_ep: int | None = start_ep
        prev_gap = float("inf")
        while cur_ep is not None:
            pk = cur_ep // 2
            visited_poly[pk] = True
            poly = open_polys[pk]
            directed = poly if (cur_ep % 2 == 0) else poly[::-1]
            if prev_gap < 1.5 and len(directed) > 1:
                chunks.append(directed[1:])
            else:
                chunks.append(directed)
            exit_ep = 2 * pk + (1 - (cur_ep % 2))
            nxt = bridge_edge.get(exit_ep)
            if nxt is None:
                cur_ep = None
            else:
                cur_ep, prev_gap = nxt
        merged_open.append(np.vstack(chunks) if len(chunks) > 1 else chunks[0])

    # Safety fallback in case any sub-chain existed without unvisited start
    for k in range(m):
        if not visited_poly[k]:
            merged_open.append(open_polys[k])

    return closed_polys + merged_open


def _sample_contour_edge_gradient(grad_map: np.ndarray, pts_xy: np.ndarray) -> float:
    """Measure average local Lab boundary gradient along contour points (rejects diffuse airbrush gradients)."""
    if len(pts_xy) == 0:
        return 0.0
    h, w = grad_map.shape
    xs = np.clip(np.round(pts_xy[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.round(pts_xy[:, 1]).astype(np.int32), 0, h - 1)
    best = grad_map[ys, xs].copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy = np.clip(ys + dy, 0, h - 1)
        xx = np.clip(xs + dx, 0, w - 1)
        best = np.maximum(best, grad_map[yy, xx])
    return float(np.mean(best))


def _is_specular_glint(
    l_dom: float,
    comp_l: float,
    comp_c: float,
    comp_area: int,
    safe_area: int,
) -> bool:
    """True when a small bright, low-chroma spot sits on a dark base (shoe/hairpin specular highlight)."""
    return (
        l_dom < 52.0
        and comp_l > l_dom + 18.0
        and comp_c < 17.0
        and comp_area < int(0.075 * safe_area)
    )


def _empty_l1_features(
    cw: int,
    ch: int,
    canonical_flip: bool,
    lw: int,
    lh: int,
    inv_lx: float,
    inv_ly: float,
    bw: int,
    bh: int,
    inv_bx: float,
    inv_by: float,
    is_translucent_glow: bool = False,
) -> _L1BaseFeatures:
    return _L1BaseFeatures(
        cw=cw,
        ch=ch,
        canonical_flip=canonical_flip,
        lw=lw,
        lh=lh,
        inv_lx=inv_lx,
        inv_ly=inv_ly,
        safe_mask_l=None,
        safe_area_l=0,
        dist_border_l=None,
        min_border_dist_l=2.2,
        bh_resp_l=None,
        soft_valley_l=None,
        is_translucent_glow=is_translucent_glow,
        soft_valley_computed=True,
        bw=bw,
        bh=bh,
        inv_bx=inv_bx,
        inv_by=inv_by,
        safe_mask_b=None,
        safe_area_b=0,
        l_f=None,
        a_f=None,
        b_f=None,
        c_f=None,
        grad_lab=None,
        l_dom=0.0,
        a_dom=0.0,
        b_dom=0.0,
        de_dom=None,
    )


def _get_or_compute_soft_valley(l1: _L1BaseFeatures) -> np.ndarray | None:
    """Compute multi-scale anisotropic soft-valley tensor lazily only when strength > 55%."""
    if l1.soft_valley_computed:
        return l1.soft_valley_l
    if (
        l1.is_translucent_glow
        or l1.l_raw_l is None
        or l1.mask_l is None
        or l1.l_bg_l is None
        or min(l1.lw, l1.lh) < 40
    ):
        l1.soft_valley_computed = True
        l1.soft_valley_l = None
        return None

    min_dim_l = min(l1.lw, l1.lh)
    v_erode = max(5, int(round(0.022 * min_dim_l)))
    sm_v, _ = _adaptive_erode(l1.mask_l, v_erode, min_keep_ratio=0.30)
    if int(np.count_nonzero(sm_v)) < 64:
        l1.soft_valley_computed = True
        l1.soft_valley_l = None
        return None

    l_raw_f = l1.l_raw_l
    l_pad_v = _fill_exterior_smooth(l_raw_f, l1.mask_l, ksize=21)
    v_boost = 1.0 + 0.55 * np.clip((l1.l_bg_l - 160.0) / 85.0, 0.0, 1.0)
    v_map = np.zeros_like(l_raw_f)
    for frac in (0.014, 0.028, 0.050):
        sig = float(np.clip(min_dim_l * frac, 4.5, 28.0))
        ls = cv2.GaussianBlur(l_pad_v, (0, 0), sigmaX=sig)
        dog = np.maximum(
            0.0,
            cv2.GaussianBlur(l_pad_v, (0, 0), sigmaX=sig * 2.2)
            - cv2.GaussianBlur(l_pad_v, (0, 0), sigmaX=sig * 0.45),
        )
        ixx = cv2.Sobel(ls, cv2.CV_32F, 2, 0, ksize=3) * (sig * sig * 0.25)
        iyy = cv2.Sobel(ls, cv2.CV_32F, 0, 2, ksize=3) * (sig * sig * 0.25)
        ixy = cv2.Sobel(ls, cv2.CV_32F, 1, 1, ksize=3) * (sig * sig * 0.25)
        tr = ixx + iyy
        det_rad = np.sqrt((ixx - iyy) ** 2 + 4.0 * ixy * ixy)
        lam1 = 0.5 * (tr + det_rad)
        lam2 = 0.5 * (tr - det_rad)
        aniso = np.clip(1.0 - np.abs(lam2) / np.maximum(lam1, 1e-4), 0.0, 1.0)
        valid_v = (aniso >= 0.45) & (dog >= 2.2) & (lam1 > 0.0)
        cand_v = np.where(
            valid_v,
            np.sqrt(np.maximum(0.0, dog * np.maximum(0.0, lam1))) * (aniso ** 1.15) * v_boost,
            0.0,
        )
        v_map = np.maximum(v_map, cand_v)
    v_map[~sm_v] = 0.0
    l1.soft_valley_l = v_map
    l1.soft_valley_computed = True
    return v_map


def _build_l1_features(
    crop_bgr: np.ndarray,
    mask_full: np.ndarray,
    canonical_flip: bool,
    is_translucent_glow: bool = False,
) -> _L1BaseFeatures:
    """Compute once per (mesh, alpha_threshold): resized channels, BlackHat map, Sobel gradient & dominant color."""
    ch, cw = crop_bgr.shape[:2]

    # ---- Pathway 2 resize first (used for instant constant-RGB early exit) ----
    scale_b = min(1.0, float(MAX_BLOCK_WORK_SIDE) / float(max(ch, cw)))
    bw = max(12, int(round(cw * scale_b)))
    bh = max(12, int(round(ch * scale_b)))
    inv_bx = float(cw) / float(bw)
    inv_by = float(ch) / float(bh)

    if scale_b < 0.999:
        bgr_b = cv2.resize(crop_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        mask_b = cv2.resize(mask_full.astype(np.float32), (bw, bh), interpolation=cv2.INTER_AREA) >= 0.5
    else:
        bgr_b = crop_bgr
        mask_b = mask_full

    scale_l = min(1.0, float(MAX_LINE_WORK_SIDE) / float(max(ch, cw)))
    lw = max(12, int(round(cw * scale_l)))
    lh = max(12, int(round(ch * scale_l)))
    inv_lx = float(cw) / float(lw)
    inv_ly = float(ch) / float(lh)

    # Constant / nearly-flat RGB sprite fast-path (< 2 ms vs ~500 ms Gaussian/BlackHat/KMeans pyramid)
    if np.any(mask_b):
        pix_b = bgr_b[mask_b]
        if (
            int(pix_b[:, 0].max()) - int(pix_b[:, 0].min()) <= 3
            and int(pix_b[:, 1].max()) - int(pix_b[:, 1].min()) <= 3
            and int(pix_b[:, 2].max()) - int(pix_b[:, 2].min()) <= 3
        ):
            return _empty_l1_features(
                cw=cw,
                ch=ch,
                canonical_flip=canonical_flip,
                lw=lw,
                lh=lh,
                inv_lx=inv_lx,
                inv_ly=inv_ly,
                bw=bw,
                bh=bh,
                inv_bx=inv_bx,
                inv_by=inv_by,
                is_translucent_glow=is_translucent_glow,
            )

    # ---- Pathway 1 base preparation ----
    if scale_l < 0.999:
        bgr_l = cv2.resize(crop_bgr, (lw, lh), interpolation=cv2.INTER_AREA)
        mask_l = cv2.resize(mask_full.astype(np.float32), (lw, lh), interpolation=cv2.INTER_AREA) >= 0.5
    else:
        bgr_l = crop_bgr
        mask_l = mask_full

    safe_mask_l: np.ndarray | None = None
    safe_area_l = 0
    dist_border_l: np.ndarray | None = None
    min_border_dist_l = 2.2
    bh_resp_l: np.ndarray | None = None
    l_raw_l: np.ndarray | None = None
    l_bg_l: np.ndarray | None = None

    if int(np.count_nonzero(mask_l)) >= 48:
        min_dim_l = min(lw, lh)
        target_erode_l = int(np.clip(round(0.008 * min_dim_l), 3, 7))
        sm_l, erode_used_l = _adaptive_erode(mask_l, target_erode_l, min_keep_ratio=0.45)
        sa_l = int(np.count_nonzero(sm_l))
        if sa_l >= 32:
            safe_mask_l = sm_l
            safe_area_l = sa_l
            min_border_dist_l = max(2.2, float(erode_used_l) * 0.75)
            mask_l_pad = np.pad(mask_l.astype(np.uint8), 1, mode="constant", constant_values=0)
            dist_border_l = cv2.distanceTransform(mask_l_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]

            l_raw_f = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            l_pad = _fill_exterior_smooth(l_raw_f, mask_l, ksize=17)
            radii = (2, 3, 5) if min_dim_l < 160 else (2, 4, 7)
            bh_maps = [
                cv2.morphologyEx(l_pad, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
                for r in radii
            ]
            bh_raw = np.maximum(bh_maps[0] * 1.15, np.maximum(bh_maps[1], 0.80 * bh_maps[2]))
            l_bg = cv2.GaussianBlur(l_pad, (0, 0), sigmaX=10.0)
            bright_boost = 1.0 + 0.45 * np.clip((l_bg - 165.0) / 85.0, 0.0, 1.0)
            bh_resp_l = bh_raw * bright_boost
            bh_resp_l[~sm_l] = 0.0
            l_raw_l = l_raw_f
            l_bg_l = l_bg

    # ---- Pathway 2 base preparation ----

    safe_mask_b: np.ndarray | None = None
    safe_area_b = 0
    l_f = a_f = b_f = c_f = grad_lab = de_dom = None
    l_dom = a_dom = b_dom = 0.0

    if int(np.count_nonzero(mask_b)) >= 48:
        min_dim_b = min(bw, bh)
        target_erode_b = int(np.clip(round(0.005 * min_dim_b), 2, 4))
        sm_b, _ = _adaptive_erode(mask_b, target_erode_b, min_keep_ratio=0.55)
        sa_b = int(np.count_nonzero(sm_b))
        if sa_b >= 40:
            safe_mask_b = sm_b
            safe_area_b = sa_b
            bgr_sm = cv2.bilateralFilter(bgr_b, d=5, sigmaColor=22.0, sigmaSpace=3.0)
            lab_u8 = cv2.cvtColor(bgr_sm, cv2.COLOR_BGR2LAB)
            l_f = lab_u8[:, :, 0].astype(np.float32) * (100.0 / 255.0)
            a_f = lab_u8[:, :, 1].astype(np.float32) - 128.0
            b_f = lab_u8[:, :, 2].astype(np.float32) - 128.0
            c_f = np.hypot(a_f, b_f)

            l_pad_b = _fill_exterior_smooth(l_f, sm_b, ksize=9)
            a_pad_b = _fill_exterior_smooth(a_f, sm_b, ksize=9)
            b_pad_b = _fill_exterior_smooth(b_f, sm_b, ksize=9)
            gx_l = cv2.Sobel(l_pad_b, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy_l = cv2.Sobel(l_pad_b, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            gx_a = cv2.Sobel(a_pad_b, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy_a = cv2.Sobel(a_pad_b, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            gx_b = cv2.Sobel(b_pad_b, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy_b = cv2.Sobel(b_pad_b, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            grad_lab = np.sqrt(gx_l * gx_l + gy_l * gy_l + gx_a * gx_a + gy_a * gy_a + gx_b * gx_b + gy_b * gy_b)
            grad_lab[~sm_b] = 0.0

            l_dom = float(np.median(l_f[sm_b]))
            a_dom = float(np.median(a_f[sm_b]))
            b_dom = float(np.median(b_f[sm_b]))
            d_l = l_f - l_dom
            d_a = a_f - a_dom
            d_b = b_f - b_dom
            de_dom = np.sqrt(d_l * d_l + (1.45 * d_a) ** 2 + (1.45 * d_b) ** 2)

    return _L1BaseFeatures(
        cw=cw,
        ch=ch,
        canonical_flip=canonical_flip,
        lw=lw,
        lh=lh,
        inv_lx=inv_lx,
        inv_ly=inv_ly,
        safe_mask_l=safe_mask_l,
        safe_area_l=safe_area_l,
        dist_border_l=dist_border_l,
        min_border_dist_l=min_border_dist_l,
        bh_resp_l=bh_resp_l,
        soft_valley_l=None,
        l_raw_l=l_raw_l,
        mask_l=mask_l if l_raw_l is not None else None,
        l_bg_l=l_bg_l,
        is_translucent_glow=is_translucent_glow,
        soft_valley_computed=False,
        bw=bw,
        bh=bh,
        inv_bx=inv_bx,
        inv_by=inv_by,
        safe_mask_b=safe_mask_b,
        safe_area_b=safe_area_b,
        l_f=l_f,
        a_f=a_f,
        b_f=b_f,
        c_f=c_f,
        grad_lab=grad_lab,
        l_dom=l_dom,
        a_dom=a_dom,
        b_dom=b_dom,
        de_dom=de_dom,
    )


def _get_or_compute_kmeans(l1: _L1BaseFeatures, n_clusters: int) -> np.ndarray | None:
    """Compute or return cached mirror-symmetric K-Means cluster label image on L1 tensors."""
    with _CACHE_LOCK:
        cached = l1.kmeans_labels.get(n_clusters)
    if cached is not None:
        return cached
    if l1.safe_mask_b is None or l1.l_f is None or l1.a_f is None or l1.b_f is None:
        return None
    safe_mask = l1.safe_mask_b
    safe_area = l1.safe_area_b
    if safe_area < 400:
        return None

    step = max(1, int(math.sqrt(safe_area / 3200.0)))
    grid_mask = np.zeros_like(safe_mask, dtype=bool)
    grid_mask[::step, ::step] = True
    sample_mask = safe_mask & grid_mask
    if int(np.count_nonzero(sample_mask)) < n_clusters * 4:
        sample_mask = safe_mask

    feats_sample = np.column_stack(
        [l1.l_f[sample_mask], l1.a_f[sample_mask] * 1.35, l1.b_f[sample_mask] * 1.35]
    ).astype(np.float32)
    order = np.lexsort((feats_sample[:, 2], feats_sample[:, 1], feats_sample[:, 0]))
    feats_sample = feats_sample[order]
    if len(feats_sample) < n_clusters * 4:
        return None

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 18, 0.5)
    _, _, centers = cv2.kmeans(
        feats_sample,
        n_clusters,
        None,
        criteria,
        attempts=2,
        flags=cv2.KMEANS_PP_CENTERS,
    )
    c_order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0]))
    centers = centers[c_order]

    valid_lab = np.column_stack(
        [l1.l_f[safe_mask], l1.a_f[safe_mask] * 1.35, l1.b_f[safe_mask] * 1.35]
    ).astype(np.float32)
    d2 = np.sum((valid_lab[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    nearest = np.argmin(d2, axis=1)

    label_img = np.full((l1.bh, l1.bw), -1, dtype=np.int32)
    label_img[safe_mask] = nearest

    with _CACHE_LOCK:
        l1.kmeans_labels[n_clusters] = label_img
    return label_img


def _extract_raw_l2_from_l1(l1: _L1BaseFeatures, strength: float) -> _L2RawFeatures:
    """Compute L2 un-simplified contours and bridged skeleton chains from L1 tensors."""
    raw_block_contours: list[tuple[np.ndarray, int]] = []
    raw_crease_chains: list[np.ndarray] = []

    # ---- Pathway 2 raw blocks ----
    if (
        l1.safe_mask_b is not None
        and l1.de_dom is not None
        and l1.grad_lab is not None
        and l1.l_f is not None
        and l1.a_f is not None
        and l1.b_f is not None
        and l1.c_f is not None
    ):
        safe_mask = l1.safe_mask_b
        safe_area = l1.safe_area_b
        occupied = np.zeros((l1.bh, l1.bw), dtype=np.uint8)

        # Sub-path 2A
        pat_thresh = 44.0 - 24.0 * (strength ** 0.72)
        pat_bin = ((l1.de_dom >= pat_thresh) & safe_mask).astype(np.uint8)
        pat_bin = cv2.morphologyEx(pat_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        pat_bin = cv2.morphologyEx(pat_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        min_pat_area = max(32, int(round(0.0010 * safe_area)))
        max_pat_area = int(0.68 * safe_area)
        n_p, p_lbl, p_stats, _ = cv2.connectedComponentsWithStats(pat_bin, connectivity=8)
        for idx in range(1, n_p):
            area = int(p_stats[idx, cv2.CC_STAT_AREA])
            if area < min_pat_area or area > max_pat_area:
                continue
            comp = p_lbl == idx
            if float(np.max(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3))) < 3.2:
                continue
            comp_l = float(np.mean(l1.l_f[comp]))
            comp_c = float(np.mean(l1.c_f[comp]))
            if _is_specular_glint(l1.l_dom, comp_l, comp_c, area, safe_area):
                continue
            contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                if len(cnt) < 8 or cv2.contourArea(cnt) < min_pat_area:
                    continue
                pts = cnt.reshape(-1, 2)
                if _sample_contour_edge_gradient(l1.grad_lab, pts) < 6.5:
                    continue
                raw_block_contours.append((pts.astype(np.float64), 5))
                cv2.fillPoly(occupied, [pts.astype(np.int32)], 1)

        # Sub-path 2B
        if strength >= 0.45 and safe_area >= 400:
            dom_de_min = max(10.0, 22.0 - 10.0 * strength)
            has_color_contrast = float(np.percentile(l1.de_dom[safe_mask], 98.5)) >= dom_de_min * 0.85
            n_clusters = 3 if strength < 0.72 else 4
            label_img = _get_or_compute_kmeans(l1, n_clusters) if has_color_contrast else None
            if label_img is not None:
                min_km_area = max(90, int(round(0.018 * safe_area)))
                max_km_area = int(0.65 * safe_area)
                block_de_thresh = max(12.0, 28.0 - 14.0 * strength)
                close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                inner_ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                outer_ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

                for k_id in range(n_clusters):
                    raw_k = (label_img == k_id).astype(np.uint8)
                    k_mask = cv2.morphologyEx(raw_k, cv2.MORPH_CLOSE, close_k)
                    k_mask = cv2.morphologyEx(k_mask, cv2.MORPH_OPEN, open_k) & safe_mask.astype(np.uint8)
                    n_c, c_lbl, c_stats, _ = cv2.connectedComponentsWithStats(k_mask, connectivity=8)
                    for idx in range(1, n_c):
                        area = int(c_stats[idx, cv2.CC_STAT_AREA])
                        if area < min_km_area or area > max_km_area:
                            continue
                        comp = c_lbl == idx
                        if float(np.max(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3))) < 3.2:
                            continue
                        if float(np.mean(occupied[comp] > 0)) > 0.45:
                            continue

                        comp_l = float(np.mean(l1.l_f[comp]))
                        comp_a = float(np.mean(l1.a_f[comp]))
                        comp_b = float(np.mean(l1.b_f[comp]))
                        comp_c = float(np.mean(l1.c_f[comp]))
                        if _is_specular_glint(l1.l_dom, comp_l, comp_c, area, safe_area):
                            continue

                        de_dom_comp = math.sqrt(
                            (comp_l - l1.l_dom) ** 2
                            + (1.35 * (comp_a - l1.a_dom)) ** 2
                            + (1.35 * (comp_b - l1.b_dom)) ** 2
                        )
                        if de_dom_comp < dom_de_min:
                            continue

                        dil_in = cv2.dilate(comp.astype(np.uint8), inner_ring_k, iterations=1) > 0
                        dil_out = cv2.dilate(comp.astype(np.uint8), outer_ring_k, iterations=1) > 0
                        nbr = dil_out & (~dil_in) & safe_mask
                        if not np.any(nbr):
                            continue
                        de_adj = math.sqrt(
                            (comp_l - float(np.mean(l1.l_f[nbr]))) ** 2
                            + (1.35 * (comp_a - float(np.mean(l1.a_f[nbr])))) ** 2
                            + (1.35 * (comp_b - float(np.mean(l1.b_f[nbr])))) ** 2
                        )
                        if de_adj < block_de_thresh:
                            continue

                        contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        for cnt in contours:
                            if len(cnt) < 10 or cv2.contourArea(cnt) < min_km_area:
                                continue
                            pts = cnt.reshape(-1, 2)
                            if _sample_contour_edge_gradient(l1.grad_lab, pts) < 5.5:
                                continue
                            raw_block_contours.append((pts.astype(np.float64), 6))

    # ---- Pathway 1 raw bridged creases ----
    if l1.bh_resp_l is not None and l1.dist_border_l is not None and l1.safe_area_l >= 32:
        line_thresh = 54.0 - 46.0 * (strength ** 0.85)
        if strength > 0.55:
            high_t = float(np.clip((strength - 0.55) / 0.45, 0.0, 1.0))
            line_thresh = max(5.2, line_thresh - 3.6 * high_t)
        binary = cv2.morphologyEx((l1.bh_resp_l >= line_thresh).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _n_comp, comp_lbl, comp_stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        min_comp_area = max(10, int(0.00022 * l1.safe_area_l))
        valid_lut = comp_stats[:, cv2.CC_STAT_AREA] >= min_comp_area
        valid_lut[0] = False
        keep_mask = valid_lut[comp_lbl]

        if np.any(keep_mask):
            min_dim_l = min(l1.lw, l1.lh)
            skel = _zhang_suen_thinning(keep_mask)
            stub_px = int(np.clip(round(0.015 * min_dim_l), 4, 14))
            skel = _prune_skeleton_stubs(skel, max_stub_px=stub_px)
            chains = _trace_skeleton_polylines(skel)
            gap_px = float(np.clip(0.028 * min_dim_l, 8.0, 22.0))
            chains = _bridge_aligned_polylines(chains, max_gap_px=gap_px, min_cos=0.50)

            for ch_pts in chains:
                if len(ch_pts) < 2:
                    continue
                xs_c = np.clip(np.round(ch_pts[:, 0]).astype(np.int32), 0, l1.lw - 1)
                ys_c = np.clip(np.round(ch_pts[:, 1]).astype(np.int32), 0, l1.lh - 1)
                if len(xs_c) == 0 or float(np.mean(l1.dist_border_l[ys_c, xs_c], dtype=np.float32)) < l1.min_border_dist_l:
                    continue
                raw_crease_chains.append(ch_pts)

        # High-range (60%-100%) soft-valley fold extractor (preserves 0%-55% cleanly; rejects round airbrush blobs)
        if strength > 0.55:
            soft_valley = _get_or_compute_soft_valley(l1)
        else:
            soft_valley = None
        if strength > 0.55 and soft_valley is not None:
            high_t = float(np.clip((strength - 0.55) / 0.45, 0.0, 1.0))
            valley_thresh = 14.2 - 7.8 * (high_t ** 0.85)
            v_bin = cv2.morphologyEx(
                (soft_valley >= valley_thresh).astype(np.uint8),
                cv2.MORPH_CLOSE,
                np.ones((5, 5), np.uint8),
            )
            n_v, v_lbl, v_stats, _ = cv2.connectedComponentsWithStats(v_bin, connectivity=8)
            min_v_area = max(36, int(0.00055 * l1.safe_area_l))
            max_v_area = int(0.28 * l1.safe_area_l)
            diag_l = math.hypot(l1.lw, l1.lh)
            min_dim_l = min(l1.lw, l1.lh)
            min_v_major = max(24.0, 0.055 * diag_l)
            keep_v = np.zeros_like(v_lbl, dtype=bool)
            for idx in range(1, n_v):
                area_v = int(v_stats[idx, cv2.CC_STAT_AREA])
                if area_v < min_v_area or area_v > max_v_area:
                    continue
                x0_v = int(v_stats[idx, cv2.CC_STAT_LEFT])
                y0_v = int(v_stats[idx, cv2.CC_STAT_TOP])
                bw_v = int(v_stats[idx, cv2.CC_STAT_WIDTH])
                bh_v = int(v_stats[idx, cv2.CC_STAT_HEIGHT])
                sub_v = v_lbl[y0_v : y0_v + bh_v, x0_v : x0_v + bw_v] == idx
                ys_v, xs_v = np.nonzero(sub_v)
                if len(xs_v) < 6:
                    continue
                pts_v = np.column_stack([xs_v, ys_v]).astype(np.float32)
                _c, (rw_v, rh_v), _ang = cv2.minAreaRect(pts_v)
                short_v = max(1.0, min(float(rw_v), float(rh_v)))
                long_v = max(float(rw_v), float(rh_v))
                if long_v < min_v_major or (long_v / short_v) < 2.6:
                    continue
                keep_v[y0_v : y0_v + bh_v, x0_v : x0_v + bw_v] |= sub_v

            if np.any(keep_v):
                skel_v = _zhang_suen_thinning(keep_v)
                stub_v = max(6, int(np.clip(round(0.018 * min_dim_l), 6, 16)))
                skel_v = _prune_skeleton_stubs(skel_v, max_stub_px=stub_v)
                v_chains = _trace_skeleton_polylines(skel_v)
                v_chains = _bridge_aligned_polylines(
                    v_chains,
                    max_gap_px=float(np.clip(0.032 * min_dim_l, 10.0, 26.0)),
                    min_cos=0.55,
                )
                existing_mask = np.zeros((l1.lh, l1.lw), dtype=np.uint8)
                for ex in raw_crease_chains:
                    if len(ex) >= 2:
                        cv2.polylines(
                            existing_mask,
                            [np.round(ex).astype(np.int32)],
                            isClosed=False,
                            color=1,
                            thickness=15,
                        )
                min_v_len = max(26.0, 0.052 * diag_l)
                min_v_border = max(l1.min_border_dist_l * 1.4, 0.022 * min_dim_l)
                for ch_pts in v_chains:
                    if len(ch_pts) < 2:
                        continue
                    arc_len = _polyline_length(ch_pts)
                    if arc_len < min_v_len:
                        continue
                    chord_len = float(np.linalg.norm(ch_pts[-1] - ch_pts[0]))
                    if (chord_len / max(1e-6, arc_len)) < 0.55:
                        continue
                    xs_c = np.clip(np.round(ch_pts[:, 0]).astype(np.int32), 0, l1.lw - 1)
                    ys_c = np.clip(np.round(ch_pts[:, 1]).astype(np.int32), 0, l1.lh - 1)
                    if float(np.mean(l1.dist_border_l[ys_c, xs_c], dtype=np.float32)) < min_v_border:
                        continue
                    if raw_crease_chains and float(np.mean(existing_mask[ys_c, xs_c] > 0)) >= 0.50:
                        continue
                    raw_crease_chains.append(ch_pts)

    return _L2RawFeatures(raw_block_contours_b=raw_block_contours, raw_crease_chains_l=raw_crease_chains)


def _extract_line_art_creases(
    crop_bgr: np.ndarray,
    mask_full: np.ndarray,
    strength: float,
    simplify: float,
) -> tuple[list[np.ndarray], float, float]:
    """Direct Pathway 1 wrapper (used by diagnostic/verification scripts)."""
    l1 = _build_l1_features(crop_bgr, mask_full, canonical_flip=False)
    l2 = _extract_raw_l2_from_l1(l1, strength)
    diag_l = math.hypot(l1.lw, l1.lh)
    min_chain_len = float(np.clip(diag_l * (0.042 + 0.024 * simplify), 20.0, 52.0))
    dp_tol = float(np.clip(diag_l * (0.005 + 0.010 * simplify), 1.8, 9.0))
    creases: list[np.ndarray] = []
    for ch_pts in l2.raw_crease_chains_l:
        if _polyline_length(ch_pts) < min_chain_len:
            continue
        simp = _dp_open(ch_pts, tol=dp_tol)
        if len(simp) >= 2 and _polyline_length(simp) >= min_chain_len * 0.85:
            creases.append(simp)
    return creases, l1.inv_lx, l1.inv_ly


def _extract_pattern_and_color_blocks(
    crop_bgr: np.ndarray,
    mask_full: np.ndarray,
    strength: float,
    simplify: float,
) -> tuple[list[np.ndarray], float, float]:
    """Direct Pathway 2 wrapper (used by diagnostic/verification scripts)."""
    l1 = _build_l1_features(crop_bgr, mask_full, canonical_flip=False)
    l2 = _extract_raw_l2_from_l1(l1, strength)
    diag_b = math.hypot(l1.bw, l1.bh)
    base_dp_tol = max(1.5, diag_b * (0.006 + 0.012 * simplify))
    target_max_v = max(6, int(round(16 - 7 * simplify)))
    loops: list[np.ndarray] = []
    for raw_cnt, min_v in l2.raw_block_contours_b:
        loop = _simplify_closed_loop_target(raw_cnt, base_tol=base_dp_tol, min_verts=min_v, max_verts=target_max_v)
        if len(loop) >= 4:
            loops.append(loop)
    return loops, l1.inv_bx, l1.inv_by


def extract_macro_texture_lines(
    rgba: np.ndarray,
    island: IslandEnvelope,
    params: MesherParams,
    excluded_feature_ids: set[str] | None = None,
) -> MacroTextureResult:
    """Extract clean macro color-block/pattern loops and unsmoothed fine line-art creases for *island*."""
    strength = float(params.texture_strength)
    if strength <= 0.01 or params.rgb_mode == "off":
        return MacroTextureResult(feature_lines=[], feature_ids=[])

    excluded = excluded_feature_ids or set()
    x0, y0, x1, y1 = island.bbox_full
    crop = rgba[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 16 or cw < 16:
        return MacroTextureResult(feature_lines=[], feature_ids=[])

    alpha_thr = int(params.alpha_threshold)
    rgba_fp = _rgba_fingerprint(rgba)
    l1_key = (rgba_fp, (int(x0), int(y0), int(x1), int(y1)), alpha_thr)
    l2_key = (l1_key, round(strength, 3))

    # Fast L2 hit (0 ms image processing) when dragging simplify/margin/spacing/density
    with _CACHE_LOCK:
        l1 = _L1_CACHE.get(l1_key)
        if l1 is not None:
            _L1_CACHE.move_to_end(l1_key)
        l2 = _L2_CACHE.get(l2_key)
        if l2 is not None:
            _L2_CACHE.move_to_end(l2_key)

    if l1 is None:
        full_h, full_w = rgba.shape[:2]
        wh, ww = island.island_mask_work.shape[:2]
        if (wh, ww) == (full_h, full_w):
            isl_mask_crop = island.island_mask_work[y0:y1, x0:x1]
            isl_zone = cv2.dilate(isl_mask_crop.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        else:
            rw = max(2, int(math.ceil(4.0 * ww / float(full_w))))
            dil_w = cv2.dilate(island.island_mask_work.astype(np.uint8), np.ones((2 * rw + 1, 2 * rw + 1), np.uint8))
            xi = np.clip(
                np.floor((np.arange(x0, x1, dtype=np.float64) + 0.5) * (ww / float(full_w))).astype(np.int32),
                0,
                ww - 1,
            )
            yi = np.clip(
                np.floor((np.arange(y0, y1, dtype=np.float64) + 0.5) * (wh / float(full_h))).astype(np.int32),
                0,
                wh - 1,
            )
            isl_mask_crop = island.island_mask_work[np.ix_(yi, xi)]
            isl_zone = dil_w[np.ix_(yi, xi)] > 0

        mask_full = (crop[:, :, 3] >= alpha_thr) & isl_zone
        if int(np.count_nonzero(mask_full)) < 48:
            mask_full = isl_mask_crop
        if not np.any(mask_full):
            return MacroTextureResult(feature_lines=[], feature_ids=[])

        crop_bgr = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_RGB2BGR)
        ys_mask, xs_mask = np.nonzero(mask_full)
        mid_x = 0.5 * float(cw - 1)
        geom_skew = float(np.mean(xs_mask)) - mid_x
        if abs(geom_skew) > 1e-3:
            canonical_flip = geom_skew > 0.0
        else:
            gray_vals = np.mean(crop_bgr[ys_mask, xs_mask].astype(np.float64), axis=1)
            color_skew = float(np.mean((xs_mask.astype(np.float64) - mid_x) * gray_vals))
            canonical_flip = color_skew > 1e-3

        if canonical_flip:
            crop_bgr = np.ascontiguousarray(crop_bgr[:, ::-1])
            mask_full = np.ascontiguousarray(mask_full[:, ::-1])

        a_vals = crop[:, :, 3][mask_full]
        is_translucent_glow = bool(len(a_vals) > 0 and float(np.percentile(a_vals, 90)) < 215.0)
        l1 = _build_l1_features(
            crop_bgr,
            mask_full,
            canonical_flip=canonical_flip,
            is_translucent_glow=is_translucent_glow,
        )
        with _CACHE_LOCK:
            _L1_CACHE[l1_key] = l1
            while len(_L1_CACHE) > _MAX_L1_ENTRIES:
                _L1_CACHE.popitem(last=False)

    if l2 is None:
        l2 = _extract_raw_l2_from_l1(l1, strength)
        with _CACHE_LOCK:
            _L2_CACHE[l2_key] = l2
            while len(_L2_CACHE) > _MAX_L2_ENTRIES:
                _L2_CACHE.popitem(last=False)

    # Fast simplification + coordinate mapping (< 3 ms on L2 cache hit)
    simplify = float(params.texture_simplify)
    diag_b = math.hypot(l1.bw, l1.bh)
    base_dp_tol = max(1.5, diag_b * (0.006 + 0.012 * simplify))
    target_max_v = max(6, int(round(16 - 7 * simplify)))

    hi_relax = 1.0 - 0.25 * max(0.0, (strength - 0.70) / 0.30)
    min_blk_area = 680.0 * hi_relax
    min_blk_perim = 84.0 * hi_relax
    min_crease_full_len = 42.0 * hi_relax

    is_small_compact = False
    if params.smart_auto_preset:
        char_ref = (
            float(params.character_ref_side_px)
            if float(params.character_ref_side_px) > 128.0
            else max(4096.0, float(max(cw, ch)) * 2.2)
        )
        part_side = float(max(cw, ch))
        rel_side = part_side / max(512.0, char_ref)
        if rel_side < 0.065:
            is_small_compact = float(island.aspect_ratio) < 2.15
            min_blk_area = max(min_blk_area, 1800.0, 0.24 * float(island.area_px))
            min_blk_perim = max(min_blk_perim, 140.0)
            min_crease_full_len = max(
                min_crease_full_len,
                (88.0 if is_small_compact else 75.0),
                (0.68 if is_small_compact else 0.58) * part_side,
            )
        else:
            min_blk_perim = max(min_blk_perim, 1.55 * float(island.eff_outline_spacing_px))
            min_crease_full_len = max(min_crease_full_len, 1.05 * float(island.eff_outline_spacing_px))

    full_loops: list[np.ndarray] = []
    for raw_cnt, min_v in l2.raw_block_contours_b:
        lp = _simplify_closed_loop_target(raw_cnt, base_tol=base_dp_tol, min_verts=min_v, max_verts=target_max_v)
        if len(lp) < 4:
            continue
        cx_pts = lp[:, 0] * l1.inv_bx
        cy_pts = lp[:, 1] * l1.inv_by
        if l1.canonical_flip:
            cx_pts = (cw - 1.0) - cx_pts
        loop_full = np.column_stack([cx_pts + x0, cy_pts + y0])
        dx_f = np.roll(loop_full[:, 0], -1) - loop_full[:, 0]
        dy_f = np.roll(loop_full[:, 1], -1) - loop_full[:, 1]
        blk_perim = float(np.sum(np.hypot(dx_f, dy_f)))
        blk_area = 0.5 * abs(float(np.sum(loop_full[:, 0] * np.roll(loop_full[:, 1], -1) - np.roll(loop_full[:, 0], -1) * loop_full[:, 1])))
        if blk_area < min_blk_area or blk_perim < min_blk_perim:
            continue
        full_loops.append(loop_full)

    diag_l = math.hypot(l1.lw, l1.lh)
    min_chain_len = float(np.clip(diag_l * (0.042 + 0.024 * simplify), 20.0, 52.0))
    dp_tol = float(np.clip(diag_l * (0.005 + 0.010 * simplify), 1.8, 9.0))

    full_creases: list[np.ndarray] = []
    for ch_pts in l2.raw_crease_chains_l:
        if _polyline_length(ch_pts) < min_chain_len:
            continue
        simp = _dp_open(ch_pts, tol=dp_tol)
        if len(simp) < 2 or _polyline_length(simp) < min_chain_len * 0.85:
            continue
        cx_pts = simp[:, 0] * l1.inv_lx
        cy_pts = simp[:, 1] * l1.inv_ly
        if l1.canonical_flip:
            cx_pts = (cw - 1.0) - cx_pts
        cr_full = np.column_stack([cx_pts + x0, cy_pts + y0])
        if _polyline_length(cr_full) < min_crease_full_len:
            continue
        if is_small_compact and l1.dist_border_l is not None and l1.bh_resp_l is not None:
            xs_s = np.clip(np.round(simp[:, 0]).astype(np.int32), 0, l1.lw - 1)
            ys_s = np.clip(np.round(simp[:, 1]).astype(np.int32), 0, l1.lh - 1)
            max_depth_full = float(np.max(l1.dist_border_l[ys_s, xs_s])) * 0.5 * (l1.inv_lx + l1.inv_ly)
            mean_bh = float(np.mean(l1.bh_resp_l[ys_s, xs_s]))
            if max_depth_full < max(12.0, 0.32 * float(island.eff_outline_spacing_px)) or mean_bh < 26.0:
                continue
        full_creases.append(cr_full)

    # Deduplicate creases overlapping already-extracted pattern/color-block loop boundaries
    filtered_creases: list[np.ndarray] = []
    if full_loops and full_creases:
        ds = min(1.0, float(MAX_BLOCK_WORK_SIDE) / float(max(ch, cw)))
        mw = max(12, int(round(cw * ds)))
        mh = max(12, int(round(ch * ds)))
        sx_m = mw / float(cw)
        sy_m = mh / float(ch)
        loop_mask = np.zeros((mh, mw), dtype=np.uint8)
        for lp in full_loops:
            pts_m = np.round(np.column_stack([(lp[:-1, 0] - x0) * sx_m, (lp[:-1, 1] - y0) * sy_m])).astype(np.int32)
            cv2.polylines(loop_mask, [pts_m], isClosed=True, color=1, thickness=7)
        for cr in full_creases:
            if len(cr) == 0:
                continue
            xs_m = np.clip(np.round((cr[:, 0] - x0) * sx_m).astype(np.int32), 0, mw - 1)
            ys_m = np.clip(np.round((cr[:, 1] - y0) * sy_m).astype(np.int32), 0, mh - 1)
            if len(xs_m) == 0 or float(np.mean(loop_mask[ys_m, xs_m] > 0)) < 0.65:
                filtered_creases.append(cr)
    else:
        filtered_creases = full_creases

    feature_lines: list[np.ndarray] = []
    feature_ids: list[str] = []
    blk_cnt = 0
    cr_cnt = 0

    for kind, lines in (("blk", full_loops), ("cr", filtered_creases)):
        for full_pts in lines:
            fid = _make_feature_id(kind, full_pts)
            if fid in excluded:
                continue
            feature_lines.append(full_pts)
            feature_ids.append(fid)
            if kind == "blk":
                blk_cnt += 1
            else:
                cr_cnt += 1

    return MacroTextureResult(
        feature_lines=feature_lines,
        feature_ids=feature_ids,
        color_block_count=blk_cnt,
        crease_line_count=cr_cnt,
    )
