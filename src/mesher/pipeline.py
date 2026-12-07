"""End-to-end meshing pipeline: per-island shell + macro bone-lines + minimal_core + strand fallback."""

from __future__ import annotations

import io
import math
import time
from typing import Sequence

import numpy as np
from PIL import Image

from cmo3_io import ArtMeshInfo, Cmo3Document, extract_png_bytes

from .alpha_envelope import (
    EnvelopeResult,
    IslandEnvelope,
    _build_micro_island_polygon,
    extract_alpha_envelope,
    extract_island_envelopes,
)
from .cdt_mesher import generate_cdt_mesh
from .concentric_mesher import generate_concentric_mesh
from .macro_texture import extract_macro_texture_lines
from .mesh_contract import evaluate_mesh_metrics
from .minimal_core import (
    generate_cdt_island,
    generate_minimal_core_island,
    generate_supported_cdt_island,
    generate_uniform_fill_island,
)
from .params import MesherParams, normalize_guide_lines
from .pslg_noding import build_pslg
from .quad_mesher import generate_quad_mesh
from .rgb_features import RgbFeatureResult, extract_rgb_features
from .strand_mesher import generate_strand_for_island, generate_strand_mesh
from .types import MeshContractError, MeshDebugOverlays, MeshMetrics, MeshResult


def compute_document_character_scale_px(doc: Cmo3Document) -> float:
    """Estimate full-character bounding-box max side in raster pixels from visible meshes."""
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    scales: list[float] = []
    fallback_max = 0.0

    for m in doc.art_meshes:
        if m.uv_frame is not None:
            fallback_max = max(fallback_max, float(max(m.uv_frame.image_width, m.uv_frame.image_height)))
        is_vis = doc.get_effective_visibility(m) if hasattr(doc, "get_effective_visibility") else bool(m.is_visible)
        if not is_vis or len(m.positions) < 3 or m.uv_frame is None:
            continue
        for px, py in m.positions:
            fx = float(px)
            fy = float(py)
            if fx < min_x:
                min_x = fx
            if fx > max_x:
                max_x = fx
            if fy < min_y:
                min_y = fy
            if fy > max_y:
                max_y = fy
        mat = m.uv_frame.canvas_to_raster_px
        sx = math.hypot(float(mat.m00), float(mat.m10))
        sy = math.hypot(float(mat.m01), float(mat.m11))
        s = 0.5 * (sx + sy)
        if 1e-3 < s < 1e4:
            scales.append(s)

    if max_x > min_x and max_y > min_y and scales:
        scales.sort()
        med_s = scales[len(scales) // 2]
        return max(fallback_max, max(max_x - min_x, max_y - min_y) * med_s)
    return fallback_max


def _build_overlays(
    envelope: EnvelopeResult,
    rgb_res: RgbFeatureResult | None,
    guides: list[list[tuple[float, float]]],
    feature_lines: list[np.ndarray] | None = None,
    feature_ids: list[str] | None = None,
) -> MeshDebugOverlays:
    f_lines = list(feature_lines) if feature_lines is not None else (list(rgb_res.feature_lines) if rgb_res else [])
    f_ids = list(feature_ids) if feature_ids is not None else [f"f_{i}" for i in range(len(f_lines))]
    return MeshDebugOverlays(
        outer_contours=list(envelope.outer_contours),
        outer_rim_contours=list(envelope.outer_rim_contours),
        hole_contours=list(envelope.hole_contours),
        inner_contours=list(envelope.inner_contours),
        rgb_gradient_map=rgb_res.gradient_map if rgb_res is not None else None,
        rgb_feature_lines=f_lines,
        rgb_feature_ids=f_ids,
        guide_lines=[np.array(g, dtype=np.float64) for g in guides if len(g) >= 2],
    )


def _filter_guides_for_island(
    island: IslandEnvelope,
    guides: list[list[tuple[float, float]]],
    margin_pad: float,
) -> list[list[tuple[float, float]]]:
    x0, y0, x1, y1 = island.bbox_full
    pad = max(12.0, margin_pad + 12.0)
    out: list[list[tuple[float, float]]] = []
    for poly in guides:
        if len(poly) < 2:
            continue
        arr = np.asarray(poly, dtype=np.float64)
        if np.any(
            (arr[:, 0] >= x0 - pad)
            & (arr[:, 0] <= x1 + pad)
            & (arr[:, 1] >= y0 - pad)
            & (arr[:, 1] <= y1 + pad)
        ):
            out.append(poly)
    return out


def _merge_island_meshes(
    parts: list[tuple[list[tuple[float, float]], list[tuple[int, int, int]]]],
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    all_pts: list[tuple[float, float]] = []
    all_tris: list[tuple[int, int, int]] = []
    for pts, tris in parts:
        off = len(all_pts)
        all_pts.extend(pts)
        for a, b, c in tris:
            all_tris.append((a + off, b + off, c + off))
    return all_pts, all_tris


def _run_unified_per_island(
    rgba: np.ndarray,
    params: MesherParams,
    guides: list[list[tuple[float, float]]],
    excluded_ids: set[str],
    t0: float,
) -> MeshResult:
    """Run streamlined per-island shell + macro bone-line / minimal_core / uniform_fill / strand."""
    islands, combined_env = extract_island_envelopes(rgba[:, :, 3], params)

    def _run_pass(
        cur_islands: list[IslandEnvelope],
        cur_params: MesherParams,
        force_minimal: bool = False,
        collect_features: bool = True,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[int, int, int]],
        list[np.ndarray],
        list[str],
        EnvelopeResult | None,
    ]:
        parts: list[tuple[list[tuple[float, float]], list[tuple[int, int, int]]]] = []
        feat_lines: list[np.ndarray] = []
        feat_ids: list[str] = []
        env_override: EnvelopeResult | None = None

        def _build_untextured_core(isl_in: IslandEnvelope, g_in: list[list[tuple[float, float]]]) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
            nonlocal env_override
            target_isl = isl_in
            core_params = cur_params
            if cur_params.smart_auto_preset:
                char_ref = (
                    float(cur_params.character_ref_side_px)
                    if float(cur_params.character_ref_side_px) > 128.0
                    else max(4096.0, float(max(rgba.shape[0], rgba.shape[1])) * 2.2)
                )
                is_large_untextured = (isl_in.area_px >= 60000.0) or (
                    isl_in.bbox_max_side >= max(420.0, 0.08 * char_ref)
                )
                if is_large_untextured:
                    core_params = cur_params.with_overrides(
                        outline_spacing_px=min(160.0, cur_params.outline_spacing_px * 1.92),
                        interior_density=max(0.80, min(cur_params.interior_density, 0.86)),
                    )
                    if len(cur_islands) == 1:
                        u_islands, u_env = extract_island_envelopes(rgba[:, :, 3], core_params)
                        if len(u_islands) == 1:
                            target_isl = u_islands[0]
                            env_override = u_env
                    else:
                        import cv2

                        h_r, w_r = rgba.shape[:2]
                        sub_alpha = np.zeros((h_r, w_r), dtype=np.uint8)
                        bx0, by0, bx1, by1 = isl_in.bbox_full
                        pad_c = int(math.ceil(max(12.0, cur_params.outer_margin_px + 10.0)))
                        cx0 = max(0, bx0 - pad_c)
                        cy0 = max(0, by0 - pad_c)
                        cx1 = min(w_r, bx1 + pad_c)
                        cy1 = min(h_r, by1 + pad_c)
                        m_up = cv2.resize(
                            isl_in.island_mask_work.astype(np.uint8),
                            (w_r, h_r),
                            interpolation=cv2.INTER_NEAREST,
                        )
                        m_up = cv2.dilate(m_up, np.ones((7, 7), np.uint8)) > 0
                        sub_alpha[cy0:cy1, cx0:cx1] = np.where(
                            m_up[cy0:cy1, cx0:cx1],
                            rgba[cy0:cy1, cx0:cx1, 3],
                            0,
                        )
                        u_islands, _ = extract_island_envelopes(sub_alpha, core_params)
                        if u_islands:
                            target_isl = max(u_islands, key=lambda u: u.area_px)
            return generate_minimal_core_island(target_isl, core_params, guide_lines=g_in)

        for isl in cur_islands:
            isl_guides = _filter_guides_for_island(isl, guides, cur_params.outer_margin_px)
            if force_minimal:
                pts, tris = generate_minimal_core_island(isl, cur_params, guide_lines=isl_guides)
            elif cur_params.strand_rungs or cur_params.topology_mode == "strand":
                pts, tris = generate_strand_for_island(isl, cur_params, guide_lines=isl_guides)
            elif cur_params.interior_mode == "minimal_core":
                pts, tris = generate_minimal_core_island(isl, cur_params, guide_lines=isl_guides)
            elif cur_params.interior_mode == "uniform_fill":
                pts, tris = generate_uniform_fill_island(isl, cur_params, guide_lines=isl_guides)
            else:
                # auto_texture: extract clean macro bone lines, or gracefully fallback to minimal_core
                macro = extract_macro_texture_lines(
                    rgba=rgba,
                    island=isl,
                    params=cur_params,
                    excluded_feature_ids=excluded_ids,
                )
                if macro.feature_lines or isl_guides:
                    from .contour_smooth import stitch_shell_and_core_mesh
                    from .minimal_core import _island_slenderness
                    from .planar_bridge import _point_in_poly_dist, generate_bridged_strip_interior

                    kept_idx: list[int] = []
                    c_pts, c_tris, proc_feats, _proc_guides = generate_bridged_strip_interior(
                        island=isl,
                        feature_lines=macro.feature_lines,
                        guide_lines=isl_guides,
                        params=cur_params,
                        include_auto_features=True,
                        kept_indices_out=kept_idx,
                    )

                    need_core_fallback = False
                    if not isl_guides:
                        if not proc_feats:
                            need_core_fallback = True
                        else:
                            r_max_full = float(np.max(np.maximum(0.0, -isl.sdf_raw))) / isl.work_scale
                            slender = _island_slenderness(isl, r_max_full)
                            if (
                                slender < 2.15
                                and not isl.hole_contours
                                and r_max_full >= max(12.0, 0.35 * isl.eff_outline_spacing_px)
                            ):
                                belly_thr = max(3.5, 0.22 * r_max_full)
                                pt_clears = [_point_in_poly_dist(pt, isl.core_contour) for pt in c_pts]
                                deep_belly_cnt = sum(1 for d_c in pt_clears if d_c >= belly_thr)
                                max_cross_chord = 0.0
                                chord_min = 1.35 * isl.eff_outline_spacing_px
                                for ta, tb, tc in c_tris:
                                    for u, v in ((ta, tb), (tb, tc), (tc, ta)):
                                        if pt_clears[u] <= 2.0 and pt_clears[v] <= 2.0:
                                            el = math.hypot(c_pts[u][0] - c_pts[v][0], c_pts[u][1] - c_pts[v][1])
                                            if el > chord_min and el > max_cross_chord:
                                                max_cross_chord = el
                                if deep_belly_cnt == 0 or (
                                    deep_belly_cnt <= 1 and max_cross_chord >= 1.42 * r_max_full
                                ):
                                    need_core_fallback = True

                    if need_core_fallback:
                        pts, tris = _build_untextured_core(isl, isl_guides)
                    else:
                        if isl.inner_ring is not None and isl.shell_tris:
                            pts, tris = stitch_shell_and_core_mesh(
                                isl.outer_contour,
                                isl.inner_ring,
                                c_pts,
                                c_tris,
                                shell_tris=isl.shell_tris,
                                extra_inner_rings=isl.extra_inner_rings,
                            )
                        else:
                            pts, tris = c_pts, c_tris

                        if collect_features and proc_feats:
                            if len(kept_idx) == len(proc_feats):
                                feat_lines.extend(proc_feats)
                                feat_ids.extend(macro.feature_ids[i] for i in kept_idx)
                            elif len(proc_feats) == len(macro.feature_ids):
                                feat_lines.extend(proc_feats)
                                feat_ids.extend(macro.feature_ids)
                            else:
                                feat_lines.extend(macro.feature_lines)
                                feat_ids.extend(macro.feature_ids)
                else:
                    pts, tris = _build_untextured_core(isl, isl_guides)
            if pts and tris:
                parts.append((pts, tris))

        m_pts, m_tris = _merge_island_meshes(parts)
        return m_pts, m_tris, feat_lines, feat_ids, env_override

    pts, tris, feat_lines, feat_ids, env_override = _run_pass(islands, params)
    if env_override is not None:
        combined_env = env_override
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = evaluate_mesh_metrics(
        points=pts,
        triangles=tris,
        rgba=rgba,
        params=params,
        elapsed_ms=elapsed_ms,
        fallback_stage="none",
        outer_rim_active=(params.outer_margin_px >= 2.0),
        auto_feature_line_count=len(feat_lines),
    )

    # Enforce optional vertex_budget if requested in Advanced Settings
    if (
        metrics.passed_contract
        and params.vertex_budget > 0
        and metrics.vertex_count > int(params.vertex_budget * 1.12)
    ):
        cur_p = params
        for _b_it in range(3):
            scale = math.sqrt(metrics.vertex_count / float(params.vertex_budget)) * 1.12
            cur_p = cur_p.with_overrides(
                outline_spacing_px=min(160.0, max(cur_p.outline_spacing_px * scale, cur_p.outline_spacing_px + 4.0)),
                interior_density=max(0.25, cur_p.interior_density / scale),
                inner_margin_px=0.0 if _b_it >= 1 else cur_p.inner_margin_px,
            )
            b_islands, b_env = extract_island_envelopes(rgba[:, :, 3], cur_p)
            b_pts, b_tris, b_fl, b_fi, _ = _run_pass(b_islands, cur_p)
            b_met = evaluate_mesh_metrics(
                points=b_pts,
                triangles=b_tris,
                rgba=rgba,
                params=cur_p,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_stage="budget_relaxed",
                outer_rim_active=(cur_p.outer_margin_px >= 2.0),
                auto_feature_line_count=len(b_fl),
            )
            if b_met.passed_contract:
                pts, tris, metrics = b_pts, b_tris, b_met
                combined_env, feat_lines, feat_ids = b_env, b_fl, b_fi
                if metrics.vertex_count <= int(params.vertex_budget * 1.12):
                    break

    # Safety fallback 1: gently expand smooth outer margin when valid geometry only clipped soft fringes
    if not metrics.passed_contract and metrics.is_geometrically_valid:
        exp_margin = min(48.0, max(float(params.outer_margin_px) + 6.0, float(params.outer_margin_px) * 1.8))
        if exp_margin > float(params.outer_margin_px) + 0.5:
            exp_params = params.with_overrides(outer_margin_px=exp_margin)
            exp_islands, exp_env = extract_island_envelopes(rgba[:, :, 3], exp_params)
            exp_pts, exp_tris, exp_fl, exp_fi, _ = _run_pass(exp_islands, exp_params)
            exp_met = evaluate_mesh_metrics(
                points=exp_pts,
                triangles=exp_tris,
                rgba=rgba,
                params=exp_params,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_stage="expanded_margin_fallback",
                outer_rim_active=(exp_params.outer_margin_px >= 2.0),
                auto_feature_line_count=len(exp_fl),
            )
            if exp_met.passed_contract or (
                exp_met.is_geometrically_valid
                and exp_met.soft_alpha_coverage_ratio > metrics.soft_alpha_coverage_ratio + 0.003
                and exp_met.alpha_coverage_ratio >= metrics.alpha_coverage_ratio - 0.002
                and exp_met.vertex_count >= 8
            ):
                pts, tris, metrics = exp_pts, exp_tris, exp_met
                combined_env, feat_lines, feat_ids = exp_env, exp_fl, exp_fi

    # Safety fallback 2: expanded-margin minimal core (never degrades silhouette into tiny convex polygon)
    if not metrics.passed_contract:
        fb_margin = (
            min(48.0, max(float(params.outer_margin_px) + 6.0, float(params.outer_margin_px) * 1.8))
            if metrics.is_geometrically_valid
            else float(params.outer_margin_px)
        )
        fb_params = params.with_overrides(
            outer_margin_px=fb_margin,
            inner_margin_px=0.0,
            strand_rungs=False,
            min_angle_deg=0.0,
        )
        fb_islands, fb_env = extract_island_envelopes(rgba[:, :, 3], fb_params)
        fb_pts, fb_tris, _, _, _ = _run_pass(fb_islands, fb_params, force_minimal=True, collect_features=False)
        fb_met = evaluate_mesh_metrics(
            points=fb_pts,
            triangles=fb_tris,
            rgba=rgba,
            params=fb_params,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            fallback_stage="minimal_core_fallback",
            outer_rim_active=(fb_params.outer_margin_px >= 2.0),
            auto_feature_line_count=0,
        )
        better_cov = (
            fb_met.is_geometrically_valid
            and fb_met.soft_alpha_coverage_ratio > metrics.soft_alpha_coverage_ratio + 0.005
            and fb_met.alpha_coverage_ratio >= metrics.alpha_coverage_ratio - 0.002
        )
        if fb_met.passed_contract or (not metrics.is_geometrically_valid and fb_met.is_geometrically_valid) or better_cov:
            pts, tris, metrics = fb_pts, fb_tris, fb_met
            combined_env = fb_env
            feat_lines, feat_ids = [], []

    # Micro-sprite convex-hull safeguard strictly limited to tiny sprites (<=48px, never on large strands)
    h_a, w_a = rgba.shape[:2]
    is_ultra_tiny = max(h_a, w_a) <= 48 and int(np.count_nonzero(rgba[:, :, 3] >= params.alpha_threshold)) <= 400
    if not metrics.passed_contract and (is_ultra_tiny or not metrics.is_geometrically_valid):
        from .planar_bridge import _triangulate_raw

        ch_parts: list[tuple[list[tuple[float, float]], list[tuple[int, int, int]]]] = []
        ch_outers: list[np.ndarray] = []
        m_pad = max(1.5, float(params.outer_margin_px), float(params.min_boundary_margin_px) + 0.5)
        for isl in islands:
            x0_b, y0_b, x1_b, y1_b = isl.bbox_full
            wx0 = max(0, int(math.floor(x0_b * isl.work_scale)))
            wy0 = max(0, int(math.floor(y0_b * isl.work_scale)))
            wx1 = min(isl.mask_work_shape[1], max(wx0 + 1, int(math.ceil(x1_b * isl.work_scale))))
            wy1 = min(isl.mask_work_shape[0], max(wy0 + 1, int(math.ceil(y1_b * isl.work_scale))))
            sub_m = isl.island_mask_window(wy0, wy1, wx0, wx1)
            if not np.any(sub_m):
                continue
            hull_poly = _build_micro_island_polygon(
                sub_m,
                crop_x0=wx0,
                crop_y0=wy0,
                inv_scale=1.0 / isl.work_scale,
                margin_full=m_pad,
                max_verts=8,
            )
            hull_poly[:, 0] = np.clip(hull_poly[:, 0], -m_pad, float(w_a) + m_pad)
            hull_poly[:, 1] = np.clip(hull_poly[:, 1], -m_pad, float(h_a) + m_pad)
            n_h = len(hull_poly)
            if n_h >= 3:
                segs = np.column_stack([np.arange(n_h, dtype=np.int32), (np.arange(n_h, dtype=np.int32) + 1) % n_h])
                c_pts, c_tris = _triangulate_raw(hull_poly, segs)
                ch_parts.append((c_pts, c_tris))
                ch_outers.append(hull_poly)
        if ch_parts:
            c_m_pts, c_m_tris = _merge_island_meshes(ch_parts)
            c_met = evaluate_mesh_metrics(
                points=c_m_pts,
                triangles=c_m_tris,
                rgba=rgba,
                params=params,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_stage="convex_hull_fallback",
                outer_rim_active=(params.outer_margin_px >= 2.0),
                auto_feature_line_count=0,
            )
            if c_met.passed_contract or (not metrics.is_geometrically_valid and c_met.is_geometrically_valid):
                pts, tris, metrics = c_m_pts, c_m_tris, c_met
                combined_env = EnvelopeResult(
                    outer_contours=ch_outers,
                    primary_contours=ch_outers,
                    outer_rim_contours=[],
                    hole_contours=[],
                    hole_points=[],
                    inner_contours=[],
                    sdf_raw=combined_env.sdf_raw,
                    envelope_mask_padded=combined_env.envelope_mask_padded,
                    active_mask_padded=combined_env.active_mask_padded,
                    pad=combined_env.pad,
                    work_scale=combined_env.work_scale,
                    bbox_max_side=combined_env.bbox_max_side,
                    eff_outline_spacing_px=combined_env.eff_outline_spacing_px,
                    eff_interior_spacing_px=combined_env.eff_interior_spacing_px,
                    outer_rim_active=False,
                )
                feat_lines, feat_ids = [], []

    overlays = _build_overlays(
        envelope=combined_env,
        rgb_res=None,
        guides=guides,
        feature_lines=feat_lines,
        feature_ids=feat_ids,
    )
    return MeshResult(
        points=pts,
        triangles=tris,
        metrics=metrics,
        params=params,
        overlays=overlays,
    )


def _run_topology_stage(
    rgba: np.ndarray,
    envelope: EnvelopeResult,
    rgb_res: RgbFeatureResult,
    guides: list[list[tuple[float, float]]],
    params: MesherParams,
    include_auto_features: bool,
    t0: float,
    fallback_stage: str,
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]], MeshMetrics]:
    if params.topology_mode == "quad":
        pts, tris = generate_quad_mesh(envelope, params)
    elif params.topology_mode == "strand":
        pts, tris = generate_strand_mesh(envelope, params)
    elif params.topology_mode == "concentric":
        pts, tris = generate_concentric_mesh(envelope, params, guide_lines=guides)
    else:
        pslg = build_pslg(
            envelope=envelope,
            feature_lines=rgb_res.feature_lines,
            guide_lines=guides,
            params=params,
            include_auto_features=include_auto_features,
        )
        pts, tris = generate_cdt_mesh(envelope, pslg, rgb_res, params)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n_feat = len(rgb_res.feature_lines) if include_auto_features else 0
    metrics = evaluate_mesh_metrics(
        points=pts,
        triangles=tris,
        rgba=rgba,
        params=params,
        elapsed_ms=elapsed_ms,
        fallback_stage=fallback_stage,
        outer_rim_active=envelope.outer_rim_active,
        auto_feature_line_count=n_feat,
    )
    return pts, tris, metrics


def generate_mesh(
    rgba: np.ndarray,
    params: MesherParams | None = None,
    guide_lines: Sequence[Sequence[tuple[float, float]]] | None = None,
    raise_on_failure: bool = True,
    excluded_feature_ids: Sequence[str] | None = None,
) -> MeshResult:
    """Run envelope + macro bone-line / minimal_core / strand meshing and contract audit."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA image, got shape {rgba.shape}")

    t0 = time.perf_counter()
    active_params = (params or MesherParams()).with_overrides()
    guides = (
        normalize_guide_lines(guide_lines)
        if guide_lines is not None
        else list(active_params.guide_lines)
    )
    active_params.guide_lines = guides
    excluded_set = set(excluded_feature_ids or ())

    # Route streamlined GUI / default CDT-hybrid / strand_rungs through unified per-island pipeline
    use_legacy_m2 = (
        active_params.topology_mode in ("concentric", "quad")
        or (
            active_params.topology_mode == "cdt"
            and not active_params.strand_rungs
            and (
                active_params.rgb_mode in ("off", "density_weight", "edge_snap")
                or active_params.interior_refinement > 0.01
            )
        )
    )

    if not use_legacy_m2:
        res = _run_unified_per_island(
            rgba=rgba,
            params=active_params,
            guides=guides,
            excluded_ids=excluded_set,
            t0=t0,
        )
        if not res.metrics.passed_contract and raise_on_failure:
            raise MeshContractError(
                "Mesh generation failed contract checks: " + "; ".join(res.metrics.contract_failures)
            )
        return res

    # Legacy M2 route (keeps all M2 concentric / quad / density_weight / edge_snap / rgb=off contracts exact)
    envelope = extract_alpha_envelope(rgba[:, :, 3], active_params)
    rgb_res = extract_rgb_features(rgba, active_params, bbox_max_side=envelope.bbox_max_side)
    overlays = _build_overlays(envelope, rgb_res, guides)

    last_pts: list[tuple[float, float]] = []
    last_tris: list[tuple[int, int, int]] = []
    last_metrics: MeshMetrics | None = None

    stages: list[tuple[str, MesherParams, bool]] = [("none", active_params, True)]
    if active_params.topology_mode == "cdt":
        relaxed_p = active_params.with_overrides(
            feature_simplify_tol_px=min(12.0, active_params.feature_simplify_tol_px * 1.8),
            min_angle_deg=0.0,
        )
        stages.append(("relaxed_features", relaxed_p, True))
        outline_p = active_params.with_overrides(
            rgb_mode="off",
            min_angle_deg=0.0,
        )
        stages.append(("outline_only", outline_p, False))
    elif active_params.topology_mode in ("concentric",):
        cdt_fallback = active_params.with_overrides(
            topology_mode="cdt",
            rgb_mode="off",
            interior_refinement=0.0,
            min_angle_deg=0.0,
        )
        stages.append((f"{active_params.topology_mode}_to_cdt_fallback", cdt_fallback, False))

    for stage_name, st_params, use_auto_feat in stages:
        try:
            pts, tris, metrics = _run_topology_stage(
                rgba=rgba,
                envelope=envelope,
                rgb_res=rgb_res,
                guides=guides,
                params=st_params,
                include_auto_features=use_auto_feat,
                t0=t0,
                fallback_stage=stage_name,
            )
            last_pts, last_tris, last_metrics = pts, tris, metrics
            if (
                metrics.passed_contract
                and st_params.topology_mode == "cdt"
                and st_params.vertex_budget > 0
                and metrics.vertex_count > int(st_params.vertex_budget * 1.12)
            ):
                cur_p = st_params
                for _b_it in range(3):
                    scale = math.sqrt(metrics.vertex_count / float(st_params.vertex_budget)) * 1.12
                    cur_p = cur_p.with_overrides(
                        outline_spacing_px=min(160.0, max(cur_p.outline_spacing_px * scale, cur_p.outline_spacing_px + 3.0)),
                        interior_spacing_px=min(200.0, max(cur_p.interior_spacing_px * scale, cur_p.interior_spacing_px + 4.0)),
                        inner_margin_px=0.0 if _b_it >= 1 else cur_p.inner_margin_px,
                    )
                    b_env = extract_alpha_envelope(rgba[:, :, 3], cur_p)
                    b_pts, b_tris, b_met = _run_topology_stage(
                        rgba=rgba,
                        envelope=b_env,
                        rgb_res=rgb_res,
                        guides=guides,
                        params=cur_p,
                        include_auto_features=use_auto_feat,
                        t0=t0,
                        fallback_stage=stage_name,
                    )
                    if b_met.passed_contract:
                        pts, tris, metrics = b_pts, b_tris, b_met
                        envelope = b_env
                        if metrics.vertex_count <= int(st_params.vertex_budget * 1.12):
                            break
            if metrics.passed_contract:
                return MeshResult(
                    points=pts,
                    triangles=tris,
                    metrics=metrics,
                    params=active_params,
                    overlays=_build_overlays(envelope, rgb_res, guides),
                )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            last_metrics = MeshMetrics(
                vertex_count=0,
                triangle_count=0,
                min_angle_deg=0.0,
                p5_angle_deg=0.0,
                max_aspect_ratio=float("inf"),
                alpha_coverage_ratio=0.0,
                soft_alpha_coverage_ratio=0.0,
                overlap_ratio=0.0,
                flipped_triangle_count=0,
                elapsed_ms=elapsed_ms,
                outer_rim_active=envelope.outer_rim_active,
                fallback_stage=stage_name,
                passed_contract=False,
                contract_failures=[f"{type(exc).__name__}: {exc}"],
            )

    assert last_metrics is not None
    if raise_on_failure:
        raise MeshContractError(
            "Mesh generation failed contract checks: " + "; ".join(last_metrics.contract_failures)
        )

    return MeshResult(
        points=last_pts,
        triangles=last_tris,
        metrics=last_metrics,
        params=active_params,
        overlays=overlays,
    )


def decode_art_mesh_rgba(doc: Cmo3Document, mesh_info: ArtMeshInfo) -> np.ndarray:
    """Decode the embedded Raster PNG for *mesh_info* using ``src/cmo3_io``."""
    if mesh_info.uv_frame is None:
        raise ValueError(f"ArtMesh {mesh_info.name!r} has no resolved UvFrameInfo")
    raw = extract_png_bytes(doc.archive, mesh_info.uv_frame.image_path)
    if raw is None:
        raise FileNotFoundError(
            f"Missing image resource {mesh_info.uv_frame.image_path!r} in archive"
        )
    with Image.open(io.BytesIO(raw)) as im:
        return np.array(im.convert("RGBA"), dtype=np.uint8)


def replace_art_mesh_with_mesher(
    doc: Cmo3Document,
    mesh_info: ArtMeshInfo,
    params: MesherParams | None = None,
    guide_lines: Sequence[Sequence[tuple[float, float]]] | None = None,
    allow_bound: bool = False,
) -> MeshResult:
    """Generate a new mesh for *mesh_info*, verify contracts, and write back via cmo3_io."""
    rgba = decode_art_mesh_rgba(doc, mesh_info)
    active_p = params
    if active_p is not None and active_p.smart_auto_preset and active_p.character_ref_side_px <= 0.0:
        char_ref = compute_document_character_scale_px(doc)
        if char_ref > 0.0:
            active_p = active_p.with_overrides(character_ref_side_px=char_ref)
    result = generate_mesh(
        rgba=rgba,
        params=active_p,
        guide_lines=guide_lines,
        raise_on_failure=True,
    )
    doc.replace_art_mesh(
        mesh_info=mesh_info,
        raster_px_points=result.points,
        triangles=result.triangles,
        allow_bound=allow_bound,
    )
    return result
