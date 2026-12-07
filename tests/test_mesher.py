"""Comprehensive unit and integration tests for Milestone 2 ``src/mesher``."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from cmo3_io import Cmo3Document
from mesher import (
    PARAM_SPEC_MAP,
    PARAM_SPECS,
    MesherParams,
    evaluate_mesh_metrics,
    generate_mesh,
    get_preset,
    replace_art_mesh_with_mesher,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_CMO3 = REPO_ROOT / "_test_data" / "test1.cmo3"


def _make_soft_blush_rgba(size: int = 160) -> np.ndarray:
    """Create a synthetic Gaussian soft-alpha blob containing alpha=1..7 outer feathering."""
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2.0
    r = np.sqrt(((xx - cx) / 42.0) ** 2 + ((yy - cy) / 26.0) ** 2)
    alpha_f = 180.0 * np.exp(-2.2 * r * r)
    alpha = np.clip(np.round(alpha_f), 0, 255).astype(np.uint8)
    alpha[:8, :] = 0
    alpha[-8:, :] = 0
    alpha[:, :8] = 0
    alpha[:, -8:] = 0

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :, 1] = 120
    rgba[:, :, 2] = 140
    rgba[:, :, 3] = alpha
    return rgba


def _make_ring_rgba(size: int = 180) -> np.ndarray:
    """Create an opaque ring with a clear interior hole."""
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.hypot(xx - size / 2.0, yy - size / 2.0)
    mask = (dist <= 65.0) & (dist >= 28.0)
    rgba[mask, :3] = (200, 180, 120)
    rgba[mask, 3] = 255
    return rgba


def _make_striped_garment_rgba(size: int = 240) -> np.ndarray:
    """Create a rounded garment patch with a high-contrast stripe and smooth shading band."""
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    mask = (xx >= 24) & (xx <= size - 24) & (yy >= 24) & (yy <= size - 24)
    rgba[mask, 0] = 225
    rgba[mask, 1] = 225
    rgba[mask, 2] = 235
    rgba[mask, 3] = 255

    stripe = mask & (np.abs((xx - 155) - 0.15 * (yy - 120)) <= 4.5)
    rgba[stripe, 0] = 35
    rgba[stripe, 1] = 45
    rgba[stripe, 2] = 95

    grad_zone = mask & (xx >= 130) & (yy >= 140) & (~stripe)
    t = np.clip((xx - 130) / 80.0, 0.0, 1.0)
    rgba[grad_zone, 0] = np.clip(225 - 90 * t[grad_zone], 0, 255).astype(np.uint8)
    rgba[grad_zone, 1] = np.clip(225 - 110 * t[grad_zone], 0, 255).astype(np.uint8)
    return rgba


def _make_curved_strand_rgba(w: int = 320, h: int = 140) -> np.ndarray:
    """Create an S-curved slender hair strand."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    pts = []
    for x in range(28, w - 28, 4):
        y = h * 0.5 + 24.0 * math.sin((x - 28) / (w - 56) * math.pi * 1.3)
        pts.append((int(round(x)), int(round(y))))
    for i in range(len(pts) - 1):
        thick = max(3, int(round(14 * (1.0 - 0.65 * (i / len(pts))))))
        cv2.line(rgba, pts[i], pts[i + 1], (90, 60, 140, 255), thickness=thick * 2)
    return rgba


class MesherUnitTests(unittest.TestCase):
    def test_params_specs_and_roundtrip(self) -> None:
        p = MesherParams(alpha_threshold=1, outer_margin_px=10.5, rgb_mode="hybrid", enable_outer_rim=True)
        d = p.to_dict()
        p2 = MesherParams.from_dict(d)
        self.assertEqual(p, p2)

        param_fields = set(MesherParams.__dataclass_fields__.keys()) - {"guide_lines"}
        self.assertEqual(param_fields, set(PARAM_SPEC_MAP.keys()))
        self.assertGreaterEqual(len(PARAM_SPECS), 30)

        with self.assertRaises(ValueError):
            MesherParams(alpha_threshold=0)
        with self.assertRaises(ValueError):
            MesherParams(min_angle_deg=40.0)
        with self.assertRaises(ValueError):
            MesherParams(vertex_budget=10)

    def test_explicit_outer_rim_and_auto_soft_alpha(self) -> None:
        hard_rgba = _make_striped_garment_rgba(200)
        soft_rgba = _make_soft_blush_rgba(160)

        # Hard-edge shape with auto_rim_on_soft_alpha=True keeps single tight layer (rim=OFF)
        res_hard_auto = generate_mesh(
            hard_rgba,
            MesherParams(enable_outer_rim=False, auto_rim_on_soft_alpha=True, rgb_mode="off"),
        )
        self.assertFalse(res_hard_auto.metrics.outer_rim_active)
        self.assertEqual(len(res_hard_auto.overlays.outer_rim_contours), 0)

        # Soft-edge shape automatically enables outer rim when auto_rim_on_soft_alpha=True
        res_soft_auto = generate_mesh(
            soft_rgba,
            MesherParams(enable_outer_rim=False, auto_rim_on_soft_alpha=True, alpha_threshold=1, rgb_mode="off"),
        )
        self.assertTrue(res_soft_auto.metrics.outer_rim_active)
        self.assertGreater(len(res_soft_auto.overlays.outer_rim_contours), 0)

        # Explicit enable_outer_rim=True enables rim even on hard-edge shape
        res_hard_rim = generate_mesh(
            hard_rgba,
            MesherParams(enable_outer_rim=True, outer_margin_px=8.0, rgb_mode="off"),
        )
        self.assertTrue(res_hard_rim.metrics.outer_rim_active)
        self.assertGreater(len(res_hard_rim.overlays.outer_rim_contours), 0)

    def test_concentric_mode_soft_blush_and_center_point(self) -> None:
        rgba = _make_soft_blush_rgba(160)
        params = get_preset("soft_blush_concentric")
        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.995)
        self.assertEqual(res.metrics.flipped_triangle_count, 0)
        self.assertGreaterEqual(len(res.overlays.inner_contours), 2)
        # Center vertex near (80, 80)
        pts = np.array(res.points)
        self.assertLess(float(np.min(np.linalg.norm(pts - np.array([80.0, 80.0]), axis=1))), 8.0)

    def test_soft_alpha_1_to_7_full_coverage_quad_and_cdt(self) -> None:
        rgba = _make_soft_blush_rgba()
        alpha = rgba[:, :, 3]
        self.assertGreater(int(np.count_nonzero((alpha >= 1) & (alpha <= 7))), 50)

        for mode in ("cdt", "quad"):
            params = MesherParams(
                topology_mode=mode,
                alpha_threshold=1,
                enable_outer_rim=True,
                outer_margin_px=8.0,
                quad_step_px=30.0,
                rgb_mode="off",
            )
            res = generate_mesh(rgba, params)
            self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
            self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.995)
            self.assertEqual(res.metrics.flipped_triangle_count, 0)

    def test_fill_holes_false_preserves_interior_hole(self) -> None:
        rgba = _make_ring_rgba()
        params = MesherParams(
            topology_mode="cdt",
            alpha_threshold=2,
            enable_outer_rim=False,
            auto_rim_on_soft_alpha=False,
            fill_holes=False,
            min_hole_area_px=100,
            auto_spacing=False,
            outline_spacing_px=16.0,
            rgb_mode="off",
        )
        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertGreaterEqual(len(res.overlays.hole_contours), 1)

        cx, cy = 90.0, 90.0
        for i0, i1, i2 in res.triangles:
            p0, p1, p2 = res.points[i0], res.points[i1], res.points[i2]
            tcx = (p0[0] + p1[0] + p2[0]) / 3.0
            tcy = (p0[1] + p1[1] + p2[1]) / 3.0
            self.assertGreater(math.hypot(tcx - cx, tcy - cy), 10.0)

    def test_cdt_structure_line_direct_bridging_zero_blank_scatter(self) -> None:
        # Pure solid shape with interior_refinement=0 and rgb_mode="off" must NOT scatter interior points
        rgba = _make_striped_garment_rgba(220)
        params = MesherParams(
            topology_mode="cdt",
            rgb_mode="off",
            enable_outer_rim=False,
            auto_rim_on_soft_alpha=False,
            inner_margin_px=0.0,
            interior_refinement=0.0,
            min_angle_deg=0.0,
        )
        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract)
        # All vertices must sit on the outer boundary (no scattered interior points in center)
        pts = np.array(res.points)
        center_pts = pts[(pts[:, 0] > 45) & (pts[:, 0] < 175) & (pts[:, 1] > 45) & (pts[:, 1] < 175)]
        self.assertEqual(len(center_pts), 0)

    def test_four_rgb_modes_behavior(self) -> None:
        rgba = _make_striped_garment_rgba()
        base = MesherParams(
            topology_mode="cdt",
            alpha_threshold=2,
            enable_outer_rim=False,
            auto_rim_on_soft_alpha=False,
            inner_margin_px=0.0,
            interior_refinement=0.0,
            min_angle_deg=0.0,
            auto_spacing=False,
            outline_spacing_px=20.0,
            interior_spacing_px=30.0,
            rgb_sensitivity=0.55,
            rgb_denoise_strength=0.25,
            min_feature_length_px=20.0,
            rgb_density_boost=2.2,
        )

        res_off = generate_mesh(rgba, base.with_overrides(rgb_mode="off"))
        res_dens = generate_mesh(rgba, base.with_overrides(rgb_mode="density_weight"))
        res_snap = generate_mesh(rgba, base.with_overrides(rgb_mode="edge_snap"))
        res_hyb = generate_mesh(rgba, base.with_overrides(rgb_mode="hybrid"))

        for r in (res_off, res_dens, res_snap, res_hyb):
            self.assertTrue(r.metrics.passed_contract, msg=r.metrics.contract_failures)
            self.assertGreaterEqual(r.metrics.soft_alpha_coverage_ratio, 0.99)

        self.assertEqual(len(res_off.overlays.rgb_feature_lines), 0)
        self.assertEqual(len(res_dens.overlays.rgb_feature_lines), 0)
        self.assertGreaterEqual(len(res_snap.overlays.rgb_feature_lines), 1)

        # density_weight only places interior points on the right textured half (x > 130), not flat left half
        pts_d = np.array(res_dens.points)
        right_cnt = int(np.count_nonzero((pts_d[:, 0] > 135) & (pts_d[:, 0] < 205) & (pts_d[:, 1] > 45) & (pts_d[:, 1] < 195)))
        left_cnt = int(np.count_nonzero((pts_d[:, 0] > 45) & (pts_d[:, 0] < 110) & (pts_d[:, 1] > 45) & (pts_d[:, 1] < 195)))
        self.assertGreater(right_cnt, left_cnt)

    def test_strand_multitrack_on_curved_hair(self) -> None:
        rgba = _make_curved_strand_rgba()
        for tracks in (1, 2):
            params = get_preset("hair_strand").with_overrides(strand_tracks=tracks)
            res = generate_mesh(rgba, params)
            self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
            self.assertEqual(res.metrics.fallback_stage, "none")
            self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.985)
            self.assertEqual(res.metrics.flipped_triangle_count, 0)

    def test_manual_guide_lines_preserved_as_edges(self) -> None:
        rgba = _make_striped_garment_rgba(180)
        guide = [(45.0, 45.0), (90.0, 90.0), (135.0, 135.0)]
        params = MesherParams(
            topology_mode="cdt",
            rgb_mode="off",
            enable_outer_rim=False,
            auto_rim_on_soft_alpha=False,
            inner_margin_px=0.0,
            interior_refinement=0.0,
            min_angle_deg=0.0,
        )
        res = generate_mesh(rgba, params, guide_lines=[guide])
        self.assertTrue(res.metrics.passed_contract)

        pts = np.array(res.points)
        dists = np.linalg.norm(pts - np.array([90.0, 90.0]), axis=1)
        self.assertLess(float(np.min(dists)), 2.5)

    def test_vertex_budget_enforced(self) -> None:
        rgba = _make_striped_garment_rgba(240)
        params = MesherParams(
            topology_mode="cdt",
            rgb_mode="density_weight",
            interior_refinement=0.5,
            auto_spacing=False,
            interior_spacing_px=14.0,
            outline_spacing_px=10.0,
            vertex_budget=110,
        )
        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract)
        self.assertLessEqual(res.metrics.vertex_count, 125)

    def test_large_image_speed_under_500ms(self) -> None:
        rgba = np.zeros((2400, 2400, 4), dtype=np.uint8)
        cv2.circle(rgba, (1200, 1200), 950, (210, 190, 180, 255), thickness=-1)
        params = get_preset("smooth_skin_sheet")
        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract)
        self.assertLess(res.metrics.elapsed_ms, 500.0)

    def test_contract_audit_blocks_invalid_mesh(self) -> None:
        rgba = _make_soft_blush_rgba(120)
        params = MesherParams(alpha_threshold=2)
        bad_pts = [(50.0, 50.0), (55.0, 50.0), (50.0, 55.0)]
        bad_tris = [(0, 1, 2)]
        metrics = evaluate_mesh_metrics(bad_pts, bad_tris, rgba, params)
        self.assertFalse(metrics.passed_contract)
        self.assertGreater(len(metrics.contract_failures), 0)

    def test_curvature_adaptive_outline_and_staggered_double_ring(self) -> None:
        from mesher.alpha_envelope import extract_island_envelopes

        # Curved J-hook shape with long straight stem and tight curved hook
        rgba = np.zeros((320, 260, 4), dtype=np.uint8)
        cv2.rectangle(rgba, (60, 30), (110, 220), (140, 180, 220, 255), -1)
        cv2.ellipse(rgba, (125, 220), (65, 60), 0, 0, 180, (140, 180, 220, 255), thickness=40)
        params = MesherParams(alpha_threshold=2, outer_margin_px=6.0, inner_margin_px=6.0, outline_spacing_px=24.0)
        isls, _ = extract_island_envelopes(rgba[:, :, 3], params)
        self.assertEqual(len(isls), 1)
        isl = isls[0]
        self.assertIsNotNone(isl.inner_ring)
        assert isl.inner_ring is not None
        self.assertEqual(len(isl.outer_contour), len(isl.inner_ring))

        # Check curvature adaptation: straight left stem edges vs tightest curved bend edges
        outer = isl.outer_contour
        nxt = np.roll(outer, -1, axis=0)
        mids = 0.5 * (outer + nxt)
        elens = np.linalg.norm(nxt - outer, axis=1)
        straight_lens = elens[(mids[:, 0] < 75.0) & (mids[:, 1] > 60.0) & (mids[:, 1] < 185.0)]
        self.assertGreater(len(straight_lens), 2)
        self.assertGreaterEqual(float(np.median(straight_lens)) / max(1e-6, float(np.min(elens))), 1.45)

        # Check half-step stagger phase t in [0.35, 0.65]
        phases = []
        for i in range(len(outer)):
            ab = nxt[i] - outer[i]
            l2 = float(np.dot(ab, ab))
            if l2 > 1e-6:
                phases.append(float(np.dot(isl.inner_ring[i] - outer[i], ab) / l2))
        med_phase = float(np.median(phases))
        self.assertGreaterEqual(med_phase, 0.35)
        self.assertLessEqual(med_phase, 0.65)

        res = generate_mesh(rgba, params)
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertEqual(res.metrics.flipped_triangle_count, 0)
        self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.995)

    def test_blob_single_pole_and_concentric_clean_topology(self) -> None:
        rgba = _make_soft_blush_rgba(200)
        low_p = MesherParams(interior_mode="minimal_core", alpha_threshold=1, outer_margin_px=8.0, inner_margin_px=6.0, interior_density=0.5)
        std_p = MesherParams(interior_mode="minimal_core", alpha_threshold=1, outer_margin_px=8.0, inner_margin_px=6.0, interior_density=1.2)
        res_low = generate_mesh(rgba, low_p)
        res_std = generate_mesh(rgba, std_p)
        for r in (res_low, res_std):
            self.assertTrue(r.metrics.passed_contract, msg=r.metrics.contract_failures)
            self.assertEqual(r.metrics.flipped_triangle_count, 0)
            self.assertGreaterEqual(r.metrics.soft_alpha_coverage_ratio, 0.995)
        self.assertLess(res_low.metrics.vertex_count, 110)
        self.assertLess(res_std.metrics.vertex_count, 160)
        self.assertGreater(res_std.metrics.vertex_count, res_low.metrics.vertex_count)

    def test_slender_spine_no_cross_wall_and_flat_top_rungs_no_fallback(self) -> None:
        # Curved slender hair strand -> medial spine prevents direct left-to-right cross-wall triangles
        strand = _make_curved_strand_rgba(320, 140)
        res_sp = generate_mesh(strand, MesherParams(interior_mode="minimal_core", inner_margin_px=4.0))
        self.assertTrue(res_sp.metrics.passed_contract, msg=res_sp.metrics.contract_failures)
        self.assertEqual(res_sp.metrics.flipped_triangle_count, 0)
        # Verify spine vertices exist inside the middle of the strand (y around 45..95)
        pts_sp = np.asarray(res_sp.points)
        b_edges = set()
        ec: dict[tuple[int, int], int] = {}
        for a, b, c in res_sp.triangles:
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ec[k] = ec.get(k, 0) + 1
        b_verts = {x for k, cnt in ec.items() if cnt == 1 for x in k}
        deep_int = [i for i in range(len(pts_sp)) if i not in b_verts]
        self.assertGreaterEqual(len(deep_int), 3)

        # Flat-top bang with strand_rungs=True must have fallback_stage == "none" and >= 99.5% coverage
        bang = np.zeros((260, 160, 4), dtype=np.uint8)
        poly = np.array([[28, 18], [132, 18], [118, 140], [82, 240], [45, 150]], dtype=np.int32)
        cv2.fillPoly(bang, [poly], (80, 95, 160, 255))
        res_rungs = generate_mesh(bang, MesherParams(strand_rungs=True, outer_margin_px=6.0, inner_margin_px=4.0))
        self.assertTrue(res_rungs.metrics.passed_contract, msg=res_rungs.metrics.contract_failures)
        self.assertEqual(res_rungs.metrics.fallback_stage, "none")
        self.assertGreaterEqual(res_rungs.metrics.soft_alpha_coverage_ratio, 0.995)

    def test_dangling_crease_auto_bridging_eliminates_starburst(self) -> None:
        # Garment with a crisp crease whose endpoints stop 12px short of the outer boundary
        garment = np.zeros((240, 240, 4), dtype=np.uint8)
        cv2.rectangle(garment, (24, 24), (216, 216), (235, 236, 242, 255), -1)
        cv2.line(garment, (42, 120), (198, 120), (50, 58, 95, 255), thickness=4)
        res = generate_mesh(
            garment,
            MesherParams(interior_mode="auto_texture", texture_strength=0.65, inner_margin_px=6.0),
        )
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertEqual(res.metrics.flipped_triangle_count, 0)
        # Check max interior vertex degree <= 10 (no starburst gathering 20+ outer boundary edges)
        ec: dict[tuple[int, int], int] = {}
        adj: dict[int, set[int]] = {}
        for a, b, c in res.triangles:
            adj.setdefault(a, set()).update((b, c))
            adj.setdefault(b, set()).update((a, c))
            adj.setdefault(c, set()).update((a, b))
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                ec[k] = ec.get(k, 0) + 1
        b_verts = {x for k, cnt in ec.items() if cnt == 1 for x in k}
        int_degs = [len(adj[i]) for i in range(len(res.points)) if i not in b_verts]
        self.assertLessEqual(max(int_degs, default=0), 10)

    def test_rough_guides_catmull_rom_snap_and_zero_strip_scatter(self) -> None:
        sheet = np.zeros((240, 240, 4), dtype=np.uint8)
        cv2.rectangle(sheet, (20, 20), (220, 220), (230, 232, 240, 255), -1)
        # 3 rough guide strokes stopping ~16px short of top/bottom edges
        guides = [
            [(72.0, 36.0), (76.0, 120.0), (74.0, 204.0)],
            [(120.0, 36.0), (124.0, 120.0), (120.0, 204.0)],
            [(168.0, 36.0), (172.0, 120.0), (166.0, 204.0)],
        ]
        res = generate_mesh(
            sheet,
            MesherParams(interior_mode="auto_texture", texture_strength=0.0, inner_margin_px=0.0, outline_spacing_px=24.0),
            guide_lines=guides,
        )
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertEqual(res.metrics.flipped_triangle_count, 0)
        # Inside the middle strip compartment between x=88 and x=108 (away from guide lines),
        # zero random scatter points should be placed!
        pts = np.asarray(res.points)
        strip_mid_pts = pts[(pts[:, 0] > 88.0) & (pts[:, 0] < 108.0) & (pts[:, 1] > 40.0) & (pts[:, 1] < 200.0)]
        self.assertEqual(len(strip_mid_pts), 0)

    def test_synthetic_mirror_symmetry_deep_v_concavity_tapered_strand_and_multiscale(self) -> None:
        from mesher.alpha_envelope import extract_island_envelopes

        params = MesherParams(
            alpha_threshold=8,
            outer_margin_px=6.0,
            inner_margin_px=6.0,
            outline_spacing_px=24.0,
            interior_mode="auto_texture",
            texture_strength=0.65,
        )

        # 1. Horizontal Mirror Symmetry on asymmetric curved/concave limb-like polygon
        w_sym, h_sym = 260, 280
        asym = np.zeros((h_sym, w_sym, 4), dtype=np.uint8)
        poly_sym = np.array(
            [[70, 28], [135, 34], [156, 125], [190, 215], [148, 250], [105, 190], [82, 115]],
            dtype=np.int32,
        )
        cv2.fillPoly(asym, [poly_sym], (210, 200, 225, 255))
        res_a = generate_mesh(asym, params)
        res_b = generate_mesh(asym[:, ::-1, :].copy(), params)
        for r in (res_a, res_b):
            self.assertTrue(r.metrics.passed_contract, msg=r.metrics.contract_failures)
            self.assertEqual(r.metrics.flipped_triangle_count, 0)
            self.assertGreaterEqual(len(r.overlays.inner_contours), 1)
        self.assertEqual(res_a.metrics.vertex_count, res_b.metrics.vertex_count)
        self.assertEqual(res_a.metrics.triangle_count, res_b.metrics.triangle_count)
        pts_a = np.asarray(res_a.points, dtype=np.float64)
        pts_b_unflip = np.asarray(res_b.points, dtype=np.float64).copy()
        pts_b_unflip[:, 0] = float(w_sym - 1) - pts_b_unflip[:, 0]
        d_mat = np.linalg.norm(pts_a[:, None, :] - pts_b_unflip[None, :, :], axis=2)
        hausdorff = max(float(np.max(np.min(d_mat, axis=1))), float(np.max(np.min(d_mat, axis=0))))
        self.assertLessEqual(hausdorff, 1.5)

        # 2. Deep V-Notch Concave Garment/Collar retains staggered double ring without fallback
        notch = np.zeros((280, 300, 4), dtype=np.uint8)
        poly_v = np.array(
            [[40, 40], [115, 40], [150, 145], [185, 40], [260, 40], [250, 240], [50, 240]],
            dtype=np.int32,
        )
        cv2.fillPoly(notch, [poly_v], (220, 225, 235, 255))
        res_v = generate_mesh(notch, params)
        self.assertTrue(res_v.metrics.passed_contract, msg=res_v.metrics.contract_failures)
        self.assertEqual(res_v.metrics.flipped_triangle_count, 0)
        self.assertGreaterEqual(len(res_v.overlays.inner_contours), 1)

        # 3a. Unified Pure-Geometric Spine Width Criterion: thin strand stays clean ladder with/without highlight
        p_thin = MesherParams(
            alpha_threshold=8,
            outer_margin_px=2.0,
            inner_margin_px=0.0,
            outline_spacing_px=28.0,
            interior_mode="auto_texture",
            texture_strength=0.65,
        )
        thin_plain = np.zeros((240, 140, 4), dtype=np.uint8)
        ts_y = np.linspace(24.0, 216.0, 40)
        ts_x = 70.0 + 18.0 * np.sin((ts_y - 24.0) / 192.0 * math.pi)
        left_pts = np.column_stack([ts_x - 3.5, ts_y])
        right_pts = np.column_stack([ts_x + 3.5, ts_y])[::-1]
        cv2.fillPoly(thin_plain, [np.round(np.vstack([left_pts, right_pts])).astype(np.int32)], (140, 160, 210, 255))
        thin_hi = thin_plain.copy()
        for k in range(len(ts_y) - 1):
            cv2.line(
                thin_hi,
                (int(round(ts_x[k])), int(round(ts_y[k]))),
                (int(round(ts_x[k + 1])), int(round(ts_y[k + 1]))),
                (235, 245, 255, 255),
                2,
            )
        for img in (thin_plain, thin_hi):
            r_t = generate_mesh(img, p_thin)
            self.assertTrue(r_t.metrics.passed_contract, msg=r_t.metrics.contract_failures)
            self.assertEqual(r_t.metrics.flipped_triangle_count, 0)
            ec_t: dict[tuple[int, int], int] = {}
            for a, b, c in r_t.triangles:
                for u, v in ((a, b), (b, c), (c, a)):
                    ek = (u, v) if u < v else (v, u)
                    ec_t[ek] = ec_t.get(ek, 0) + 1
            b_t = {idx for ek, cnt in ec_t.items() if cnt == 1 for idx in ek}
            deep_t = [i for i in range(len(r_t.points)) if i not in b_t]
            self.assertEqual(len(deep_t), 0)

        # 3b. Wide-to-sharp tapered strand + tiny side brush speck
        taper = np.zeros((340, 240, 4), dtype=np.uint8)
        poly_tp = np.array([[76, 26], [136, 26], [156, 150], [116, 314], [108, 314], [64, 150]], dtype=np.int32)
        cv2.fillPoly(taper, [poly_tp], (170, 190, 225, 255))
        # Tiny faint satellite brush speck away from body
        cv2.circle(taper, (205, 120), 4, (170, 190, 225, 110), -1)
        isls_tp, _ = extract_island_envelopes(taper[:, :, 3], params)
        main_tp = max(isls_tp, key=lambda x: x.area_px)
        self.assertIsNotNone(main_tp.inner_ring)
        for isl_sub in isls_tp:
            if isl_sub.island_id != main_tp.island_id:
                self.assertLessEqual(len(isl_sub.outer_contour), 6)
        r_tp = generate_mesh(taper, params)
        self.assertTrue(r_tp.metrics.passed_contract, msg=r_tp.metrics.contract_failures)
        self.assertGreaterEqual(r_tp.metrics.alpha_coverage_ratio, 0.993)
        self.assertEqual(r_tp.metrics.flipped_triangle_count, 0)
        pts_tp = np.asarray(r_tp.points, dtype=np.float64)
        min_edge_tp = min(
            float(np.linalg.norm(pts_tp[u] - pts_tp[v]))
            for a, b, c in r_tp.triangles
            for u, v in ((a, b), (b, c), (c, a))
        )
        self.assertGreaterEqual(min_edge_tp, 2.0)

        # 4. Multiscale 0.5x / 1.0x / 2.0x invariance
        base_img = np.zeros((280, 220, 4), dtype=np.uint8)
        cv2.fillPoly(
            base_img,
            [np.array([[65, 30], [145, 30], [165, 140], [140, 250], [60, 240], [85, 135]], dtype=np.int32)],
            (180, 200, 230, 255),
        )
        p_ms = MesherParams(
            alpha_threshold=8,
            outer_margin_px=6.0,
            inner_margin_px=6.0,
            outline_spacing_px=24.0,
            auto_spacing=True,
            interior_mode="auto_texture",
            texture_strength=0.65,
        )
        for scale_f in (0.5, 1.0, 2.0):
            nh = max(32, int(round(base_img.shape[0] * scale_f)))
            nw = max(32, int(round(base_img.shape[1] * scale_f)))
            scaled = cv2.resize(base_img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            r_ms = generate_mesh(scaled, p_ms)
            self.assertTrue(r_ms.metrics.passed_contract, msg=f"scale={scale_f}: {r_ms.metrics.contract_failures}")
            self.assertEqual(r_ms.metrics.flipped_triangle_count, 0)
            self.assertGreaterEqual(len(r_ms.overlays.inner_contours), 1)

    def test_proportional_double_ring_eliminates_slivers_without_densification(self) -> None:
        # Tall curved leg-like limb sprite (3600x680) where fixed 6px ring vs 150px edges used to create <10 deg slivers
        rgba = np.zeros((1800, 340, 4), dtype=np.uint8)
        pts = []
        for k in range(25):
            t = k / 24.0
            y = int(round(60 + t * 1680))
            cx = 170.0 + 36.0 * math.sin(t * math.pi)
            hw = 105.0 - 48.0 * (t ** 1.3)
            pts.append((cx - hw, y))
        for k in range(24, -1, -1):
            t = k / 24.0
            y = int(round(60 + t * 1680))
            cx = 170.0 + 36.0 * math.sin(t * math.pi)
            hw = 105.0 - 48.0 * (t ** 1.3)
            pts.append((cx + hw, y))
        poly = np.round(np.array(pts, dtype=np.float64) * 2.0).astype(np.int32)
        big = np.zeros((3600, 680, 4), dtype=np.uint8)
        cv2.fillPoly(big, [poly], (190, 210, 235, 255))

        p = get_preset("smart_auto").with_overrides(character_ref_side_px=9500.0)
        res = generate_mesh(big, p)
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertGreaterEqual(len(res.overlays.inner_contours), 1)
        self.assertLessEqual(res.metrics.vertex_count, 220)

        arr = np.asarray(res.points, dtype=np.float64)
        tris = np.asarray(res.triangles, dtype=np.int32)
        pa, pb, pc = arr[tris[:, 0]], arr[tris[:, 1]], arr[tris[:, 2]]
        ab, bc, ca = pb - pa, pc - pb, pa - pc
        lab = np.maximum(np.linalg.norm(ab, axis=1), 1e-8)
        lbc = np.maximum(np.linalg.norm(bc, axis=1), 1e-8)
        lca = np.maximum(np.linalg.norm(ca, axis=1), 1e-8)
        area2 = np.abs(ab[:, 0] * (-ca[:, 1]) - ab[:, 1] * (-ca[:, 0]))
        ars = np.maximum(lab, np.maximum(lbc, lca)) ** 2 / np.maximum(area2, 1e-8)
        ang_min = np.degrees(
            np.arccos(
                np.clip(
                    np.maximum(
                        np.sum(ab * (-ca), axis=1) / (lab * lca),
                        np.maximum(
                            np.sum((-ab) * bc, axis=1) / (lab * lbc),
                            np.sum((-bc) * ca, axis=1) / (lbc * lca),
                        ),
                    ),
                    -1.0,
                    1.0,
                )
            )
        )
        sliver_ratio = float(np.mean((ang_min < 15.0) | (ars > 4.5)))
        self.assertLess(sliver_ratio, 0.05)

    def test_smart_auto_character_scale_small_and_untextured_large_budgets(self) -> None:
        p = get_preset("smart_auto").with_overrides(character_ref_side_px=9500.0)

        # Small finger/flower accessory relative to ~9500px full character -> single ring, 12..36 verts
        small = np.zeros((220, 180, 4), dtype=np.uint8)
        cv2.ellipse(small, (90, 110), (54, 78), 0, 0, 360, (235, 210, 195, 255), -1)
        r_small = generate_mesh(small, p)
        self.assertTrue(r_small.metrics.passed_contract, msg=r_small.metrics.contract_failures)
        self.assertEqual(len(r_small.overlays.inner_contours), 0)
        self.assertGreaterEqual(r_small.metrics.vertex_count, 12)
        self.assertLessEqual(r_small.metrics.vertex_count, 36)

        # Large solid untextured forearm-sized sheet (1100x1700) -> 45..95 verts, low max degree
        arm = np.zeros((1700, 1100, 4), dtype=np.uint8)
        cv2.ellipse(arm, (550, 850), (360, 690), 8, 0, 360, (240, 215, 195, 255), -1)
        r_arm = generate_mesh(arm, p)
        self.assertTrue(r_arm.metrics.passed_contract, msg=r_arm.metrics.contract_failures)
        self.assertGreaterEqual(r_arm.metrics.vertex_count, 45)
        self.assertLessEqual(r_arm.metrics.vertex_count, 95)
        deg: dict[int, int] = {}
        for a, b, c in r_arm.triangles:
            for v in (a, b, c):
                deg[v] = deg.get(v, 0) + 1
        self.assertLessEqual(max(deg.values()), 13)

    def test_small_compact_blob_faint_rim_line_keeps_rounded_inner_core(self) -> None:
        p = get_preset("smart_auto").with_overrides(character_ref_side_px=9500.0)

        # Clean small compact blob vs identical blob with faint rim-hugging border shadow arc
        clean = np.zeros((150, 150, 4), dtype=np.uint8)
        cv2.circle(clean, (75, 75), 54, (242, 238, 240, 255), -1)
        shadowed = clean.copy()
        cv2.ellipse(shadowed, (75, 75), (43, 43), 0, 15, 165, (185, 178, 185, 255), thickness=4)

        r_clean = generate_mesh(clean, p)
        r_shad = generate_mesh(shadowed, p)
        for r in (r_clean, r_shad):
            self.assertTrue(r.metrics.passed_contract, msg=r.metrics.contract_failures)
            self.assertGreaterEqual(r.metrics.vertex_count, 16)
            self.assertLessEqual(r.metrics.vertex_count, 36)
            ec: dict[tuple[int, int], int] = {}
            for a, b, c in r.triangles:
                for u, v in ((a, b), (b, c), (c, a)):
                    k = (u, v) if u < v else (v, u)
                    ec[k] = ec.get(k, 0) + 1
            b_verts = {v for k, cnt in ec.items() if cnt == 1 for v in k}
            int_v = [i for i in range(len(r.points)) if i not in b_verts]
            self.assertGreaterEqual(len(int_v), 3, msg="Compact blob collapsed to hollow chord mesh")
        self.assertLessEqual(abs(r_clean.metrics.vertex_count - r_shad.metrics.vertex_count), 6)

    def test_broad_untextured_sheet_uniform_hex_lattice_no_pole_and_fast(self) -> None:
        import time as _time
        from mesher.alpha_envelope import _ALPHA_PREP_CACHE, _ENV_RESULT_CACHE, _GLOBAL_SDF_CACHE
        from mesher.macro_texture import _L1_CACHE, _L2_CACHE

        # Broad asymmetric silhouette (~1100x1300) mimicking large torso/sheet shape (pure geometric scale)
        sheet = np.zeros((1300, 1100, 4), dtype=np.uint8)
        poly = np.array(
            [
                [170, 320],
                [260, 120],
                [550, 70],
                [840, 120],
                [930, 320],
                [910, 740],
                [760, 1080],
                [550, 1210],
                [340, 1080],
                [190, 740],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(sheet, [poly], (248, 232, 224, 255))

        p = get_preset("smart_auto").with_overrides(character_ref_side_px=9500.0)
        _ENV_RESULT_CACHE.clear()
        _ALPHA_PREP_CACHE.clear()
        _GLOBAL_SDF_CACHE.clear()
        _L1_CACHE.clear()
        _L2_CACHE.clear()

        t0 = _time.perf_counter()
        res = generate_mesh(sheet, p)
        elapsed_ms = (_time.perf_counter() - t0) * 1000.0

        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertLess(elapsed_ms, 250.0, msg=f"Cold broad sheet took {elapsed_ms:.1f} ms >= 250 ms")
        self.assertGreaterEqual(res.metrics.vertex_count, 50)
        self.assertLessEqual(res.metrics.vertex_count, 105)

        pts = np.asarray(res.points, dtype=np.float64)
        tris = np.asarray(res.triangles, dtype=np.int32)
        deg: dict[int, int] = {}
        for a, b, c in res.triangles:
            for v in (a, b, c):
                deg[v] = deg.get(v, 0) + 1
        self.assertLessEqual(max(deg.values()), 11)
        elens = np.concatenate(
            [
                np.linalg.norm(pts[tris[:, 1]] - pts[tris[:, 0]], axis=1),
                np.linalg.norm(pts[tris[:, 2]] - pts[tris[:, 1]], axis=1),
                np.linalg.norm(pts[tris[:, 0]] - pts[tris[:, 2]], axis=1),
            ]
        )
        self.assertLessEqual(float(np.percentile(elens, 95)) / max(1e-6, float(np.median(elens))), 3.5)
        self.assertLessEqual(float(np.max(elens)) / max(1e-6, float(np.median(elens))), 3.8)

    def test_sparse_alpha_cache_no_fingerprint_collision(self) -> None:
        from mesher.alpha_envelope import _alpha_fingerprint, clear_alpha_envelope_caches

        clear_alpha_envelope_caches()
        a = np.zeros((256, 256), dtype=np.uint8)
        b = np.zeros((256, 256), dtype=np.uint8)
        # Old sampled rows/cols are multiples of 10 (+ mid row/col 128): avoid them entirely.
        a[13:16, 20:200] = 255  # horizontal hair
        b[20:200, 37:40] = 255  # vertical hair
        self.assertTrue(np.all(a[::10, ::10] == 0) and np.all(b[::10, ::10] == 0))
        self.assertNotEqual(_alpha_fingerprint(a), _alpha_fingerprint(b))
        p = get_preset("default")
        ra = generate_mesh(np.dstack([np.full((256, 256, 3), 128, np.uint8), a]), p, raise_on_failure=False)
        rb = generate_mesh(np.dstack([np.full((256, 256, 3), 128, np.uint8), b]), p, raise_on_failure=False)
        pa = np.asarray(ra.points, dtype=np.float64)
        pb = np.asarray(rb.points, dtype=np.float64)
        self.assertGreater(len(pa), 0)
        self.assertGreater(len(pb), 0)
        self.assertGreater(np.ptp(pa[:, 0]), 2.0 * np.ptp(pa[:, 1]))
        self.assertGreater(np.ptp(pb[:, 1]), 2.0 * np.ptp(pb[:, 0]))


class MesherCmo3IntegrationTests(unittest.TestCase):
    def test_replace_art_mesh_and_reload_real_cmo3(self) -> None:
        if not TEST_CMO3.exists():
            self.skipTest("_test_data/test1.cmo3 not found")
        doc = Cmo3Document.load(TEST_CMO3)
        target = next(
            m for m in doc.art_meshes if not m.binding_guard.is_bound and m.is_visible and m.uv_frame is not None
        )
        res = replace_art_mesh_with_mesher(doc, target, get_preset("default"))
        self.assertTrue(res.metrics.passed_contract)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "m2_test_out.cmo3"
            doc.save(out_path)
            reloaded = Cmo3Document.load(out_path)
            rm = reloaded.find_art_mesh(target.drawable_id)
            self.assertIsNotNone(rm)
            assert rm is not None
            self.assertEqual(rm.vertex_count, res.metrics.vertex_count)
            self.assertEqual(rm.triangle_count, res.metrics.triangle_count)
            self.assertTrue(rm.has_editable_mesh)


if __name__ == "__main__":
    unittest.main()
