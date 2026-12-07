"""Unit and integration tests for Milestone 3 refactored mesher & streamlined GUI."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent, QUndoStack
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QHeaderView

from cmo3_io import Cmo3Document
from gui.commands import (
    BatchReplaceMeshCommand,
    ReplaceMeshCommand,
    RestoreOriginalMeshCommand,
)
from gui.layer_tree import ROLE_GUID, ROLE_KIND
from gui.main_window import MainWindow
from gui.state import CustomPresetStore, MeshSnapshot, ProjectState
from gui.workers import PreviewGenerationTracker, TextureLruCache
from mesher import (
    GUI_PRESETS,
    MeshContractError,
    MeshDebugOverlays,
    MeshMetrics,
    MeshResult,
    MesherParams,
    PARAM_SPECS,
    generate_mesh,
    get_preset,
)
from mesher.alpha_envelope import extract_island_envelopes
from mesher.macro_texture import extract_macro_texture_lines
from mesher.pipeline import decode_art_mesh_rgba

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DATA_DIR = REPO_ROOT / "_test_data"
TEST_CMO3_FILES = [
    TEST_DATA_DIR / "test1.cmo3",
    TEST_DATA_DIR / "test2.cmo3",
    TEST_DATA_DIR / "test3.cmo3",
]


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test_gui_logic"])
    return app


def _make_two_cheek_blush_rgba(w: int = 360, h: int = 160) -> np.ndarray:
    """Two widely separated soft-alpha cheek ovals on a single layer."""
    yy, xx = np.mgrid[0:h, 0:w]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for cx in (75.0, 285.0):
        r = np.sqrt(((xx - cx) / 38.0) ** 2 + ((yy - 80.0) / 28.0) ** 2)
        a = np.clip(np.round(190.0 * np.exp(-2.4 * r * r)), 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.maximum(rgba[:, :, 3], a)
    rgba[:, :, 0] = 245
    rgba[:, :, 1] = 135
    rgba[:, :, 2] = 155
    return rgba


def _make_flat_top_bang_rgba(w: int = 180, h: int = 280) -> np.ndarray:
    """Flat-top root tapered hair bang (regression case for flat-top clipping)."""
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    poly = np.array([[28, 18], [152, 18], [136, 150], [92, 260], [52, 165]], dtype=np.int32)
    cv2.fillPoly(rgba, [poly], (80, 95, 160, 255))
    return rgba


def _make_smooth_gradient_rgba(size: int = 200) -> np.ndarray:
    """Pure smooth radial airbrush gradient inside an opaque shape."""
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.hypot(xx - size * 0.5, yy - size * 0.5)
    mask = dist <= 78.0
    t = np.clip(dist / 78.0, 0.0, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[mask, 0] = np.round(255 - 40 * t[mask]).astype(np.uint8)
    rgba[mask, 1] = np.round(210 - 55 * t[mask]).astype(np.uint8)
    rgba[mask, 2] = np.round(195 - 40 * t[mask]).astype(np.uint8)
    rgba[mask, 3] = 255
    return rgba


def _make_folded_garment_rgba(size: int = 240) -> np.ndarray:
    """Garment patch with clear cel-shaded color block + long dark fold crease."""
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    cv2.rectangle(rgba, (20, 20), (220, 220), (225, 228, 240, 255), thickness=-1)
    # Distinct shadow color block on bottom-right
    pts = np.array([[110, 45], [208, 45], [208, 208], [80, 208]], dtype=np.int32)
    cv2.fillPoly(rgba, [pts], (125, 145, 195, 255))
    # Distinct long dark fold crease
    cv2.line(rgba, (45, 50), (155, 190), (45, 55, 95, 255), thickness=5)
    return rgba


class GuiLogicUnitTests(unittest.TestCase):
    def test_hierarchy_and_render_order_on_all_test_cmo3(self) -> None:
        for path in TEST_CMO3_FILES:
            with self.subTest(file=path.name):
                doc = Cmo3Document.load(path)
                self.assertGreater(doc.canvas_width, 0)
                self.assertGreater(doc.canvas_height, 0)
                non_empty_parts = sum(1 for p in doc.parts if p.child_guids)
                self.assertGreater(non_empty_parts, 0)
                order = doc.get_render_order()
                self.assertEqual(len(order), len(doc.art_meshes))
                self.assertEqual(
                    {m.guid_uuid for m in order},
                    {m.guid_uuid for m in doc.art_meshes},
                )

    def test_flat_top_bang_zero_clipping_synthetic_and_real(self) -> None:
        bang = _make_flat_top_bang_rgba()
        for strand in (False, True):
            res = generate_mesh(bang, MesherParams(strand_rungs=strand, outer_margin_px=4.0))
            self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
            self.assertGreaterEqual(res.metrics.alpha_coverage_ratio, 0.995)
            self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.995)

        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        liu14 = doc2.find_art_mesh("ArtMesh123")
        self.assertIsNotNone(liu14)
        rgba = decode_art_mesh_rgba(doc2, liu14)
        for strand in (False, True):
            res = generate_mesh(rgba, MesherParams(strand_rungs=strand, outer_margin_px=6.0))
            self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
            self.assertGreaterEqual(res.metrics.alpha_coverage_ratio, 0.995)
            self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.99)

    def test_multi_island_blush_independent_wrapping_and_no_cross_edges(self) -> None:
        blush = _make_two_cheek_blush_rgba()
        islands, _env = extract_island_envelopes(blush[:, :, 3], MesherParams(alpha_threshold=1, outer_margin_px=8.0))
        self.assertEqual(len(islands), 2)

        res = generate_mesh(blush, MesherParams(alpha_threshold=1, outer_margin_px=8.0))
        self.assertTrue(res.metrics.passed_contract, msg=res.metrics.contract_failures)
        self.assertEqual(res.metrics.auto_feature_line_count, 0)
        self.assertGreaterEqual(res.metrics.soft_alpha_coverage_ratio, 0.99)

        # Verify NO triangle bridges across the empty center gap (x=140..220)
        for i0, i1, i2 in res.triangles:
            xs = [res.points[i0][0], res.points[i1][0], res.points[i2][0]]
            self.assertFalse(min(xs) < 140.0 and max(xs) > 220.0, "Cross-island triangle detected!")

        # Real test2.cmo3 two-cheek blush (ArtMesh184)
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        blush_mesh = doc2.find_art_mesh("ArtMesh184")
        self.assertIsNotNone(blush_mesh)
        rgba2 = decode_art_mesh_rgba(doc2, blush_mesh)
        islands2, _ = extract_island_envelopes(rgba2[:, :, 3], MesherParams(alpha_threshold=2, outer_margin_px=6.0))
        self.assertEqual(len(islands2), 2)
        res2 = generate_mesh(rgba2, MesherParams(alpha_threshold=2, outer_margin_px=6.0))
        self.assertTrue(res2.metrics.passed_contract, msg=res2.metrics.contract_failures)
        self.assertEqual(res2.metrics.auto_feature_line_count, 0)
        self.assertGreaterEqual(res2.metrics.soft_alpha_coverage_ratio, 0.99)

    def test_smooth_gradient_zero_noise_fallback_to_minimal_core(self) -> None:
        grad_rgba = _make_smooth_gradient_rgba()
        res = generate_mesh(grad_rgba, MesherParams(interior_mode="auto_texture", texture_strength=0.6))
        self.assertTrue(res.metrics.passed_contract)
        self.assertEqual(res.metrics.auto_feature_line_count, 0)
        # Should have a clean sparse center/core vertex rather than noise lines
        self.assertLess(res.metrics.vertex_count, 100)

    def test_macro_texture_extraction_and_right_click_line_deletion(self) -> None:
        garment = _make_folded_garment_rgba()
        res = generate_mesh(
            garment,
            MesherParams(interior_mode="auto_texture", texture_strength=0.6, texture_simplify=0.4),
        )
        self.assertTrue(res.metrics.passed_contract)
        self.assertGreaterEqual(res.metrics.auto_feature_line_count, 1)
        self.assertEqual(len(res.overlays.rgb_feature_lines), len(res.overlays.rgb_feature_ids))

        # Delete first feature line via excluded_feature_ids
        first_id = res.overlays.rgb_feature_ids[0]
        res_del = generate_mesh(
            garment,
            MesherParams(interior_mode="auto_texture", texture_strength=0.6, texture_simplify=0.4),
            excluded_feature_ids=[first_id],
        )
        self.assertTrue(res_del.metrics.passed_contract)
        self.assertNotIn(first_id, res_del.overlays.rgb_feature_ids)
        self.assertEqual(
            res_del.metrics.auto_feature_line_count,
            res.metrics.auto_feature_line_count - 1,
        )

        # Real test2.cmo3 folded sleeve (ArtMesh314)
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        sleeve = doc2.find_art_mesh("ArtMesh314")
        rgba_s = decode_art_mesh_rgba(doc2, sleeve)
        res_s = generate_mesh(rgba_s, MesherParams(interior_mode="auto_texture", texture_strength=0.55))
        self.assertTrue(res_s.metrics.passed_contract)
        self.assertGreaterEqual(res_s.metrics.auto_feature_line_count, 1)

    def test_staggered_double_ring_vs_single_ring(self) -> None:
        garment = _make_folded_garment_rgba()
        single = generate_mesh(garment, MesherParams(interior_mode="minimal_core", inner_margin_px=0.0))
        double = generate_mesh(garment, MesherParams(interior_mode="minimal_core", inner_margin_px=10.0))
        self.assertTrue(single.metrics.passed_contract)
        self.assertTrue(double.metrics.passed_contract)
        self.assertEqual(len(single.overlays.inner_contours), 0)
        self.assertGreaterEqual(len(double.overlays.inner_contours), 1)
        self.assertGreater(double.metrics.vertex_count, single.metrics.vertex_count)

    def test_streamlined_interior_modes_and_wide_outer_margin(self) -> None:
        garment = _make_folded_garment_rgba()
        for mode in ("auto_texture", "minimal_core", "uniform_fill"):
            with self.subTest(interior_mode=mode):
                sparse = generate_mesh(
                    garment,
                    MesherParams(interior_mode=mode, interior_density=0.5, outer_margin_px=6.0),
                )
                dense = generate_mesh(
                    garment,
                    MesherParams(interior_mode=mode, interior_density=2.2, outer_margin_px=45.0),
                )
                self.assertTrue(sparse.metrics.passed_contract)
                self.assertTrue(dense.metrics.passed_contract)
                if mode in ("minimal_core", "uniform_fill"):
                    self.assertGreater(dense.metrics.vertex_count, sparse.metrics.vertex_count)

    def test_generation_tracker_preemption(self) -> None:
        tracker = PreviewGenerationTracker()
        g1 = tracker.next_id()
        self.assertTrue(tracker.is_current(g1))
        g2 = tracker.next_id()
        self.assertFalse(tracker.is_current(g1))
        self.assertTrue(tracker.is_current(g2))
        tracker.invalidate()
        self.assertFalse(tracker.is_current(g2))

    def test_contract_failure_preserves_original_mesh(self) -> None:
        doc = Cmo3Document.load(TEST_CMO3_FILES[0])
        state = ProjectState()
        state.load_document(doc)
        mesh = doc.art_meshes[0]
        orig = MeshSnapshot.from_art_mesh(mesh)

        bad_metrics = MeshMetrics(
            vertex_count=3,
            triangle_count=1,
            min_angle_deg=1.0,
            p5_angle_deg=1.0,
            max_aspect_ratio=50.0,
            alpha_coverage_ratio=0.5,
            soft_alpha_coverage_ratio=0.5,
            overlap_ratio=0.2,
            flipped_triangle_count=1,
            elapsed_ms=1.0,
            passed_contract=False,
            contract_failures=["coverage below threshold"],
        )
        bad_res = MeshResult(
            points=[(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)],
            triangles=[(0, 1, 2)],
            metrics=bad_metrics,
            params=MesherParams(),
            overlays=MeshDebugOverlays(),
        )
        with self.assertRaises(MeshContractError):
            state.apply_mesh_result(mesh, bad_res)

        self.assertEqual(MeshSnapshot.from_art_mesh(mesh), orig)
        self.assertNotIn(mesh.guid_uuid, state.modified_guids)

    def test_undo_redo_and_restore_commands(self) -> None:
        _get_qapp()
        doc = Cmo3Document.load(TEST_CMO3_FILES[0])
        state = ProjectState()
        state.load_document(doc)
        undo_stack = QUndoStack()

        meshes = [m for m in doc.art_meshes if m.uv_frame is not None and not m.binding_guard.is_bound][:3]
        self.assertEqual(len(meshes), 3)

        m0 = meshes[0]
        rgba0 = decode_art_mesh_rgba(doc, m0)
        res0 = generate_mesh(rgba0, get_preset("minimal_light"))
        b0, a0 = state.apply_mesh_result(m0, res0)
        undo_stack.push(ReplaceMeshCommand(state, m0, b0, a0, already_applied=True))
        self.assertEqual(MeshSnapshot.from_art_mesh(m0), a0)
        self.assertIn(m0.guid_uuid, state.modified_guids)

        undo_stack.undo()
        self.assertEqual(MeshSnapshot.from_art_mesh(m0), b0)
        self.assertNotIn(m0.guid_uuid, state.modified_guids)

        undo_stack.redo()
        self.assertEqual(MeshSnapshot.from_art_mesh(m0), a0)
        self.assertIn(m0.guid_uuid, state.modified_guids)

        orig0 = state.original_snapshots[m0.guid_uuid]
        undo_stack.push(RestoreOriginalMeshCommand(state, m0, a0, orig0))
        self.assertEqual(MeshSnapshot.from_art_mesh(m0), orig0)
        self.assertNotIn(m0.guid_uuid, state.modified_guids)
        undo_stack.undo()
        self.assertEqual(MeshSnapshot.from_art_mesh(m0), a0)

        entries: list[tuple] = []
        for m in meshes[1:]:
            rgba = decode_art_mesh_rgba(doc, m)
            res = generate_mesh(rgba, get_preset("standard"))
            bm, am = state.apply_mesh_result(m, res)
            entries.append((m, bm, am))
        undo_stack.push(BatchReplaceMeshCommand(state, entries, already_applied=True))
        undo_stack.undo()
        for m, bm, _am in entries:
            self.assertEqual(MeshSnapshot.from_art_mesh(m), bm)
        undo_stack.redo()
        for m, _bm, am in entries:
            self.assertEqual(MeshSnapshot.from_art_mesh(m), am)

    def test_custom_preset_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CustomPresetStore(Path(tmp) / "presets.json")
            p = MesherParams(
                interior_mode="minimal_core",
                interior_density=1.4,
                outer_margin_px=12.0,
                strand_rungs=True,
            )
            store.save("我的预设", p)
            reloaded = CustomPresetStore(Path(tmp) / "presets.json")
            self.assertEqual(reloaded.list_names(), ["我的预设"])
            got = reloaded.get("我的预设")
            self.assertEqual(got.interior_mode, "minimal_core")
            self.assertAlmostEqual(got.interior_density, 1.4)
            self.assertTrue(got.strand_rungs)

    def test_texture_lru_cache_decode_and_eviction(self) -> None:
        doc = Cmo3Document.load(TEST_CMO3_FILES[0])
        cache = TextureLruCache(max_bytes=16 * 1024 * 1024)
        for m in doc.art_meshes[:6]:
            if m.uv_frame:
                res = cache.get_or_decode(doc.archive, m.uv_frame.image_path)
                self.assertIsNotNone(res)

        tiny_cache = TextureLruCache(max_bytes=1024)
        a = np.zeros((100, 100, 4), dtype=np.uint8)
        tiny_cache.put("img1", 100, 100, a)
        tiny_cache.put("img2", 100, 100, a)
        self.assertEqual(len(tiny_cache), 1)
        self.assertIsNone(tiny_cache.get("img1"))

    def test_end_to_end_load_batch_mesh_export_reload_all_test_cmo3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for src_path in TEST_CMO3_FILES:
                with self.subTest(file=src_path.name):
                    src_mtime = src_path.stat().st_mtime_ns
                    doc = Cmo3Document.load(src_path)
                    state = ProjectState()
                    state.load_document(doc)

                    targets = [
                        m for m in doc.art_meshes
                        if m.uv_frame is not None and not m.binding_guard.is_bound
                    ][:4]
                    presets = [get_preset(k) for k in GUI_PRESETS] + [MesherParams(strand_rungs=True)]
                    for idx, mesh in enumerate(targets):
                        rgba = decode_art_mesh_rgba(doc, mesh)
                        res = generate_mesh(rgba, params=presets[idx % len(presets)])
                        state.apply_mesh_result(mesh, res)

                    out_path = tmp_dir / f"{src_path.stem}_gui_check.cmo3"
                    saved = doc.save(out_path)
                    reloaded = Cmo3Document.load(saved)
                    self.assertEqual(len(reloaded.art_meshes), len(doc.art_meshes))
                    for mesh in targets:
                        rm = reloaded.find_art_mesh(mesh.guid_uuid)
                        self.assertIsNotNone(rm)
                        self.assertEqual(rm.vertex_count, mesh.vertex_count)
                        self.assertEqual(rm.triangle_count, mesh.triangle_count)
                    self.assertEqual(src_path.stat().st_mtime_ns, src_mtime)

    def test_headless_main_window_interactions(self) -> None:
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            store = CustomPresetStore(Path(tmp) / "presets.json")
            win = MainWindow(preset_store=store)
            win.load_cmo3(TEST_CMO3_FILES[0])
            app.processEvents()

            # Verify streamlined primary + advanced ParamSpecs are bound
            for spec in PARAM_SPECS:
                if spec.ui_tier in ("primary", "advanced"):
                    found = (
                        spec.name in win.param_panel._numeric_rows
                        or spec.name in win.param_panel._bool_boxes
                        or (spec.name == "interior_mode" and len(win.param_panel._mode_buttons) == 3)
                    )
                    self.assertTrue(found, f"Missing UI widget for ParamSpec {spec.name!r}")

            # Advanced drawer collapsed by default
            self.assertFalse(win.param_panel._advanced_btn.isChecked())
            self.assertFalse(win.param_panel._advanced_widget.isVisibleTo(win.param_panel))

            # Display mode 3-state toggle
            win.viewport.set_display_mode("dim")
            self.assertEqual(win.viewport.display_mode, "dim")
            win.viewport.set_display_mode("solo")
            self.assertEqual(win.viewport.display_mode, "solo")
            win.viewport.set_display_mode("all")
            self.assertEqual(win.viewport.display_mode, "all")

            # Alpha hit-test picking on an opaque point of a decoded mesh
            target_mesh = next(
                m for m in reversed(win.state.render_order)
                if win.state.is_mesh_visible(m.guid_uuid) and m.uv_frame is not None
            )
            decoded = win.texture_cache.get_or_decode(win.state.doc.archive, target_mesh.uv_frame.image_path)
            self.assertIsNotNone(decoded)
            _w, _h, rgba = decoded
            ys, xs = np.nonzero(rgba[:, :, 3] >= 10)
            if len(xs) > 0:
                mid_idx = len(xs) // 2
                cx, cy = target_mesh.uv_frame.raster_px_to_canvas_pt(float(xs[mid_idx]), float(ys[mid_idx]))
                hits = win.viewport.pick_meshes_at_canvas(cx, cy)
                self.assertIn(target_mesh.guid_uuid, hits)

            # Selecting a Part folder expands descendant ArtMeshes into selection count
            part_item = next(
                item for item in win.layer_tree._part_items.values()
                if item.childCount() > 0
            )
            win.layer_tree.tree.clearSelection()
            part_item.setSelected(True)
            app.processEvents()
            sel_guids = win.layer_tree.get_selected_mesh_guids()
            self.assertGreaterEqual(len(sel_guids), 1)
            self.assertIn(f"({len(sel_guids)})", win.param_panel.batch_btn.text())

            # Feature line exclusion state
            win.state.add_excluded_feature(target_mesh.guid_uuid, "m_cr_100_100_50")
            self.assertIn("m_cr_100_100_50", win.state.get_excluded_features(target_mesh.guid_uuid))
            win.state.clear_excluded_features(target_mesh.guid_uuid)
            self.assertEqual(len(win.state.get_excluded_features(target_mesh.guid_uuid)), 0)

            win.close()
            app.processEvents()

    def test_anti_starburst_blank_zone_and_curved_hair_spine(self) -> None:
        # Synthetic large white sheet with only 1 small corner stripe -> must support blank zone
        sheet = np.zeros((320, 320, 4), dtype=np.uint8)
        cv2.rectangle(sheet, (24, 24), (296, 296), (242, 242, 246, 255), thickness=-1)
        cv2.line(sheet, (45, 55), (105, 115), (90, 100, 145, 255), thickness=5)
        res_sheet = generate_mesh(sheet, MesherParams(interior_mode="auto_texture", texture_strength=0.6))
        self.assertTrue(res_sheet.metrics.passed_contract)
        self.assertGreaterEqual(res_sheet.metrics.auto_feature_line_count, 1)
        self.assertLess(res_sheet.metrics.max_aspect_ratio, 35.0)
        pts_s = np.array(res_sheet.points)
        # Interior blank bottom-right quadrant must have support anchors
        br_pts = pts_s[(pts_s[:, 0] > 170) & (pts_s[:, 0] < 270) & (pts_s[:, 1] > 170) & (pts_s[:, 1] < 270)]
        self.assertGreaterEqual(len(br_pts), 1)

        # Real test2.cmo3 apron (ArtMesh259), curved ponytail (ArtMesh388), and white stockings (ArtMesh278/299)
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        apron = doc2.find_art_mesh("ArtMesh259")
        res_apron = generate_mesh(decode_art_mesh_rgba(doc2, apron), MesherParams())
        self.assertTrue(res_apron.metrics.passed_contract)
        self.assertLess(res_apron.metrics.max_aspect_ratio, 80.0)

        ponytail = doc2.find_art_mesh("ArtMesh388")
        res_pony = generate_mesh(decode_art_mesh_rgba(doc2, ponytail), MesherParams())
        self.assertTrue(res_pony.metrics.passed_contract)
        self.assertGreater(res_pony.metrics.triangle_count, res_pony.metrics.vertex_count)
        self.assertLess(res_pony.metrics.max_aspect_ratio, 15.0)

        sock_r = decode_art_mesh_rgba(doc2, doc2.find_art_mesh("ArtMesh278"))
        sock_l = decode_art_mesh_rgba(doc2, doc2.find_art_mesh("ArtMesh299"))
        res_sr = generate_mesh(sock_r, MesherParams())
        res_sl = generate_mesh(sock_l, MesherParams())
        self.assertTrue(res_sr.metrics.passed_contract)
        self.assertTrue(res_sl.metrics.passed_contract)
        self.assertEqual(res_sr.metrics.auto_feature_line_count, res_sl.metrics.auto_feature_line_count)
        self.assertLess(res_sr.metrics.max_aspect_ratio, 25.0)

    def test_clahe_symmetry_and_specular_highlight_suppression(self) -> None:
        # Dark shoe with bright white specular gloss spot -> gloss must NOT be circled
        shoe = np.zeros((220, 220, 4), dtype=np.uint8)
        cv2.ellipse(shoe, (110, 115), (75, 55), 0, 0, 360, (28, 28, 34, 255), thickness=-1)
        cv2.ellipse(shoe, (105, 92), (18, 8), -15, 0, 360, (250, 250, 255, 255), thickness=-1)
        res_shoe = generate_mesh(shoe, MesherParams(interior_mode="auto_texture", texture_strength=0.6))
        self.assertTrue(res_shoe.metrics.passed_contract)
        self.assertEqual(res_shoe.metrics.auto_feature_line_count, 0)

        # White stocking with a black bow at top + subtle fold on white fabric (plus horizontal mirror)
        stocking = np.zeros((280, 180, 4), dtype=np.uint8)
        cv2.rectangle(stocking, (35, 20), (145, 260), (240, 240, 245, 255), thickness=-1)
        cv2.rectangle(stocking, (45, 30), (135, 70), (12, 12, 18, 255), thickness=-1)  # Black bow
        cv2.line(stocking, (75, 110), (108, 225), (188, 190, 205, 255), thickness=4)  # Subtle crease
        stocking_mirror = np.ascontiguousarray(stocking[:, ::-1, :])

        p = MesherParams(interior_mode="auto_texture", texture_strength=0.65)
        res_a = generate_mesh(stocking, p)
        res_b = generate_mesh(stocking_mirror, p)
        self.assertTrue(res_a.metrics.passed_contract)
        self.assertTrue(res_b.metrics.passed_contract)
        self.assertGreaterEqual(res_a.metrics.auto_feature_line_count, 1)
        self.assertEqual(res_a.metrics.auto_feature_line_count, res_b.metrics.auto_feature_line_count)

    def test_multi_select_shift_ctrl_folder_sync_and_viewport_batch_wireframe(self) -> None:
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            store = CustomPresetStore(Path(tmp) / "presets.json")
            win = MainWindow(preset_store=store)
            win.resize(1500, 920)
            win.show()
            win.load_cmo3(TEST_DATA_DIR / "test2.cmo3")
            app.processEvents()

            tree = win.layer_tree.tree
            items = [
                win.layer_tree._mesh_items[m.guid_uuid]
                for m in win.state.doc.art_meshes
                if "马尾" in m.name
            ][:9]
            self.assertEqual(len(items), 9)
            for it in items:
                p = it.parent()
                while p is not None:
                    p.setExpanded(True)
                    p = p.parent()
            tree.scrollToItem(items[0])
            app.processEvents()
            r0 = tree.visualItemRect(items[0])
            QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.NoModifier, r0.center())
            tree.scrollToItem(items[8])
            app.processEvents()
            r8 = tree.visualItemRect(items[8])
            QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ShiftModifier, r8.center())
            app.processEvents()

            self.assertEqual(len(win.layer_tree.get_selected_mesh_guids()), 9)
            self.assertEqual(win.layer_tree.batch_btn.text(), "应用到已选 (9)")
            self.assertEqual(win.param_panel.batch_btn.text(), "应用到已选 (9)")
            self.assertEqual(len(win.viewport._selected_guids), 9)

            # Ctrl+Click toggles one out -> 8 selected
            tree.scrollToItem(items[4])
            app.processEvents()
            r4 = tree.visualItemRect(items[4])
            QTest.mouseClick(tree.viewport(), Qt.LeftButton, Qt.ControlModifier, r4.center())
            app.processEvents()
            self.assertEqual(len(win.layer_tree.get_selected_mesh_guids()), 8)
            self.assertEqual(win.param_panel.batch_btn.text(), "应用到已选 (8)")

            # Selecting parent Part folder 后发 collects only visible children (excludes hidden 发型A)
            back_hair_part = next(p for p in win.state.doc.parts if p.name == "后发")
            part_item = win.layer_tree._part_items[back_hair_part.guid_uuid]
            tree.clearSelection()
            part_item.setSelected(True)
            app.processEvents()
            sel_folder = win.layer_tree.get_selected_mesh_guids()
            self.assertGreater(len(sel_folder), 0)
            for guid in sel_folder:
                self.assertTrue(win.state.is_mesh_visible(guid))

            QTest.keyRelease(tree.viewport(), Qt.Key_Control)
            QTest.keyRelease(tree.viewport(), Qt.Key_Shift)
            win.close()
            app.processEvents()

    def test_anime_fine_line_art_and_chromatic_pattern_extraction(self) -> None:
        # 1. Synthetic white skirt with subtle crisp 2-px gray fold lines
        skirt = np.zeros((600, 700, 4), dtype=np.uint8)
        cv2.ellipse(skirt, (350, 300), (260, 220), 0, 0, 360, (248, 248, 250, 255), -1)
        for xs in (250, 350, 450):
            pts = np.array([[xs, 150], [xs + 12, 260], [xs + 18, 390], [xs + 10, 470]], dtype=np.int32)
            cv2.polylines(skirt, [pts], False, (165, 168, 175, 255), 2, lineType=cv2.LINE_AA)

        p0 = MesherParams(interior_mode="auto_texture", texture_strength=0.0)
        p60 = MesherParams(interior_mode="auto_texture", texture_strength=0.60)
        isl_sk, _ = extract_island_envelopes(skirt[:, :, 3], p60)
        self.assertEqual(len(isl_sk), 1)
        self.assertEqual(len(extract_macro_texture_lines(skirt, isl_sk[0], p0).feature_lines), 0)
        res_sk60 = extract_macro_texture_lines(skirt, isl_sk[0], p60)
        self.assertGreaterEqual(res_sk60.crease_line_count, 2)

        # 2. Synthetic white sleeve with purple 4-petal flower + near-edge dark slit
        sleeve = np.zeros((520, 400, 4), dtype=np.uint8)
        cv2.ellipse(sleeve, (200, 260), (140, 210), 0, 0, 360, (248, 248, 250, 255), -1)
        # Purple 4-petal flower near center
        for ang in (0, 90, 180, 270):
            rad = np.deg2rad(ang)
            cx = int(round(195 + 28 * np.cos(rad)))
            cy = int(round(200 + 28 * np.sin(rad)))
            cv2.circle(sleeve, (cx, cy), 18, (150, 95, 195, 255), -1)
        cv2.circle(sleeve, (195, 200), 10, (235, 205, 95, 255), -1)
        # Crisp dark diamond slit near right edge (x ~ 295..322 while boundary reaches ~340)
        slit = np.array([[308, 305], [322, 345], [306, 385], [292, 345]], dtype=np.int32)
        cv2.fillPoly(sleeve, [slit], (30, 28, 36, 255))

        p35 = MesherParams(interior_mode="auto_texture", texture_strength=0.35)
        isl_sl, _ = extract_island_envelopes(sleeve[:, :, 3], p60)
        self.assertEqual(len(isl_sl), 1)
        self.assertGreaterEqual(extract_macro_texture_lines(sleeve, isl_sl[0], p35).color_block_count, 2)
        self.assertGreaterEqual(extract_macro_texture_lines(sleeve, isl_sl[0], p60).color_block_count, 2)
        mesh_sl = generate_mesh(sleeve, p60)
        self.assertTrue(mesh_sl.metrics.passed_contract)
        self.assertGreaterEqual(mesh_sl.metrics.alpha_coverage_ratio, 0.999)

        # 3. Synthetic dark shoe (L ~ 20) with a small bright specular white highlight -> 0 lines
        shoe = np.zeros((240, 360, 4), dtype=np.uint8)
        cv2.ellipse(shoe, (180, 120), (135, 75), 0, 0, 360, (32, 30, 36, 255), -1)
        cv2.ellipse(shoe, (155, 96), (12, 7), -15, 0, 360, (242, 242, 245, 255), -1)
        isl_sh, _ = extract_island_envelopes(shoe[:, :, 3], p60)
        self.assertEqual(len(isl_sh), 1)
        res_shoe = extract_macro_texture_lines(shoe, isl_sh[0], p60)
        self.assertEqual(len(res_shoe.feature_lines), 0)

        # 4. Real test2.cmo3 regression checks
        doc = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        cache = TextureLruCache(256 * 1024 * 1024)
        by_did = {m.drawable_id: m for m in doc.art_meshes}

        def _extract_counts(did: str, strength: float) -> tuple[int, int]:
            m = by_did[did]
            _, _, rgba = cache.get_or_decode(doc.archive, m.uv_frame.image_path)
            prm = MesherParams(interior_mode="auto_texture", texture_strength=strength)
            isls, _ = extract_island_envelopes(rgba[:, :, 3], prm)
            blk, cr = 0, 0
            for isl in isls:
                r = extract_macro_texture_lines(rgba, isl, prm)
                blk += r.color_block_count
                cr += r.crease_line_count
            return blk, cr

        b0, c0 = _extract_counts("ArtMesh258", 0.0)
        b30, c30 = _extract_counts("ArtMesh258", 0.30)
        b60, c60 = _extract_counts("ArtMesh258", 0.60)
        b85, c85 = _extract_counts("ArtMesh258", 0.85)
        self.assertEqual(b0 + c0, 0)
        self.assertGreater(b60 + c60, 0)
        self.assertLessEqual(b30 + c30, b60 + c60)
        self.assertLessEqual(b60 + c60, b85 + c85)

        b312, c312 = _extract_counts("ArtMesh312", 0.60)
        self.assertGreaterEqual(b312, 1)
        self.assertGreater(b312 + c312, 0)
        self.assertGreater(sum(_extract_counts("ArtMesh314", 0.60)), 0)
        self.assertGreater(sum(_extract_counts("ArtMesh85", 0.70)), 0)
        self.assertEqual(sum(_extract_counts("ArtMesh184", 0.60)), 0)
        self.assertEqual(sum(_extract_counts("ArtMesh184", 0.85)), 0)

        # 5. GUI auto-enables 红线特征 when switching back into auto_texture
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.viewport.set_show_rgb_features(False)
            self.assertFalse(win.viewport.show_rgb_features)
            win._on_params_changed(MesherParams(interior_mode="minimal_core", texture_strength=0.60))
            win._on_params_changed(MesherParams(interior_mode="auto_texture", texture_strength=0.60))
            self.assertTrue(win.viewport.show_rgb_features)
            self.assertTrue(win.viewport._toggle_btns["rgb"].isChecked())
            win.close()
            app.processEvents()

    def test_viewport_freehand_drag_guide_and_right_click_guide_delete(self) -> None:
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.resize(1200, 800)
            win.load_cmo3(TEST_CMO3_FILES[0])
            app.processEvents()

            target = next(
                m for m in win.state.render_order
                if win.state.is_mesh_visible(m.guid_uuid) and m.uv_frame is not None and m.positions
            )
            win.layer_tree.select_guid(target.guid_uuid)
            win.viewport.focus_on_mesh(target.guid_uuid)
            app.processEvents()

            # Compute screen positions across the target mesh center (guarantee >= 60 screen px drag)
            win.show()
            app.processEvents()
            win.viewport.focus_on_mesh(target.guid_uuid)
            app.processEvents()
            xs = [p[0] for p in target.positions]
            ys = [p[1] for p in target.positions]
            cx_mid = 0.5 * (min(xs) + max(xs))
            cy_mid = 0.5 * (min(ys) + max(ys))
            span = max(35.0 / max(1e-3, win.viewport.zoom), 0.35 * (max(xs) - min(xs)))
            sx0, sy0 = win.viewport.canvas_to_screen(cx_mid - span, cy_mid)
            sx1, sy1 = win.viewport.canvas_to_screen(cx_mid, cy_mid)
            sx2, sy2 = win.viewport.canvas_to_screen(cx_mid + span, cy_mid)

            win.viewport.set_guide_draw_mode(True)
            self.assertEqual(len(win.state.get_guide_lines(target.guid_uuid)), 0)

            def _send_mouse(etype, x: float, y: float, btn, btns) -> None:
                pt = QPointF(x, y)
                ev = QMouseEvent(etype, pt, pt, btn, btns, Qt.NoModifier)
                if etype == QMouseEvent.MouseButtonPress:
                    win.viewport.mousePressEvent(ev)
                elif etype == QMouseEvent.MouseMove:
                    win.viewport.mouseMoveEvent(ev)
                else:
                    win.viewport.mouseReleaseEvent(ev)

            # Left-drag freehand stroke across mesh -> auto-commits on mouse release
            _send_mouse(QMouseEvent.MouseButtonPress, sx0, sy0, Qt.LeftButton, Qt.LeftButton)
            _send_mouse(QMouseEvent.MouseMove, sx1, sy1, Qt.NoButton, Qt.LeftButton)
            _send_mouse(QMouseEvent.MouseMove, sx2, sy2, Qt.NoButton, Qt.LeftButton)
            _send_mouse(QMouseEvent.MouseButtonRelease, sx2, sy2, Qt.LeftButton, Qt.NoButton)

            guides = win.state.get_guide_lines(target.guid_uuid)
            self.assertEqual(len(guides), 1)
            self.assertGreaterEqual(len(guides[0]), 3)

            # Switch out of guide draw mode and right-click near the drawn guide to delete it
            win.viewport.set_guide_draw_mode(False)
            _send_mouse(QMouseEvent.MouseButtonPress, sx1, sy1, Qt.RightButton, Qt.RightButton)
            self.assertEqual(len(win.state.get_guide_lines(target.guid_uuid)), 0)

            win.close()
            app.processEvents()

    def test_live_slider_drag_preemption_and_layer_switch_never_stalls(self) -> None:
        from unittest.mock import patch

        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.resize(1300, 860)
            win.load_cmo3(TEST_DATA_DIR / "test2.cmo3")

            def _wait_preview_settled(expected_guid: str, timeout_ms: int = 8000):
                t_start = time.perf_counter()
                while (time.perf_counter() - t_start) * 1000.0 < timeout_ms:
                    app.processEvents()
                    cur = win._latest_valid_preview
                    if (
                        cur is not None
                        and cur[0] == expected_guid
                        and not win._preview_in_flight
                        and not win._preview_timer.isActive()
                    ):
                        return cur[1]
                    time.sleep(0.02)
                self.fail(f"Preview timed out for {expected_guid} (in_flight={win._preview_in_flight})")

            # Select curved sleeve (ArtMesh314) and wait for initial worker completion
            sleeve = win.state.doc.find_art_mesh("ArtMesh314")
            nose = win.state.doc.find_art_mesh("ArtMesh172")
            blush = win.state.doc.find_art_mesh("ArtMesh184")
            self.assertIsNotNone(sleeve)
            self.assertIsNotNone(nose)
            self.assertIsNotNone(blush)

            win.layer_tree.select_guid(sleeve.guid_uuid)
            res0 = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res0.metrics.vertex_count, 4)

            # Simulate rapid slider dragging causing mid-flight generation_id preemption (previously deadlocked!)
            alpha_row = win.param_panel._numeric_rows["alpha_threshold"]
            spacing_row = win.param_panel._numeric_rows["outline_spacing_px"]
            tex_row = win.param_panel._numeric_rows["texture_strength"]

            # Trigger an immediate worker launch and immediately preempt it via rapid slider moves
            win.schedule_preview(delay_ms=0)
            for v in (4, 8, 12, 16, 6):
                alpha_row.slider.setValue(v)
                app.processEvents()
            alpha_row.slider.sliderReleased.emit()
            res_after_alpha = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res_after_alpha.metrics.vertex_count, 4)

            for s_raw in (300, 360, 420, 240):
                spacing_row.slider.setValue(s_raw)
                app.processEvents()
            spacing_row.slider.sliderReleased.emit()
            res_after_spacing = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res_after_spacing.metrics.vertex_count, 4)

            for t_pct in (65, 78, 92, 80):
                tex_row.slider.setValue(t_pct)
                app.processEvents()
            tex_row.slider.sliderReleased.emit()
            res_after_tex = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res_after_tex.metrics.vertex_count, 4)
            self.assertNotEqual(res_after_tex.points, res_after_spacing.points)

            # Switch to another layer (nose, blush) and back to sleeve -> must always regenerate cleanly
            win.layer_tree.select_guid(nose.guid_uuid)
            res_nose = _wait_preview_settled(nose.guid_uuid)
            self.assertTrue(res_nose.metrics.passed_contract)

            win.layer_tree.select_guid(blush.guid_uuid)
            res_blush = _wait_preview_settled(blush.guid_uuid)
            self.assertGreater(res_blush.metrics.vertex_count, 20)

            win.layer_tree.select_guid(sleeve.guid_uuid)
            res_back = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res_back.metrics.vertex_count, 4)
            self.assertFalse(win._preview_in_flight)

            # Verify worker failure is surfaced cleanly in status bar and never leaves worker stuck
            with patch("gui.workers.generate_mesh", side_effect=RuntimeError("synthetic boom")):
                tex_row.slider.setValue(60)
                win.schedule_preview(delay_ms=0)
                t_err = time.perf_counter()
                while (time.perf_counter() - t_err) * 1000.0 < 4000.0 and (
                    win._preview_in_flight or "synthetic boom" not in win.statusBar().currentMessage()
                ):
                    app.processEvents()
                    time.sleep(0.02)
                app.processEvents()
            self.assertFalse(win._preview_in_flight)
            self.assertIn("synthetic boom", win.statusBar().currentMessage())

            # Next slider drag after exception must recover 100% cleanly
            tex_row.slider.setValue(75)
            tex_row.slider.sliderReleased.emit()
            res_recovered = _wait_preview_settled(sleeve.guid_uuid)
            self.assertGreater(res_recovered.metrics.vertex_count, 4)

            win.close()
            app.processEvents()

    def test_layer_tree_two_column_compact_layout_and_tooltips(self) -> None:
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.resize(1400, 860)
            win.load_cmo3(TEST_DATA_DIR / "test2.cmo3")
            app.processEvents()

            tree = win.layer_tree.tree
            header = tree.header()
            self.assertEqual(tree.columnCount(), 2)
            self.assertGreaterEqual(tree.indentation(), 10)
            self.assertLessEqual(tree.indentation(), 12)
            self.assertFalse(header.stretchLastSection())
            self.assertEqual(header.sectionResizeMode(0), QHeaderView.Stretch)
            self.assertEqual(header.sectionResizeMode(1), QHeaderView.Fixed)
            self.assertGreaterEqual(tree.columnWidth(1), 60)
            self.assertLessEqual(tree.columnWidth(1), 72)

            nose = win.state.doc.find_art_mesh("ArtMesh172")
            self.assertIsNotNone(nose)
            item = win.layer_tree._mesh_items[nose.guid_uuid]
            self.assertIn("/", item.toolTip(0))
            self.assertIn("鼻尖", item.toolTip(0))
            self.assertEqual(item.text(1), str(nose.vertex_count))

            # Modified / guide badges append directly into compact column 1
            win.state.set_guide_lines(nose.guid_uuid, [[(1.0, 1.0), (2.0, 2.0)]])
            win.layer_tree.refresh_mesh_item(nose.guid_uuid)
            self.assertIn("✎", item.text(1))

            win.close()
            app.processEvents()

    def test_test2_batch_100_percent_pass_nose_tip_and_dust_speckles(self) -> None:
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        std = get_preset("standard")

        nose = doc2.find_art_mesh("ArtMesh172")
        self.assertIsNotNone(nose)
        res_nose = generate_mesh(decode_art_mesh_rgba(doc2, nose), std, raise_on_failure=False)
        self.assertTrue(res_nose.metrics.passed_contract, msg=res_nose.metrics.contract_failures)
        self.assertGreaterEqual(res_nose.metrics.alpha_coverage_ratio, 0.995)
        self.assertLessEqual(res_nose.metrics.vertex_count, 8)

        # Tiny dust speckles on large layers must either be pruned or capped to <= 6 vertices without double-ring
        for did in ("ArtMesh28", "ArtMesh101", "ArtMesh18"):
            m = doc2.find_art_mesh(did)
            self.assertIsNotNone(m)
            rgba = decode_art_mesh_rgba(doc2, m)
            isls, _ = extract_island_envelopes(rgba[:, :, 3], std)
            for isl in isls:
                if isl.area_px < 220.0:
                    self.assertLessEqual(len(isl.outer_contour), 6, f"{did} tiny island had {len(isl.outer_contour)} verts")
                    self.assertIsNone(isl.inner_ring, f"{did} tiny island should never get double ring")

        # Full test2 batch audit: all UV meshes must pass contract 100%
        failures = []
        for m in doc2.art_meshes:
            if m.uv_frame is None:
                continue
            res = generate_mesh(decode_art_mesh_rgba(doc2, m), std, raise_on_failure=False)
            if not res.metrics.passed_contract:
                failures.append((m.drawable_id, m.name, res.metrics.contract_failures))
        self.assertEqual(failures, [], f"test2.cmo3 batch failures: {failures}")

    def test_high_texture_strength_white_skirt_creases_vs_blush_zero_noise(self) -> None:
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        std = get_preset("standard")

        # White skirt rear panel (ArtMesh307) & left skirt (ArtMesh249) catch pale folds at 75%-95%
        skirt_back = decode_art_mesh_rgba(doc2, doc2.find_art_mesh("ArtMesh307"))
        sb_50 = generate_mesh(skirt_back, std.with_overrides(texture_strength=0.50))
        sb_75 = generate_mesh(skirt_back, std.with_overrides(texture_strength=0.75))
        sb_95 = generate_mesh(skirt_back, std.with_overrides(texture_strength=0.95))
        self.assertTrue(sb_75.metrics.passed_contract and sb_95.metrics.passed_contract)
        self.assertGreater(sb_95.metrics.auto_feature_line_count, sb_50.metrics.auto_feature_line_count)

        skirt_l = decode_art_mesh_rgba(doc2, doc2.find_art_mesh("ArtMesh249"))
        sl_50 = generate_mesh(skirt_l, std.with_overrides(texture_strength=0.50))
        sl_75 = generate_mesh(skirt_l, std.with_overrides(texture_strength=0.75))
        sl_95 = generate_mesh(skirt_l, std.with_overrides(texture_strength=0.95))
        self.assertGreater(sl_75.metrics.auto_feature_line_count, sl_50.metrics.auto_feature_line_count)
        self.assertGreaterEqual(sl_95.metrics.auto_feature_line_count, sl_75.metrics.auto_feature_line_count)

        # Soft airbrush blush (ArtMesh184) & synthetic smooth gradient stay 0 noise even at 95%
        blush_rgba = decode_art_mesh_rgba(doc2, doc2.find_art_mesh("ArtMesh184"))
        blush_95 = generate_mesh(blush_rgba, std.with_overrides(texture_strength=0.95))
        self.assertTrue(blush_95.metrics.passed_contract)
        self.assertEqual(blush_95.metrics.auto_feature_line_count, 0)

        grad_95 = generate_mesh(_make_smooth_gradient_rgba(), std.with_overrides(texture_strength=0.95))
        self.assertTrue(grad_95.metrics.passed_contract)
        self.assertEqual(grad_95.metrics.auto_feature_line_count, 0)

    def test_low_soft_coverage_preview_renders_with_yellow_warning_and_no_5vert_hull(self) -> None:
        doc1 = Cmo3Document.load(TEST_DATA_DIR / "test1.cmo3")
        p_alpha5 = get_preset("standard").with_overrides(alpha_threshold=5)

        for target_id in ("ArtMesh46", "ArtMesh239", "ArtMesh248", "ArtMesh257"):
            m = doc1.find_art_mesh(target_id)
            self.assertIsNotNone(m)
            assert m is not None
            res = generate_mesh(decode_art_mesh_rgba(doc1, m), p_alpha5, raise_on_failure=False)
            self.assertTrue(res.metrics.is_geometrically_valid, msg=f"{m.name}: {res.metrics.contract_failures}")
            self.assertGreaterEqual(res.metrics.vertex_count, 20, msg=f"{m.name} collapsed to {res.metrics.vertex_count}")
            self.assertNotEqual(res.metrics.fallback_stage, "convex_hull_fallback")

        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.load_cmo3(TEST_DATA_DIR / "test1.cmo3")
            win.param_panel.set_params(p_alpha5, emit=False)

            front = doc1.find_art_mesh("ArtMesh46")
            self.assertIsNotNone(front)
            assert front is not None
            win.layer_tree.select_guid(front.guid_uuid)

            t_start = time.perf_counter()
            settled = None
            while (time.perf_counter() - t_start) * 1000.0 < 8000:
                app.processEvents()
                cur = win._latest_valid_preview
                if (
                    cur is not None
                    and cur[0] == front.guid_uuid
                    and not win._preview_in_flight
                    and not win._preview_timer.isActive()
                ):
                    settled = cur[1]
                    break
                time.sleep(0.02)

            self.assertIsNotNone(settled)
            assert settled is not None
            self.assertTrue(settled.metrics.is_geometrically_valid)
            self.assertGreaterEqual(settled.metrics.vertex_count, 20)
            self.assertIn("柔边覆盖", win.param_panel.contract_banner.text())
            self.assertIn("#fbbf24", win.param_panel.contract_banner.styleSheet())
            win.close()

    def test_auto_default_batch_skips_modified_and_guides_with_undo_and_review_dialog(self) -> None:
        from gui.review_dialog import BatchReviewDialog

        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            win.load_cmo3(TEST_DATA_DIR / "test1.cmo3")

            base_defaults = win.get_default_unmodified_mesh_guids()
            self.assertGreater(len(base_defaults), 10)
            for g in base_defaults:
                m = win.state.mesh_by_guid[g]
                self.assertTrue(win.state.is_mesh_visible(g))
                self.assertFalse(m.binding_guard.is_bound)
                self.assertEqual(m.vertex_count, 4)
                self.assertEqual(m.triangle_count, 2)

            # Exclude one via modified_guids and one via guide_lines
            g_mod = base_defaults[0]
            g_guide = base_defaults[1]
            g_keep = base_defaults[2]
            m_mod = win.state.mesh_by_guid[g_mod]
            res_mod = generate_mesh(
                decode_art_mesh_rgba(win.state.doc, m_mod),
                win.param_panel.current_params(),
                raise_on_failure=False,
            )
            win.state.apply_mesh_result(m_mod, res_mod, allow_bound=False)
            win.state.set_guide_lines(g_guide, [[(10.0, 10.0), (40.0, 40.0)]])

            filtered_defaults = win.get_default_unmodified_mesh_guids()
            self.assertNotIn(g_mod, filtered_defaults)
            self.assertNotIn(g_guide, filtered_defaults)
            self.assertIn(g_keep, filtered_defaults)

            # Verify one-click batch command Undo restores entire batch cleanly
            m_keep = win.state.mesh_by_guid[g_keep]
            orig_keep = MeshSnapshot.from_art_mesh(m_keep)
            res_keep = generate_mesh(
                decode_art_mesh_rgba(win.state.doc, m_keep),
                win.param_panel.current_params(),
                raise_on_failure=False,
            )
            before, after = win.state.apply_mesh_result(m_keep, res_keep, allow_bound=False)
            cmd = BatchReplaceMeshCommand(
                state=win.state,
                entries=[(m_keep, before, after)],
                allow_bound=False,
                already_applied=True,
                on_changed=win._refresh_after_mesh_mutation,
            )
            win.undo_stack.push(cmd)
            self.assertIn(g_keep, win.state.modified_guids)
            win.undo_stack.undo()
            self.assertEqual(MeshSnapshot.from_art_mesh(m_keep), orig_keep)
            self.assertNotIn(g_keep, win.state.modified_guids)

            # Verify non-modal review dialog emits jump selection on click and stays open
            win._show_review_dialog(
                "复查测试",
                succeeded_count=3,
                review_items=[(g_keep, m_keep.name or m_keep.drawable_id, "柔边覆盖 97.5%")],
                failed_items=[],
            )
            self.assertIsInstance(win._review_dialog, BatchReviewDialog)
            self.assertIsNotNone(win._review_dialog)
            assert win._review_dialog is not None
            self.assertFalse(win._review_dialog.isModal())
            self.assertEqual(win._review_dialog.list_widget.count(), 1)
            item0 = win._review_dialog.list_widget.item(0)
            win._review_dialog.list_widget.itemClicked.emit(item0)
            app.processEvents()
            self.assertEqual(win._active_guid, g_keep)
            self.assertTrue(win._review_dialog.isVisible())
            win.close()

    def test_smart_auto_default_preset_and_manual_slider_disengagement(self) -> None:
        _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            win = MainWindow(preset_store=CustomPresetStore(Path(tmp) / "presets.json"))
            self.assertEqual(win.param_panel.preset_combo.currentData(), ("builtin", "smart_auto"))
            self.assertEqual(win.param_panel.preset_combo.currentText(), "智能一键（全模型自适应）")
            self.assertTrue(win.param_panel.current_params().smart_auto_preset)
            self.assertEqual(win.act_auto_default.text(), "按照预设一键布点")

            # Strict check: no new sliders or checkboxes added to parameter panel
            self.assertEqual(
                set(win.param_panel._numeric_rows.keys()),
                {
                    "alpha_threshold",
                    "outer_margin_px",
                    "inner_margin_px",
                    "outline_spacing_px",
                    "texture_strength",
                    "texture_simplify",
                    "interior_density",
                    "min_boundary_margin_px",
                    "min_angle_deg",
                    "vertex_budget",
                    "strand_tracks",
                },
            )
            self.assertEqual(
                set(win.param_panel._bool_boxes.keys()),
                {"fill_holes", "strand_rungs", "auto_spacing"},
            )

            # Manual edit on spacing/inner-ring slider disengages smart_auto_preset cleanly
            win.param_panel._numeric_rows["outline_spacing_px"].spin.setValue(30.0)
            self.assertFalse(win.param_panel.current_params().smart_auto_preset)
            self.assertEqual(win.param_panel.preset_combo.currentIndex(), 0)

            # Switching between standard and smart_auto toggles smart_auto_preset cleanly
            std_idx = next(
                i
                for i in range(win.param_panel.preset_combo.count())
                if win.param_panel.preset_combo.itemData(i) == ("builtin", "standard")
            )
            win.param_panel.preset_combo.setCurrentIndex(std_idx)
            self.assertFalse(win.param_panel.current_params().smart_auto_preset)

            smart_idx = next(
                i
                for i in range(win.param_panel.preset_combo.count())
                if win.param_panel.preset_combo.itemData(i) == ("builtin", "smart_auto")
            )
            win.param_panel.preset_combo.setCurrentIndex(smart_idx)
            self.assertTrue(win.param_panel.current_params().smart_auto_preset)
            win.close()

    def test_real_test3_twin_pompoms_and_cross_model_broad_untextured_sheets(self) -> None:
        from mesher.alpha_envelope import _ALPHA_PREP_CACHE, _ENV_RESULT_CACHE, _GLOBAL_SDF_CACHE
        from mesher.macro_texture import _L1_CACHE, _L2_CACHE
        from mesher.pipeline import compute_document_character_scale_px

        def _mesh_stats(res):
            pts = np.asarray(res.points, dtype=np.float64)
            tris = np.asarray(res.triangles, dtype=np.int32)
            pa, pb, pc = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
            ab, bc, ca = pb - pa, pc - pb, pa - pc
            la = np.maximum(np.linalg.norm(ab, axis=1), 1e-8)
            lb = np.maximum(np.linalg.norm(bc, axis=1), 1e-8)
            lc = np.maximum(np.linalg.norm(ca, axis=1), 1e-8)
            a2 = np.abs(ab[:, 0] * (-ca[:, 1]) - ab[:, 1] * (-ca[:, 0]))
            ars = np.maximum(la, np.maximum(lb, lc)) ** 2 / np.maximum(a2, 1e-8)
            angs = np.degrees(
                np.arccos(
                    np.clip(
                        np.maximum(
                            np.sum(ab * (-ca), axis=1) / (la * lc),
                            np.maximum(
                                np.sum((-ab) * bc, axis=1) / (la * lb),
                                np.sum((-bc) * ca, axis=1) / (lb * lc),
                            ),
                        ),
                        -1.0,
                        1.0,
                    )
                )
            )
            sliv = float(np.mean((angs < 15.0) | (ars > 4.5)))
            ec: dict[tuple[int, int], int] = {}
            deg: dict[int, int] = {}
            for a, b, c in res.triangles:
                for v in (a, b, c):
                    deg[v] = deg.get(v, 0) + 1
                for u, v in ((a, b), (b, c), (c, a)):
                    k = (u, v) if u < v else (v, u)
                    ec[k] = ec.get(k, 0) + 1
            bv = {v for k, cnt in ec.items() if cnt == 1 for v in k}
            int_v = sum(1 for i in range(len(res.points)) if i not in bv)
            return sliv, max(deg.values(), default=0), int_v

        # 1. test3 twin pom-poms (ArtMesh265 图层850 vs ArtMesh262 图层853) must both keep inner core
        doc3 = Cmo3Document.load(TEST_DATA_DIR / "test3.cmo3")
        p3 = get_preset("smart_auto").with_overrides(
            character_ref_side_px=compute_document_character_scale_px(doc3)
        )
        pom_results = []
        for did in ("ArtMesh265", "ArtMesh262"):
            m = doc3.find_art_mesh(did)
            self.assertIsNotNone(m)
            assert m is not None
            res = generate_mesh(decode_art_mesh_rgba(doc3, m), p3)
            self.assertTrue(res.metrics.passed_contract)
            sliv, _md, int_v = _mesh_stats(res)
            self.assertGreaterEqual(int_v, 3, msg=f"{did} lost inner core")
            self.assertLess(sliv, 0.10)
            self.assertGreaterEqual(res.metrics.vertex_count, 18)
            self.assertLessEqual(res.metrics.vertex_count, 36)
            pom_results.append(res.metrics.vertex_count)
        self.assertLessEqual(abs(pom_results[0] - pom_results[1]), 6)

        # 2. Broad untextured sheets across test1/test2/test3: fast cold (<250ms), sparse (55..105V), no spiderweb pole
        for fname, did in (
            ("test1.cmo3", "ArtMesh151"),
            ("test2.cmo3", "ArtMesh186"),
            ("test3.cmo3", "ArtMesh144"),
        ):
            doc = Cmo3Document.load(TEST_DATA_DIR / fname)
            prm = get_preset("smart_auto").with_overrides(
                character_ref_side_px=compute_document_character_scale_px(doc)
            )
            mesh = doc.find_art_mesh(did)
            self.assertIsNotNone(mesh)
            assert mesh is not None
            rgba = decode_art_mesh_rgba(doc, mesh)
            _ENV_RESULT_CACHE.clear()
            _ALPHA_PREP_CACHE.clear()
            _GLOBAL_SDF_CACHE.clear()
            _L1_CACHE.clear()
            _L2_CACHE.clear()
            t0 = time.perf_counter()
            res = generate_mesh(rgba, prm)
            cold_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(res.metrics.passed_contract)
            sliv, md, _int_v = _mesh_stats(res)
            self.assertLess(cold_ms, 250.0, msg=f"{fname} {did} cold={cold_ms:.1f}ms")
            self.assertGreaterEqual(res.metrics.vertex_count, 55)
            self.assertLessEqual(res.metrics.vertex_count, 105)
            self.assertLessEqual(md, 10)
            self.assertLess(sliv, 0.05)

        # 3. Medium compact blush in test2 (ArtMesh184) keeps lightweight concentric structure
        doc2 = Cmo3Document.load(TEST_DATA_DIR / "test2.cmo3")
        p2 = get_preset("smart_auto").with_overrides(
            character_ref_side_px=compute_document_character_scale_px(doc2)
        )
        blush = doc2.find_art_mesh("ArtMesh184")
        self.assertIsNotNone(blush)
        assert blush is not None
        r_blush = generate_mesh(decode_art_mesh_rgba(doc2, blush), p2)
        self.assertTrue(r_blush.metrics.passed_contract)
        self.assertEqual(r_blush.metrics.auto_feature_line_count, 0)
        sl_b, md_b, _ = _mesh_stats(r_blush)
        self.assertLess(sl_b, 0.05)
        self.assertLessEqual(md_b, 10)


if __name__ == "__main__":
    unittest.main()
