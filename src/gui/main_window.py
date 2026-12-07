"""Single-window main UI orchestrating toolbar, layer tree, OpenGL viewport, and param panel."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThreadPool, QTimer, Qt
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QUndoStack
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QSplitter,
    QStatusBar,
    QToolBar,
)

from cmo3_io import ArtMeshInfo, Cmo3Document, SafetyOverwriteError
from mesher import MeshContractError, MeshResult, MesherParams, generate_mesh

from .commands import (
    BatchReplaceMeshCommand,
    ReplaceMeshCommand,
    RestoreOriginalMeshCommand,
)
from .layer_tree import LayerTreeWidget
from .param_panel import ParamPanelWidget
from .review_dialog import BatchReviewDialog
from .state import CustomPresetStore, MeshSnapshot, ProjectState
from .viewport import FullModelViewport
from .workers import (
    BatchMeshWorker,
    MeshPreviewWorker,
    PreviewGenerationTracker,
    TextureDecodeWorker,
    TextureLruCache,
)


class MainWindow(QMainWindow):
    """Main application window for CMO3 Auto-Mesher."""

    def __init__(
        self,
        preset_store: CustomPresetStore | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("CMO3 Auto-Mesher — Live2D 整图上下文自动布点工具")
        self.resize(1500, 920)

        self.state = ProjectState()
        self.undo_stack = QUndoStack(self)
        self.texture_cache = TextureLruCache(max_bytes=512 * 1024 * 1024)
        self._gen_tracker = PreviewGenerationTracker()
        self._decode_epoch = 0
        self._active_guid: str = ""
        self._latest_valid_preview: tuple[str, MeshResult] | None = None
        self._active_batch_cancel: threading.Event | None = None
        self._active_workers: set[object] = set()
        self._in_flight_worker: MeshPreviewWorker | None = None
        self._preview_in_flight = False
        self._preview_pending = False
        self._review_dialog: BatchReviewDialog | None = None

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(50)
        self._preview_timer.timeout.connect(self._launch_preview_worker)

        self._build_ui(preset_store)
        init_p = self.param_panel.current_params()
        self._last_interior_mode = str(init_p.interior_mode)
        self._last_texture_strength = float(init_p.texture_strength)
        self.viewport.set_texture_cache(self.texture_cache)
        self._build_toolbar()
        self._connect_signals()
        self._update_action_states()

    def _build_ui(self, preset_store: CustomPresetStore | None) -> None:
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.setHandleWidth(4)
        splitter.setChildrenCollapsible(False)
        self.layer_tree = LayerTreeWidget(splitter)
        self.layer_tree.setMinimumWidth(240)

        self.viewport = FullModelViewport(splitter)
        self.viewport.setMinimumWidth(420)

        self.param_panel = ParamPanelWidget(preset_store=preset_store, parent=splitter)
        self.param_panel.setMinimumWidth(330)

        splitter.addWidget(self.layer_tree)
        splitter.addWidget(self.viewport)
        splitter.addWidget(self.param_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([300, 840, 360])

        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("就绪：点击“打开 .cmo3”加载模型")

    def _build_toolbar(self) -> None:
        tb = QToolBar("主工具栏", self)
        tb.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, tb)

        self.act_open = QAction("打开 .cmo3", self)
        self.act_open.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open.triggered.connect(self.open_file_dialog)
        tb.addAction(self.act_open)

        self.act_export = QAction("另存导出 .cmo3", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_export.triggered.connect(self.export_file_dialog)
        tb.addAction(self.act_export)

        tb.addSeparator()

        self.act_undo = self.undo_stack.createUndoAction(self, "撤销")
        self.act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        tb.addAction(self.act_undo)

        self.act_redo = self.undo_stack.createRedoAction(self, "重做")
        self.act_redo.setShortcut(QKeySequence("Ctrl+Y"))
        tb.addAction(self.act_redo)

        self.act_restore = QAction("还原原始网格", self)
        self.act_restore.triggered.connect(self.restore_current_original)
        tb.addAction(self.act_restore)

        tb.addSeparator()

        self.act_global_grid = QAction("全局参考网格", self)
        self.act_global_grid.setCheckable(True)
        self.act_global_grid.setChecked(False)
        self.act_global_grid.toggled.connect(self.viewport.set_global_wireframe)
        tb.addAction(self.act_global_grid)

        self.act_fit = QAction("适应画布 (F)", self)
        self.act_fit.setShortcut(QKeySequence("F"))
        self.act_fit.triggered.connect(self.viewport.fit_to_model)
        tb.addAction(self.act_fit)

        self.act_focus = QAction("聚焦部件 (Z)", self)
        self.act_focus.setShortcut(QKeySequence("Z"))
        self.act_focus.triggered.connect(self._focus_active_mesh)
        tb.addAction(self.act_focus)

        tb.addSeparator()

        self.act_draw_guide = QAction("绘制引导线 (G)", self)
        self.act_draw_guide.setCheckable(True)
        self.act_draw_guide.setShortcut(QKeySequence("G"))
        self.act_draw_guide.toggled.connect(self.viewport.set_guide_draw_mode)
        tb.addAction(self.act_draw_guide)

        self.act_clear_guide = QAction("清除当前引导线", self)
        self.act_clear_guide.triggered.connect(self.viewport.clear_active_guide_lines)
        tb.addAction(self.act_clear_guide)

        tb.addSeparator()

        self.act_auto_default = QAction("按照预设一键布点", self)
        self.act_auto_default.setToolTip(
            "按照右侧当前所选预设，仅批量处理当前可见、未绑定保护且仍为原始 4 顶点方块的默认图层（跳过已手动应用或绘引导线图层，支持 Ctrl+Z 整批撤销）"
        )
        self.act_auto_default.triggered.connect(self.batch_apply_default_meshes)
        tb.addAction(self.act_auto_default)

    def _connect_signals(self) -> None:
        self.layer_tree.selection_state_changed.connect(self._on_selection_state_changed)
        self.layer_tree.visibility_toggled.connect(self._on_visibility_toggled)
        self.layer_tree.batch_apply_requested.connect(self.batch_apply_selected)

        self.viewport.mesh_picked.connect(self.layer_tree.select_guid)
        self.viewport.guide_lines_changed.connect(self._on_guide_lines_changed)
        self.viewport.feature_line_deleted.connect(self._on_feature_line_deleted)
        self.viewport.restore_features_requested.connect(self._on_restore_features_requested)
        self.viewport.global_wireframe_toggled.connect(self._sync_global_grid_action)
        self.viewport.guide_mode_toggled.connect(self._sync_guide_draw_action)

        self.param_panel.params_changed.connect(self._on_params_changed)
        self.param_panel.flush_preview_requested.connect(lambda: self.schedule_preview(delay_ms=0))
        self.param_panel.apply_current_requested.connect(self.apply_current_preview)
        self.param_panel.batch_apply_requested.connect(self.batch_apply_selected)

    def _sync_global_grid_action(self, checked: bool) -> None:
        if self.act_global_grid.isChecked() != checked:
            self.act_global_grid.blockSignals(True)
            self.act_global_grid.setChecked(checked)
            self.act_global_grid.blockSignals(False)

    def _sync_guide_draw_action(self, checked: bool) -> None:
        if self.act_draw_guide.isChecked() != checked:
            self.act_draw_guide.blockSignals(True)
            self.act_draw_guide.setChecked(checked)
            self.act_draw_guide.blockSignals(False)

    def _current_params_with_scale(self) -> MesherParams:
        params = self.param_panel.current_params()
        if self.state.character_ref_side_px > 0.0 and params.character_ref_side_px <= 0.0:
            params = params.with_overrides(character_ref_side_px=self.state.character_ref_side_px)
        return params

    def _focus_active_mesh(self) -> None:
        if self._active_guid:
            self.viewport.focus_on_mesh(self._active_guid)

    def _update_action_states(self) -> None:
        has_doc = self.state.doc is not None
        has_active = has_doc and bool(self._active_guid)
        self.act_export.setEnabled(has_doc)
        self.act_restore.setEnabled(has_active and self._active_guid in self.state.modified_guids)
        self.act_fit.setEnabled(has_doc)
        self.act_focus.setEnabled(has_active)
        self.act_draw_guide.setEnabled(has_active)
        self.act_clear_guide.setEnabled(has_active)
        self.act_auto_default.setEnabled(has_doc)
        self.param_panel.apply_btn.setEnabled(has_active)
        self.param_panel.batch_btn.setEnabled(has_doc and bool(self.layer_tree.get_selected_mesh_guids()))

    # ---- Document loading & export ----

    def open_file_dialog(self) -> None:
        start_dir = str(self.state.doc.source_path.parent) if self.state.doc and self.state.doc.source_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开 Live2D 工程文件",
            start_dir,
            "Cubism Model (*.cmo3);;All Files (*)",
        )
        if path:
            self.load_cmo3(Path(path))

    def load_cmo3(self, path: Path) -> None:
        try:
            doc = Cmo3Document.load(path)
        except Exception as exc:
            QMessageBox.critical(self, "打开失败", f"无法解析 .cmo3 文件:\n{exc}")
            return

        self._decode_epoch += 1
        self._gen_tracker.invalidate()
        self._preview_timer.stop()
        self._in_flight_worker = None
        self._preview_in_flight = False
        self._preview_pending = False
        self.viewport.set_computing(False)
        self._active_guid = ""
        self._latest_valid_preview = None
        if self._review_dialog is not None:
            self._review_dialog.close()
        self.texture_cache.clear()
        from mesher.alpha_envelope import clear_alpha_envelope_caches
        from mesher.macro_texture import clear_macro_texture_caches

        clear_alpha_envelope_caches()
        clear_macro_texture_caches()
        self.undo_stack.clear()

        self.state.load_document(doc)
        self.layer_tree.populate(self.state)
        self.viewport.set_state(self.state)
        self.param_panel.update_metrics(None)

        self.setWindowTitle(f"CMO3 Auto-Mesher — {path.name}")
        self.statusBar().showMessage(
            f"已加载 {path.name}（{len(doc.parts)} Part / {len(doc.art_meshes)} ArtMesh，正在后台懒解码贴图...）"
        )
        self._start_lazy_texture_decode()
        if doc.art_meshes:
            # Select first visible mesh in render order for immediate preview
            first_mesh = next(
                (m for m in reversed(self.state.render_order) if self.state.is_mesh_visible(m.guid_uuid)),
                doc.art_meshes[0],
            )
            self.layer_tree.select_guid(first_mesh.guid_uuid)
        self._update_action_states()

    def _start_lazy_texture_decode(self) -> None:
        if self.state.doc is None:
            return
        seen: set[str] = set()
        paths: list[str] = []
        # Decode visible layers first (back-to-front order)
        for m in self.state.render_order:
            if m.uv_frame and m.uv_frame.image_path and m.uv_frame.image_path not in seen:
                seen.add(m.uv_frame.image_path)
                paths.append(m.uv_frame.image_path)
        if not paths:
            return
        epoch = self._decode_epoch
        worker = TextureDecodeWorker(
            archive=self.state.doc.archive,
            image_paths=paths,
            cache=self.texture_cache,
            epoch=epoch,
            is_epoch_active=lambda ep: ep == self._decode_epoch,
            should_yield=lambda: self._preview_in_flight,
        )
        self._active_workers.add(worker)
        worker.signals.texture_ready.connect(self._on_texture_decoded)
        worker.signals.finished.connect(lambda ep, w=worker: self._on_textures_finished(ep, w))
        QThreadPool.globalInstance().start(worker)

    def _on_texture_decoded(self, epoch: int, image_path: str, w: int, h: int, rgba_bytes: bytes) -> None:
        if epoch != self._decode_epoch:
            return
        self.viewport.enqueue_texture_upload(image_path, w, h, rgba_bytes)

    def _on_textures_finished(self, epoch: int, worker: object | None = None) -> None:
        if worker is not None:
            self._active_workers.discard(worker)
        if epoch != self._decode_epoch or self.state.doc is None:
            return
        self.statusBar().showMessage(
            f"贴图懒解码完成 | 已修改 {len(self.state.modified_guids)} 个部件",
            4000,
        )

    def export_file_dialog(self) -> None:
        if self.state.doc is None:
            return
        src = self.state.doc.source_path
        default_path = (
            str(src.with_name(f"{src.stem}_meshed.cmo3"))
            if src is not None
            else "exported_meshed.cmo3"
        )
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "另存导出 .cmo3（禁止覆写源文件）",
            default_path,
            "Cubism Model (*.cmo3)",
        )
        if not out_str:
            return
        out_path = Path(out_str)
        try:
            saved = self.state.doc.save(out_path)
        except SafetyOverwriteError as exc:
            QMessageBox.warning(self, "禁止覆写源文件", str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", f"保存 .cmo3 失败:\n{exc}")
            return
        self.statusBar().showMessage(f"导出成功: {saved}（已修改 {len(self.state.modified_guids)} 个部件）")
        QMessageBox.information(
            self,
            "导出完成",
            f"已安全另存为:\n{saved}\n\n共替换 {len(self.state.modified_guids)} 个 ArtMesh。",
        )

    # ---- Selection, parameter changes, and 50 ms debounced preview ----

    def _on_selection_state_changed(self, active_guid: str, guids: list[str]) -> None:
        prev_active = self._active_guid
        self._active_guid = active_guid
        self.param_panel.set_selected_count(len(guids))
        self.viewport.set_selection(active_guid, guids)
        self._update_action_states()
        if active_guid != prev_active:
            self._latest_valid_preview = None
            self.viewport.set_preview_result(active_guid, None)
            if active_guid:
                self.schedule_preview()
            else:
                self.param_panel.update_metrics(None)

    def _on_visibility_toggled(self, updates: list[tuple[str, bool]]) -> None:
        self.viewport._global_wire_dirty = True
        self.viewport.invalidate_base_cache()
        self.viewport.update()

    def _on_params_changed(self, params: MesherParams) -> None:
        if params.interior_mode == "auto_texture" and (
            self._last_interior_mode != "auto_texture"
            or (self._last_texture_strength <= 0.01 and float(params.texture_strength) > 0.01)
        ):
            self.viewport.set_show_rgb_features(True)
        self._last_interior_mode = str(params.interior_mode)
        self._last_texture_strength = float(params.texture_strength)
        delay = 150 if self.param_panel.last_edited_param in ("texture_strength", "alpha_threshold") else 55
        self.schedule_preview(delay_ms=delay)

    def _on_guide_lines_changed(self, guid: str, _lines: list) -> None:
        self.layer_tree.refresh_mesh_item(guid)
        if guid == self._active_guid:
            self.schedule_preview()

    def _on_feature_line_deleted(self, guid: str, feature_id: str) -> None:
        self.state.add_excluded_feature(guid, feature_id)
        self.statusBar().showMessage(f"已剔除自动红线 {feature_id}，正在重新桥接...", 3000)
        if guid == self._active_guid:
            self.schedule_preview()

    def _on_restore_features_requested(self, guid: str) -> None:
        self.state.clear_excluded_features(guid)
        self.statusBar().showMessage("已恢复当前图层全部自动红线", 3000)
        if guid == self._active_guid:
            self.schedule_preview()

    def schedule_preview(self, delay_ms: int | None = None) -> None:
        self._gen_tracker.invalidate()
        self._preview_timer.stop()
        if self.state.doc is None or not self._active_guid:
            return
        ms = 55 if delay_ms is None else max(0, int(delay_ms))
        if ms == 0:
            self._launch_preview_worker()
        else:
            self._preview_timer.setInterval(ms)
            self._preview_timer.start()

    def _launch_preview_worker(self) -> None:
        if self.state.doc is None or not self._active_guid:
            self._preview_pending = False
            self.viewport.set_computing(False)
            return
        if self._preview_in_flight:
            self._preview_pending = True
            return
        try:
            mesh = self.state.mesh_by_guid.get(self._active_guid)
            if mesh is None or mesh.uv_frame is None:
                msg = "该部件缺少有效的 UV/纹理帧信息"
                self.viewport.set_computing(False)
                self.param_panel.update_metrics(None, msg)
                self.statusBar().showMessage(f"预览跳过: {msg}", 5000)
                return
            decoded = self.texture_cache.get_or_decode(self.state.doc.archive, mesh.uv_frame.image_path)
            if decoded is None:
                msg = f"未找到纹理资源: {mesh.uv_frame.image_path}"
                self.viewport.set_computing(False)
                self.param_panel.update_metrics(None, msg)
                self.statusBar().showMessage(f"预览跳过: {msg}", 5000)
                return
            _w, _h, rgba = decoded
            gen_id = self._gen_tracker.next_id()
            params = self._current_params_with_scale()
            guides = self.state.get_guide_lines(mesh.guid_uuid)
            excl = self.state.get_excluded_features(mesh.guid_uuid)
            worker = MeshPreviewWorker(
                gen_id=gen_id,
                guid=mesh.guid_uuid,
                rgba=rgba,
                params=params,
                guide_lines=guides,
                tracker=self._gen_tracker,
                excluded_feature_ids=sorted(excl),
            )
            self._active_workers.add(worker)
            worker.signals.result_ready.connect(self._on_preview_ready)
            worker.signals.result_failed.connect(self._on_preview_failed)
            worker.signals.finished.connect(
                lambda gid, mguid, w=worker: self._on_preview_worker_finished(gid, mguid, w)
            )
            self._in_flight_worker = worker
            self._preview_in_flight = True
            self._preview_pending = False
            self.viewport.set_computing(True)
            self.statusBar().showMessage("正在计算网格预览...")
            QThreadPool.globalInstance().start(worker)
        except Exception as exc:
            self._in_flight_worker = None
            self._preview_in_flight = False
            self._preview_pending = False
            self.viewport.set_computing(False)
            err = f"{type(exc).__name__}: {exc}"
            self.param_panel.update_metrics(None, err)
            self.statusBar().showMessage(f"预览异常: {err}", 5000)

    def _on_preview_ready(
        self,
        gen_id: int,
        guid: str,
        result: MeshResult,
    ) -> None:
        is_current = self._gen_tracker.is_current(gen_id) and guid == self._active_guid
        if is_current:
            self._latest_valid_preview = (guid, result)
            self.state.preview_results[guid] = result
            self.viewport.set_preview_result(guid, result)
            self.param_panel.update_metrics(result.metrics)
            if not result.metrics.passed_contract or result.metrics.has_low_soft_coverage:
                self.statusBar().showMessage(
                    f"预览完成（⚠ 柔边覆盖 {result.metrics.soft_alpha_coverage_ratio * 100.0:.1f}%，可调低 Alpha 阈值或加大外扩包边）",
                    5000,
                )
            else:
                self.statusBar().showMessage(
                    f"预览完成: {result.metrics.elapsed_ms:.0f} ms | 顶点 {result.metrics.vertex_count} | 自动红线 {result.metrics.auto_feature_line_count} 条",
                    3000,
                )

    def _on_preview_failed(
        self,
        gen_id: int,
        guid: str,
        error_msg: str,
        failed_res: MeshResult | None,
    ) -> None:
        is_current = guid == self._active_guid and (
            self._gen_tracker.is_current(gen_id)
            or (not self._preview_pending and not self._preview_timer.isActive())
        )
        if is_current:
            if self._latest_valid_preview and self._latest_valid_preview[0] == guid:
                self._latest_valid_preview = None
            self.viewport.set_preview_result(guid, None)
            metrics = failed_res.metrics if failed_res is not None else None
            self.param_panel.update_metrics(metrics, error_msg)
            self.statusBar().showMessage(f"预览生成失败（原网格保持不变）: {error_msg}", 5000)

    def _on_preview_worker_finished(
        self,
        _gen_id: int,
        _guid: str,
        worker: object,
    ) -> None:
        self._active_workers.discard(worker)
        if worker is self._in_flight_worker:
            self._in_flight_worker = None
            self._preview_in_flight = False
        if self._preview_pending and self.state.doc is not None and self._active_guid:
            self._preview_pending = False
            self._launch_preview_worker()
            return
        if not self._preview_in_flight and not self._preview_timer.isActive():
            self.viewport.set_computing(False)

    # ---- Applying, restoring, and batching ----

    def _refresh_after_mesh_mutation(self, guids: list[str]) -> None:
        for guid in guids:
            self.layer_tree.refresh_mesh_item(guid)
            self.viewport.invalidate_mesh_geometry(guid)
        self._update_action_states()

    def apply_current_preview(self) -> None:
        if self.state.doc is None or not self._active_guid:
            return
        mesh = self.state.mesh_by_guid.get(self._active_guid)
        if mesh is None or mesh.uv_frame is None:
            return

        allow_bound = False
        if mesh.binding_guard.is_bound:
            ans = QMessageBox.warning(
                self,
                "已绑定部件保护提醒",
                f"部件「{mesh.name or mesh.drawable_id}」存在绑定依赖（{', '.join(mesh.binding_guard.reasons)}）。\n"
                "替换网格将改变顶点数并重置关键形变位置。确定继续吗？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            allow_bound = True

        result: MeshResult | None = None
        if self._latest_valid_preview and self._latest_valid_preview[0] == mesh.guid_uuid:
            result = self._latest_valid_preview[1]
        else:
            QMessageBox.information(self, "请稍候", "当前部件的预览尚未完成，请等待预览生成后再应用。")
            return

        try:
            before, after = self.state.apply_mesh_result(mesh, result, allow_bound=allow_bound)
        except MeshContractError as exc:
            QMessageBox.warning(self, "契约校验未通过", str(exc))
            return
        except Exception as exc:
            QMessageBox.critical(self, "应用失败", str(exc))
            return

        cmd = ReplaceMeshCommand(
            state=self.state,
            mesh_info=mesh,
            before=before,
            after=after,
            allow_bound=True,
            already_applied=True,
            on_changed=self._refresh_after_mesh_mutation,
        )
        self.undo_stack.push(cmd)
        self.statusBar().showMessage(
            f"已应用到 {mesh.name or mesh.drawable_id}（{result.metrics.vertex_count} 顶点 / {result.metrics.triangle_count} 三角形）",
            4000,
        )

    def restore_current_original(self) -> None:
        if self.state.doc is None or not self._active_guid:
            return
        mesh = self.state.mesh_by_guid.get(self._active_guid)
        orig = self.state.original_snapshots.get(self._active_guid)
        if mesh is None or orig is None:
            return
        before = MeshSnapshot.from_art_mesh(mesh)
        if before == orig:
            return
        cmd = RestoreOriginalMeshCommand(
            state=self.state,
            mesh_info=mesh,
            before=before,
            original=orig,
            on_changed=self._refresh_after_mesh_mutation,
        )
        self.undo_stack.push(cmd)
        self.viewport.set_preview_result(mesh.guid_uuid, None)
        self.statusBar().showMessage(f"已还原 {mesh.name or mesh.drawable_id} 的原始网格", 4000)

    def get_default_unmodified_mesh_guids(self) -> list[str]:
        """Return GUIDs of visible, unbound, unguided meshes still in original 4-vert/2-tri quad form."""
        if self.state.doc is None:
            return []
        result_guids: list[str] = []
        for m in self.state.doc.art_meshes:
            guid = m.guid_uuid
            if not guid or m.uv_frame is None:
                continue
            if not self.state.is_mesh_visible(guid):
                continue
            if m.binding_guard.is_bound:
                continue
            if guid in self.state.modified_guids:
                continue
            if self.state.get_guide_lines(guid):
                continue
            if m.vertex_count == 4 and m.triangle_count == 2:
                result_guids.append(guid)
        return result_guids

    def _jump_to_mesh(self, guid: str) -> None:
        if not guid or guid not in self.state.mesh_by_guid:
            return
        self.layer_tree.select_guid(guid)
        self.viewport.focus_on_mesh(guid)

    def _show_review_dialog(
        self,
        title: str,
        succeeded_count: int,
        review_items: list[tuple[str, str, str]],
        failed_items: list[tuple[str, str, str]],
    ) -> None:
        if self._review_dialog is None:
            self._review_dialog = BatchReviewDialog(self)
            self._review_dialog.mesh_selected.connect(self._jump_to_mesh)
        self._review_dialog.set_report(title, succeeded_count, review_items, failed_items)
        self._review_dialog.show()
        self._review_dialog.raise_()

    def batch_apply_default_meshes(self) -> None:
        if self.state.doc is None:
            return
        guids = self.get_default_unmodified_mesh_guids()
        if not guids:
            QMessageBox.information(
                self,
                "按照预设一键布点",
                "当前没有符合条件的未修改默认 4 点层（可能均已布点、含引导线、不可见或已绑定保护）。",
            )
            return
        target_meshes = [
            self.state.mesh_by_guid[g]
            for g in guids
            if g in self.state.mesh_by_guid and self.state.mesh_by_guid[g].uv_frame is not None
        ]
        if target_meshes:
            self._run_batch_meshes(target_meshes, allow_bound=False, title="按照预设一键布点 — 结果复查")

    def batch_apply_selected(self) -> None:
        if self.state.doc is None:
            return
        guids = self.layer_tree.get_selected_mesh_guids()
        if not guids:
            return

        selected_meshes = [
            self.state.mesh_by_guid[g]
            for g in guids
            if g in self.state.mesh_by_guid and self.state.mesh_by_guid[g].uv_frame is not None
        ]
        if not selected_meshes:
            return

        bound_meshes = [m for m in selected_meshes if m.binding_guard.is_bound]
        allow_bound = False
        if bound_meshes:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Warning)
            box.setWindowTitle("批量应用 — 检测到已绑定部件")
            box.setText(f"选中部件中有 {len(bound_meshes)} 个已绑定关键帧/BS/胶水，建议跳过以避免破坏绑定。")
            skip_btn = box.addButton("跳过已绑定部件（推荐）", QMessageBox.AcceptRole)
            force_btn = box.addButton("全部强制覆盖", QMessageBox.DestructiveRole)
            cancel_btn = box.addButton("取消", QMessageBox.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked == cancel_btn:
                return
            if clicked == skip_btn:
                selected_meshes = [m for m in selected_meshes if not m.binding_guard.is_bound]
            elif clicked == force_btn:
                allow_bound = True

        if not selected_meshes:
            QMessageBox.information(self, "提示", "没有可批量应用的未绑定部件。")
            return

        self._run_batch_meshes(selected_meshes, allow_bound=allow_bound, title="批量应用 — 结果复查")

    def _run_batch_meshes(
        self,
        selected_meshes: list[ArtMeshInfo],
        allow_bound: bool,
        title: str,
    ) -> None:
        assert self.state.doc is not None
        tasks: list[tuple[ArtMeshInfo, list[list[tuple[float, float]]], set[str]]] = []
        decode_errors: list[tuple[str, str, str]] = []
        for m in selected_meshes:
            if m.uv_frame is None:
                decode_errors.append((m.guid_uuid, m.name or m.drawable_id, "缺少贴图引用"))
                continue
            tasks.append((
                m,
                self.state.get_guide_lines(m.guid_uuid),
                self.state.get_excluded_features(m.guid_uuid),
            ))

        if not tasks:
            QMessageBox.warning(self, "批量应用失败", "目标部件均无法解码贴图。")
            return

        cancel_event = threading.Event()
        self._active_batch_cancel = cancel_event
        progress = QProgressDialog("正在批量生成网格...", "取消", 0, len(tasks), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.canceled.connect(cancel_event.set)

        worker = BatchMeshWorker(
            tasks=tasks,
            params=self._current_params_with_scale(),
            archive=self.state.doc.archive,
            texture_cache=self.texture_cache,
            cancel_event=cancel_event,
        )
        self._active_workers.add(worker)

        def on_progress(done: int, total: int, label: str) -> None:
            progress.setValue(done)
            progress.setLabelText(f"正在生成 ({done}/{total}): {label}")

        def on_finished(succeeded: list, review_items: list, failed: list) -> None:
            self._active_workers.discard(worker)
            progress.close()
            self._active_batch_cancel = None
            all_failed: list[tuple[str, str, str]] = list(decode_errors) + list(failed)
            committed_entries: list[tuple[ArtMeshInfo, MeshSnapshot, MeshSnapshot]] = []
            applied_guids: set[str] = set()
            for m, res in succeeded:
                try:
                    before, after = self.state.apply_mesh_result(m, res, allow_bound=allow_bound)
                    committed_entries.append((m, before, after))
                    applied_guids.add(m.guid_uuid)
                    if m.guid_uuid == self._active_guid:
                        self._latest_valid_preview = (m.guid_uuid, res)
                        self.viewport.set_preview_result(m.guid_uuid, res)
                        self.param_panel.update_metrics(res.metrics)
                except Exception as exc:
                    all_failed.append((m.guid_uuid, m.name or m.drawable_id, str(exc)))

            kept_reviews = [item for item in review_items if item[0] in applied_guids]

            if committed_entries:
                cmd = BatchReplaceMeshCommand(
                    state=self.state,
                    entries=committed_entries,
                    allow_bound=True,
                    already_applied=True,
                    on_changed=self._refresh_after_mesh_mutation,
                )
                self.undo_stack.push(cmd)
                self.param_panel.set_selected_count(len(self.layer_tree.get_selected_mesh_guids()))
                self.viewport.update()

            summary = f"批量完成：已应用 {len(committed_entries)} 个"
            if kept_reviews:
                summary += f"，建议复查 {len(kept_reviews)} 个"
            if all_failed:
                summary += f"，失败 {len(all_failed)} 个"
            self.statusBar().showMessage(summary, 6000)

            if kept_reviews or all_failed:
                self._show_review_dialog(title, len(committed_entries), kept_reviews, all_failed)

        worker.signals.progress.connect(on_progress)
        worker.signals.finished.connect(on_finished)
        QThreadPool.globalInstance().start(worker)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._decode_epoch += 1
        self._gen_tracker.invalidate()
        self._preview_timer.stop()
        if self._review_dialog is not None:
            self._review_dialog.close()
        if self._active_batch_cancel is not None:
            self._active_batch_cancel.set()
        QThreadPool.globalInstance().waitForDone(1500)
        super().closeEvent(event)
