"""Streamlined Umamo-grade right-hand parameter & preset panel."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mesher import (
    GUI_PRESETS,
    MeshMetrics,
    MesherParams,
    PARAM_SPEC_MAP,
    ParamSpec,
    get_preset,
)

from .state import CustomPresetStore

PRESET_DISPLAY_NAMES: dict[str, str] = {
    "smart_auto": "智能一键（全模型自适应）",
    "minimal_light": "极简轻模（低面数 / 极简芯）",
    "standard": "标准推荐（自动纹理骨线）",
    "detailed_texture": "精细纹理（双环防锯齿 + 丰富骨线）",
}

_SMART_AUTO_DISENGAGE_KEYS = frozenset(
    {"outline_spacing_px", "inner_margin_px", "interior_density", "strand_rungs"}
)


class ParamSliderRow(QWidget):
    """Synchronized QSlider + QSpinBox/QDoubleSpinBox bound to one numeric ParamSpec."""

    value_changed = Signal(str, object)
    editing_finished = Signal(str)

    def __init__(
        self,
        spec: ParamSpec,
        display_pct: bool = False,
        label_override: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.spec = spec
        self._display_pct = display_pct
        self._scale = 1
        if display_pct:
            self._scale = 100
        elif spec.dtype == "float":
            step = float(spec.step or 0.1)
            if step < 0.05:
                self._scale = 100
            elif step < 0.5:
                self._scale = 20
            else:
                self._scale = 10

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        top = QHBoxLayout()
        self.label = QLabel(label_override or spec.label)
        self.label.setToolTip(spec.description)
        top.addWidget(self.label, 1)

        if display_pct:
            self.spin: QSpinBox | QDoubleSpinBox = QSpinBox()
            self.spin.setRange(int(round(float(spec.min_val or 0.0) * 100)), int(round(float(spec.max_val or 1.0) * 100)))
            self.spin.setSingleStep(5)
            self.spin.setSuffix("%")
            self.spin.setValue(int(round(float(spec.default) * 100)))
        elif spec.dtype == "int":
            self.spin = QSpinBox()
            self.spin.setRange(int(spec.min_val or 0), int(spec.max_val or 1000))
            self.spin.setSingleStep(int(spec.step or 1))
            self.spin.setValue(int(spec.default))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(2 if self._scale >= 20 else 1)
            self.spin.setRange(float(spec.min_val or 0.0), float(spec.max_val or 100.0))
            self.spin.setSingleStep(float(spec.step or 0.1))
            self.spin.setValue(float(spec.default))

        self.spin.setFixedWidth(74)
        self.spin.setToolTip(spec.description)
        top.addWidget(self.spin)
        layout.addLayout(top)

        self.slider = QSlider(Qt.Horizontal)
        min_v = float(spec.min_val or 0)
        max_v = float(spec.max_val or 100)
        self.slider.setRange(int(round(min_v * self._scale)), int(round(max_v * self._scale)))
        self.slider.setValue(int(round(float(spec.default) * self._scale)))
        self.slider.setToolTip(spec.description)
        layout.addWidget(self.slider)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderReleased.connect(lambda: self.editing_finished.emit(self.spec.name))
        self.spin.valueChanged.connect(self._on_spin_changed)

    def _on_slider_changed(self, raw: int) -> None:
        if self._display_pct:
            self.spin.blockSignals(True)
            self.spin.setValue(int(raw))
            self.spin.blockSignals(False)
            self.value_changed.emit(self.spec.name, round(raw / 100.0, 4))
            return
        val: int | float = int(raw) if self.spec.dtype == "int" else round(raw / self._scale, 4)
        self.spin.blockSignals(True)
        self.spin.setValue(val)
        self.spin.blockSignals(False)
        self.value_changed.emit(self.spec.name, val)

    def _on_spin_changed(self, val: Any) -> None:
        if self._display_pct:
            iv = int(val)
            self.slider.blockSignals(True)
            self.slider.setValue(iv)
            self.slider.blockSignals(False)
            self.value_changed.emit(self.spec.name, round(iv / 100.0, 4))
            return
        norm = int(val) if self.spec.dtype == "int" else float(val)
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(float(norm) * self._scale)))
        self.slider.blockSignals(False)
        self.value_changed.emit(self.spec.name, norm)

    def set_value(self, value: int | float) -> None:
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        if self._display_pct:
            pct = int(round(float(value) * 100.0))
            self.spin.setValue(pct)
            self.slider.setValue(pct)
        elif self.spec.dtype == "int":
            self.spin.setValue(int(value))
            self.slider.setValue(int(value))
        else:
            self.spin.setValue(float(value))
            self.slider.setValue(int(round(float(value) * self._scale)))
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)


class ParamPanelWidget(QWidget):
    """Slimmed Umamo-grade parameter & preset panel with 2 core groups + collapsed Advanced drawer."""

    params_changed = Signal(object)  # MesherParams
    flush_preview_requested = Signal()
    apply_current_requested = Signal()
    batch_apply_requested = Signal()

    def __init__(
        self,
        preset_store: CustomPresetStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.preset_store = preset_store or CustomPresetStore()
        self._params = get_preset("smart_auto")
        self._suppress_emit = False
        self.last_edited_param: str = ""
        self._numeric_rows: dict[str, ParamSliderRow] = {}
        self._bool_boxes: dict[str, QCheckBox] = {}
        self._mode_buttons: dict[str, QPushButton] = {}
        self._selected_count = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 0)
        root.setSpacing(6)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self._content_layout = QVBoxLayout(content)
        self._content_layout.setContentsMargins(2, 2, 6, 8)
        self._content_layout.setSpacing(8)

        self._build_preset_bar()
        self._build_shell_group()
        self._build_interior_group()
        self._build_advanced_drawer()
        self._content_layout.addStretch()

        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        # Action buttons
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 2, 0, 2)
        self.apply_btn = QPushButton("应用当前预览")
        self.apply_btn.setObjectName("primaryBtn")
        self.apply_btn.clicked.connect(self.apply_current_requested.emit)
        self.batch_btn = QPushButton("应用到已选")
        self.batch_btn.setObjectName("accentBtn")
        self.batch_btn.clicked.connect(self.batch_apply_requested.emit)
        action_row.addWidget(self.apply_btn, 1)
        action_row.addWidget(self.batch_btn, 1)
        root.addLayout(action_row)

        self._build_metrics_bar(root)
        self._refresh_preset_combo(select_key="smart_auto")
        self.set_params(self._params, emit=False)

    def _add_spec_widget(
        self,
        parent_layout: QVBoxLayout,
        name: str,
        display_pct: bool = False,
        label_override: str | None = None,
    ) -> QWidget:
        spec = PARAM_SPEC_MAP[name]
        if spec.dtype in ("int", "float"):
            row = ParamSliderRow(spec, display_pct=display_pct, label_override=label_override)
            row.value_changed.connect(self._on_param_edited)
            row.editing_finished.connect(lambda _n: self.flush_preview_requested.emit())
            self._numeric_rows[name] = row
            parent_layout.addWidget(row)
            return row
        if spec.dtype == "bool":
            cb = QCheckBox(label_override or spec.label)
            cb.setToolTip(spec.description)
            cb.setChecked(bool(spec.default))
            cb.toggled.connect(lambda checked, k=name: self._on_param_edited(k, bool(checked)))
            self._bool_boxes[name] = cb
            parent_layout.addWidget(cb)
            return cb
        raise ValueError(f"Unsupported widget spec dtype: {spec.dtype}")

    def _build_preset_bar(self) -> None:
        grp = QGroupBox("预设方案")
        vl = QVBoxLayout(grp)
        vl.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("预设:"))
        self.preset_combo = QComboBox()
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self.preset_combo, 1)
        vl.addLayout(preset_row)

        btn_row = QHBoxLayout()
        self.save_preset_btn = QPushButton("保存自定义")
        self.save_preset_btn.clicked.connect(self._on_save_custom_preset)
        self.del_preset_btn = QPushButton("删除自定义")
        self.del_preset_btn.clicked.connect(self._on_delete_custom_preset)
        btn_row.addWidget(self.save_preset_btn)
        btn_row.addWidget(self.del_preset_btn)
        vl.addLayout(btn_row)

        self._content_layout.addWidget(grp)

    def _build_shell_group(self) -> None:
        grp = QGroupBox("1. 外壳控制（零切图包边）")
        vl = QVBoxLayout(grp)
        vl.setSpacing(4)
        self._add_spec_widget(vl, "alpha_threshold")
        self._add_spec_widget(vl, "outer_margin_px")
        self._add_spec_widget(vl, "inner_margin_px")
        self._add_spec_widget(vl, "outline_spacing_px")
        self._add_spec_widget(vl, "fill_holes")
        self._content_layout.addWidget(grp)

    def _build_interior_group(self) -> None:
        grp = QGroupBox("2. 内部控制（结构与骨线）")
        vl = QVBoxLayout(grp)
        vl.setSpacing(5)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)
        for m_key, m_label in (
            ("auto_texture", "自动纹理"),
            ("minimal_core", "极简芯"),
            ("uniform_fill", "均布填充"),
        ):
            btn = QPushButton(m_label)
            btn.setCheckable(True)
            btn.setToolTip(PARAM_SPEC_MAP["interior_mode"].description)
            btn.clicked.connect(lambda _chk, k=m_key: self._on_interior_mode_clicked(k))
            self._mode_btn_group.addButton(btn)
            self._mode_buttons[m_key] = btn
            mode_row.addWidget(btn, 1)
        vl.addLayout(mode_row)

        self._add_spec_widget(vl, "strand_rungs")
        self._add_spec_widget(vl, "texture_strength", display_pct=True, label_override="纹理识别强度 (0%–100%)")
        self._add_spec_widget(vl, "texture_simplify", label_override="纹理线简化度（贴合 ↔ 极简）")
        self._add_spec_widget(vl, "interior_density")
        self._content_layout.addWidget(grp)

    def _build_advanced_drawer(self) -> None:
        self._advanced_btn = QPushButton("▶ 高级设置")
        self._advanced_btn.setCheckable(True)
        self._advanced_btn.setChecked(False)
        self._advanced_btn.setStyleSheet("text-align: left; font-weight: 600; padding: 5px 8px;")
        self._advanced_btn.toggled.connect(self._on_advanced_toggled)
        self._content_layout.addWidget(self._advanced_btn)

        self._advanced_widget = QGroupBox()
        self._advanced_widget.setVisible(False)
        al = QVBoxLayout(self._advanced_widget)
        al.setSpacing(4)
        for name in (
            "auto_spacing",
            "min_boundary_margin_px",
            "min_angle_deg",
            "vertex_budget",
            "strand_tracks",
        ):
            self._add_spec_widget(al, name)
        self._content_layout.addWidget(self._advanced_widget)

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self._advanced_widget.setVisible(expanded)
        self._advanced_btn.setText("▼ 高级设置" if expanded else "▶ 高级设置")

    def _build_metrics_bar(self, parent_layout: QVBoxLayout) -> None:
        bar = QFrame()
        bar.setObjectName("metricsBar")
        vl = QVBoxLayout(bar)
        vl.setContentsMargins(8, 6, 8, 6)
        vl.setSpacing(4)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)

        def make_metric_cell(caption: str) -> tuple[QLabel, QLabel]:
            val_lbl = QLabel("—")
            val_lbl.setStyleSheet("font-weight: 700; color: #38bdf8; font-size: 12px;")
            cap_lbl = QLabel(caption)
            cap_lbl.setStyleSheet("color: #94a3b8; font-size: 10px;")
            return cap_lbl, val_lbl

        c0, self.m_verts = make_metric_cell("顶点数")
        c1, self.m_tris = make_metric_cell("三角形数")
        c2, self.m_red = make_metric_cell("自动红线")
        c3, self.m_soft = make_metric_cell("柔边覆盖")
        c4, self.m_time = make_metric_cell("耗时")

        for col, (cap, val) in enumerate(
            [
                (c0, self.m_verts),
                (c1, self.m_tris),
                (c2, self.m_red),
                (c3, self.m_soft),
                (c4, self.m_time),
            ]
        ):
            grid.addWidget(cap, 0, col)
            grid.addWidget(val, 1, col)
        vl.addLayout(grid)

        self.contract_banner = QLabel("就绪：选择部件开始实时预览")
        self.contract_banner.setWordWrap(True)
        self.contract_banner.setStyleSheet("color: #94a3b8; font-size: 11px;")
        vl.addWidget(self.contract_banner)
        parent_layout.addWidget(bar)

    def set_selected_count(self, count: int) -> None:
        self._selected_count = int(count)
        if count > 0:
            self.batch_btn.setText(f"应用到已选 ({count})")
        else:
            self.batch_btn.setText("应用到已选")

    def current_params(self) -> MesherParams:
        return self._params.with_overrides()

    def set_params(self, params: MesherParams, emit: bool = False) -> None:
        self._params = params.with_overrides()
        self._suppress_emit = True
        try:
            for name, row in self._numeric_rows.items():
                row.set_value(getattr(self._params, name))
            for name, cb in self._bool_boxes.items():
                cb.setChecked(bool(getattr(self._params, name)))
            m_btn = self._mode_buttons.get(self._params.interior_mode)
            if m_btn is not None:
                m_btn.setChecked(True)
            self._sync_dynamic_ui()
        finally:
            self._suppress_emit = False
        if emit:
            self.params_changed.emit(self.current_params())

    def _sync_dynamic_ui(self) -> None:
        out_row = self._numeric_rows.get("outline_spacing_px")
        if out_row is not None:
            out_row.setEnabled(True)
            suffix = "（自适应基准）" if self._params.auto_spacing else "（绝对 px）"
            out_row.label.setText(f"轮廓点距 (px) {suffix}")

        is_auto_tex = self._params.interior_mode == "auto_texture" and not self._params.strand_rungs
        for key in ("texture_strength", "texture_simplify"):
            row = self._numeric_rows.get(key)
            if row is not None:
                row.setEnabled(is_auto_tex)

    def _on_interior_mode_clicked(self, mode: str) -> None:
        if self._suppress_emit:
            return
        self.last_edited_param = "interior_mode"
        overrides: dict[str, Any] = {
            "interior_mode": mode,
            "topology_mode": "cdt",
            "rgb_mode": "hybrid",
        }
        if self._params.smart_auto_preset:
            overrides["smart_auto_preset"] = False
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(0)
            self.preset_combo.blockSignals(False)
        self._params = self._params.with_overrides(**overrides)
        self._sync_dynamic_ui()
        self.params_changed.emit(self.current_params())

    def _on_param_edited(self, name: str, value: Any) -> None:
        if self._suppress_emit:
            return
        self.last_edited_param = name
        overrides: dict[str, Any] = {name: value}
        if self._params.smart_auto_preset and name in _SMART_AUTO_DISENGAGE_KEYS:
            overrides["smart_auto_preset"] = False
            self.preset_combo.blockSignals(True)
            self.preset_combo.setCurrentIndex(0)
            self.preset_combo.blockSignals(False)
        self._params = self._params.with_overrides(**overrides)
        self._sync_dynamic_ui()
        self.params_changed.emit(self.current_params())

    def _refresh_preset_combo(self, select_key: str | None = None) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("— 选择预设 —", None)
        for key in GUI_PRESETS:
            self.preset_combo.addItem(PRESET_DISPLAY_NAMES.get(key, key), ("builtin", key))
        for cname in self.preset_store.list_names():
            self.preset_combo.addItem(f"[自定义] {cname}", ("custom", cname))
        if select_key is not None:
            for i in range(self.preset_combo.count()):
                data = self.preset_combo.itemData(i)
                if data == ("custom", select_key) or data == ("builtin", select_key):
                    self.preset_combo.setCurrentIndex(i)
                    break
        self.preset_combo.blockSignals(False)

    def _on_preset_selected(self, index: int) -> None:
        data = self.preset_combo.itemData(index)
        if not data:
            return
        kind, key = data
        params = get_preset(key) if kind == "builtin" else self.preset_store.get(key)
        self.set_params(params, emit=True)

    def _on_save_custom_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "保存自定义预设", "输入预设名称:")
        if not ok or not name.strip():
            return
        clean = name.strip()
        self.preset_store.save(clean, self.current_params())
        self._refresh_preset_combo(select_key=clean)

    def _on_delete_custom_preset(self) -> None:
        data = self.preset_combo.currentData()
        if not data or data[0] != "custom":
            QMessageBox.information(self, "提示", "请先在下拉框中选择一个 [自定义] 预设。")
            return
        self.preset_store.delete(data[1])
        self._refresh_preset_combo()

    def update_metrics(self, metrics: MeshMetrics | None, error_msg: str = "") -> None:
        if metrics is None:
            self.m_verts.setText("—")
            self.m_tris.setText("—")
            self.m_red.setText("—")
            self.m_soft.setText("—")
            self.m_time.setText("—")
            if error_msg:
                self.contract_banner.setText(f"⚠ {error_msg}")
                self.contract_banner.setStyleSheet("color: #f87171; font-size: 11px;")
            else:
                self.contract_banner.setText("就绪：选择部件开始实时预览")
                self.contract_banner.setStyleSheet("color: #94a3b8; font-size: 11px;")
            return

        self.m_verts.setText(str(metrics.vertex_count))
        self.m_tris.setText(str(metrics.triangle_count))
        self.m_red.setText(str(metrics.auto_feature_line_count))
        self.m_soft.setText(f"{metrics.soft_alpha_coverage_ratio * 100.0:.1f}%")
        self.m_time.setText(f"{metrics.elapsed_ms:.1f} ms")

        if error_msg or not metrics.is_geometrically_valid:
            msg = error_msg or "; ".join(metrics.contract_failures) or "几何校验失败"
            self.contract_banner.setText(f"⚠ 未更新预览（已保留原网）: {msg}")
            self.contract_banner.setStyleSheet("color: #f87171; font-size: 11px;")
        elif not metrics.passed_contract or metrics.has_low_soft_coverage:
            soft_pct = metrics.soft_alpha_coverage_ratio * 100.0
            self.contract_banner.setText(
                f"⚠ 柔边覆盖 {soft_pct:.1f}%，可调低 Alpha 阈值或加大外扩包边"
            )
            self.contract_banner.setStyleSheet("color: #fbbf24; font-size: 11px;")
        else:
            mode_tag = "细长横档" if self._params.strand_rungs else (
                "自动纹理" if self._params.interior_mode == "auto_texture"
                else ("极简芯" if self._params.interior_mode == "minimal_core" else "均布填充")
            )
            fb = f" [回退:{metrics.fallback_stage}]" if metrics.fallback_stage != "none" else ""
            self.contract_banner.setText(
                f"✓ 零切图通过 | 覆盖 {metrics.soft_alpha_coverage_ratio * 100.0:.1f}% | {mode_tag}{fb}"
            )
            self.contract_banner.setStyleSheet("color: #34d399; font-size: 11px;")
