"""OpenGL full-model context viewport with Alpha hit-test picking, Solo/Dim, and red-line deletion."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from typing import TYPE_CHECKING, Sequence

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtOpenGL import (
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cmo3_io import ArtMeshInfo
from mesher import MeshResult

from .state import ProjectState

if TYPE_CHECKING:
    from .workers import TextureLruCache

_TEX_VERT_SRC = """
#version 120
attribute vec2 a_pos;
attribute vec2 a_uv;
uniform mat4 u_mvp;
varying vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = u_mvp * vec4(a_pos, 0.0, 1.0);
}
"""

_TEX_FRAG_SRC = """
#version 120
uniform sampler2D u_tex;
uniform float u_opacity;
uniform vec4 u_multiply;
uniform vec4 u_screen;
uniform float u_dim;
uniform int u_blend_mode;
uniform float u_alpha_cutoff;
varying vec2 v_uv;
void main() {
    if (v_uv.x < 0.0 || v_uv.x > 1.0 || v_uv.y < 0.0 || v_uv.y > 1.0) {
        discard;
    }
    vec4 tex = texture2D(u_tex, v_uv);
    float a = tex.a * u_opacity;
    if (a <= u_alpha_cutoff) {
        discard;
    }
    vec3 rgb = tex.rgb * u_multiply.rgb;
    rgb = 1.0 - (1.0 - rgb) * (1.0 - u_screen.rgb);
    rgb *= u_dim;
    if (u_blend_mode == 1) {
        vec3 m = mix(vec3(1.0), rgb, a);
        gl_FragColor = vec4(m, a);
    } else {
        gl_FragColor = vec4(rgb, a);
    }
}
"""

_FLAT_VERT_SRC = """
#version 120
attribute vec2 a_pos;
uniform mat4 u_mvp;
uniform float u_point_size;
void main() {
    gl_PointSize = u_point_size;
    gl_Position = u_mvp * vec4(a_pos, 0.0, 1.0);
}
"""

_FLAT_FRAG_SRC = """
#version 120
uniform vec4 u_color;
void main() {
    gl_FragColor = u_color;
}
"""


def _build_ortho_mvp(
    cam_x: float,
    cam_y: float,
    zoom: float,
    width: float,
    height: float,
) -> np.ndarray:
    """Return column-major 4x4 MVP matrix for Y-down canvas coordinates."""
    w = max(1.0, width)
    h = max(1.0, height)
    half_w = w / (2.0 * max(1e-5, zoom))
    half_h = h / (2.0 * max(1e-5, zoom))
    left, right = cam_x - half_w, cam_x + half_w
    top, bottom = cam_y - half_h, cam_y + half_h

    sx = 2.0 / (right - left)
    sy = 2.0 / (top - bottom)
    tx = -(right + left) / (right - left)
    ty = -(top + bottom) / (top - bottom)
    return np.array(
        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [tx, ty, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _point_in_triangle(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    v0x, v0y = cx - ax, cy - ay
    v1x, v1y = bx - ax, by - ay
    v2x, v2y = px - ax, py - ay
    dot00 = v0x * v0x + v0y * v0y
    dot01 = v0x * v1x + v0y * v1y
    dot02 = v0x * v2x + v0y * v2y
    dot11 = v1x * v1x + v1y * v1y
    dot12 = v1x * v2x + v1y * v2y
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-12:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0002


def _point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _mesh_to_tri_arrays(
    mesh: ArtMeshInfo,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build interleaved triangle vertices `(pos_xy, raster_uv)` and wireframe edges."""
    n_pts = len(mesh.positions)
    n_idx = (len(mesh.indices) // 3) * 3
    if n_pts < 3 or n_idx < 3 or len(mesh.uvs) != n_pts:
        empty2 = np.zeros((0, 2), dtype=np.float32)
        return empty2, empty2, empty2

    pos = np.asarray(mesh.positions, dtype=np.float32)
    uvf = mesh.uv_frame
    if uvf is not None:
        raster_uvs = np.asarray(
            [uvf.stored_uv_to_raster_uv_pt(u, v) for u, v in mesh.uvs],
            dtype=np.float32,
        )
    else:
        raster_uvs = np.asarray(mesh.uvs, dtype=np.float32)

    idx = np.asarray(mesh.indices[:n_idx], dtype=np.int32).reshape(-1, 3)
    valid = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < n_pts)
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < n_pts)
        & (idx[:, 2] >= 0)
        & (idx[:, 2] < n_pts)
    )
    idx = idx[valid]
    if len(idx) == 0:
        empty2 = np.zeros((0, 2), dtype=np.float32)
        return empty2, empty2, empty2

    tri_pos = pos[idx].reshape(-1, 2)
    tri_uv = raster_uvs[idx].reshape(-1, 2)

    e0 = np.sort(idx[:, [0, 1]], axis=1)
    e1 = np.sort(idx[:, [1, 2]], axis=1)
    e2 = np.sort(idx[:, [2, 0]], axis=1)
    uniq_edges = np.unique(np.vstack([e0, e1, e2]), axis=0)
    wire_pos = pos[uniq_edges].reshape(-1, 2)
    return tri_pos, tri_uv, wire_pos


def _preview_to_arrays(
    mesh: ArtMeshInfo,
    result: MeshResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert Raster-pixel MeshResult to canvas-space wireframe lines and positions."""
    uvf = mesh.uv_frame
    if uvf is None or not result.points or not result.triangles:
        empty2 = np.zeros((0, 2), dtype=np.float32)
        return empty2, empty2

    pts_canvas = np.asarray(
        [uvf.raster_px_to_canvas_pt(px, py) for px, py in result.points],
        dtype=np.float32,
    )
    tris = np.asarray(result.triangles, dtype=np.int32)
    e0 = np.sort(tris[:, [0, 1]], axis=1)
    e1 = np.sort(tris[:, [1, 2]], axis=1)
    e2 = np.sort(tris[:, [2, 0]], axis=1)
    uniq_edges = np.unique(np.vstack([e0, e1, e2]), axis=0)
    wire_pos = pts_canvas[uniq_edges].reshape(-1, 2)
    return wire_pos, pts_canvas


def _contours_to_lines_canvas(
    mesh: ArtMeshInfo,
    contours: Sequence[np.ndarray],
    closed: bool,
) -> np.ndarray:
    uvf = mesh.uv_frame
    if uvf is None or not contours:
        return np.zeros((0, 2), dtype=np.float32)
    segs: list[np.ndarray] = []
    for poly in contours:
        if len(poly) < 2:
            continue
        c_pts = np.asarray(
            [uvf.raster_px_to_canvas_pt(float(p[0]), float(p[1])) for p in poly],
            dtype=np.float32,
        )
        if closed:
            nxt = np.roll(c_pts, -1, axis=0)
            pair = np.stack([c_pts, nxt], axis=1).reshape(-1, 2)
        else:
            pair = np.stack([c_pts[:-1], c_pts[1:]], axis=1).reshape(-1, 2)
        segs.append(pair)
    return np.vstack(segs) if segs else np.zeros((0, 2), dtype=np.float32)


class FullModelViewport(QOpenGLWidget):
    """Interactive OpenGL full-model canvas with Alpha hit-test, Solo/Dim, and red-line deletion."""

    mesh_picked = Signal(str)
    guide_lines_changed = Signal(str, list)
    feature_line_deleted = Signal(str, str)  # (guid, feature_id)
    restore_features_requested = Signal(str)  # guid
    guide_mode_toggled = Signal(bool)
    global_wireframe_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

        self._state: ProjectState | None = None
        self._texture_cache: TextureLruCache | None = None
        self._active_guid: str = ""
        self._selected_guids: set[str] = set()
        self._preview_result: MeshResult | None = None

        # Overlay & Display mode flags
        self.show_original_art = True
        self.show_outer_rim = True
        self.show_rgb_features = True
        self.show_guide_lines = True
        self.show_active_mesh = True
        self.show_global_wireframe = False
        self.display_mode = "all"  # "all", "dim", "solo"
        self.guide_draw_mode = False

        # Camera state in canvas space
        self.cam_x = 0.0
        self.cam_y = 0.0
        self.zoom = 0.2

        # Panning / Guide drawing / Depth-cycling picking
        self._panning = False
        self._space_held = False
        self._last_mouse_pos = QPointF()
        self._active_guide_poly: list[tuple[float, float]] = []
        self._dragging_guide_stroke = False
        self._guide_press_screen_pos = QPointF()
        self._hover_canvas_pt: tuple[float, float] | None = None
        self._last_pick_pos = QPointF(-9999.0, -9999.0)
        self._last_pick_hits: list[str] = []
        self._last_pick_idx = 0

        # OpenGL resources
        self._gl_initialized = False
        self._has_stencil = False
        self._fbo_supported = True
        self._base_fbo: QOpenGLFramebufferObject | None = None
        self._base_fbo_dirty = True
        self._base_fbo_key: tuple = ()
        self._is_computing = False
        self._tex_prog: QOpenGLShaderProgram | None = None
        self._flat_prog: QOpenGLShaderProgram | None = None
        self._gpu_textures: OrderedDict[str, int] = OrderedDict()
        self._max_gpu_textures = 600
        self._pending_uploads: deque[tuple[str, int, int, bytes]] = deque()

        # Cached geometry per mesh guid
        self._geom_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._global_wire_dirty = True
        self._global_wire_array = np.zeros((0, 2), dtype=np.float32)

        self._build_floating_chrome()

    def _build_floating_chrome(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(10, 10, 10, 10)

        bar_wrap = QHBoxLayout()
        bar = QFrame()
        bar.setStyleSheet(
            "QFrame { background-color: rgba(20, 24, 32, 220); "
            "border: 1px solid #334155; border-radius: 7px; }"
        )
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(6, 4, 6, 4)
        bl.setSpacing(4)

        self._toggle_btns: dict[str, QPushButton] = {}
        self._display_mode_btns: dict[str, QPushButton] = {}

        def add_toggle(key: str, text: str, checked: bool, cb) -> QPushButton:
            btn = QPushButton(text)
            btn.setCheckable(True)
            btn.setChecked(checked)
            btn.setStyleSheet("QPushButton { padding: 3px 8px; font-size: 11px; border-radius: 4px; }")
            btn.toggled.connect(cb)
            bl.addWidget(btn)
            self._toggle_btns[key] = btn
            return btn

        add_toggle("art", "原图", True, lambda v: self.set_overlay_flag("show_original_art", v))
        add_toggle("rim", "外壳", True, lambda v: self.set_overlay_flag("show_outer_rim", v))
        add_toggle("rgb", "红线特征", True, lambda v: self.set_overlay_flag("show_rgb_features", v))
        add_toggle("guide", "引导线", True, lambda v: self.set_overlay_flag("show_guide_lines", v))
        add_toggle("active", "当前网格", True, lambda v: self.set_overlay_flag("show_active_mesh", v))
        add_toggle("global", "全局参考网格", False, self._on_global_wire_btn_toggled)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setStyleSheet("color: #334155;")
        bl.addWidget(sep1)

        # 3-State Display Mode (All / Dim 15% / Solo)
        self._disp_btn_group = QButtonGroup(self)
        self._disp_btn_group.setExclusive(True)
        for mode_key, mode_title in (
            ("all", "全部显示"),
            ("dim", "背景半透明"),
            ("solo", "仅显示当前层"),
        ):
            btn = QPushButton(mode_title)
            btn.setCheckable(True)
            btn.setChecked(mode_key == "all")
            btn.setStyleSheet("QPushButton { padding: 3px 8px; font-size: 11px; border-radius: 4px; }")
            btn.clicked.connect(lambda _chk, m=mode_key: self.set_display_mode(m))
            self._disp_btn_group.addButton(btn)
            self._display_mode_btns[mode_key] = btn
            bl.addWidget(btn)

        sep2 = QFrame()
        sep2.setFrameShape(QFrame.VLine)
        sep2.setStyleSheet("color: #334155;")
        bl.addWidget(sep2)

        self._guide_btn = add_toggle("draw_guide", "✎ 补画引导线", False, self.set_guide_draw_mode)
        self.clear_guide_btn = QPushButton("清引导线")
        self.clear_guide_btn.setStyleSheet("QPushButton { padding: 3px 7px; font-size: 11px; }")
        self.clear_guide_btn.clicked.connect(self.clear_active_guide_lines)
        bl.addWidget(self.clear_guide_btn)

        self.restore_feat_btn = QPushButton("恢复红线")
        self.restore_feat_btn.setToolTip("恢复当前图层被右键删除的自动红线")
        self.restore_feat_btn.setStyleSheet("QPushButton { padding: 3px 7px; font-size: 11px; }")
        self.restore_feat_btn.clicked.connect(self._on_restore_features_clicked)
        bl.addWidget(self.restore_feat_btn)

        bar_wrap.addStretch()
        bar_wrap.addWidget(bar)
        bar_wrap.addStretch()
        outer_layout.addLayout(bar_wrap)
        outer_layout.addStretch()

        hud_row = QHBoxLayout()
        self.hud_label = QLabel("请打开 .cmo3 模型文件")
        self.hud_label.setStyleSheet(
            "background-color: rgba(15, 23, 42, 210); color: #cbd5e1; "
            "border: 1px solid #334155; border-radius: 6px; padding: 4px 10px; font-size: 11px;"
        )
        hud_row.addWidget(self.hud_label)
        hud_row.addStretch()
        outer_layout.addLayout(hud_row)

    def set_texture_cache(self, cache: TextureLruCache | None) -> None:
        self._texture_cache = cache

    def invalidate_base_cache(self) -> None:
        self._base_fbo_dirty = True

    def set_computing(self, active: bool) -> None:
        active_b = bool(active)
        if self._is_computing != active_b:
            self._is_computing = active_b
            self._update_hud()

    def set_display_mode(self, mode: str) -> None:
        if mode not in ("all", "dim", "solo"):
            mode = "all"
        self.display_mode = mode
        self.invalidate_base_cache()
        btn = self._display_mode_btns.get(mode)
        if btn is not None and not btn.isChecked():
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)
        self.update()

    def _on_restore_features_clicked(self) -> None:
        if self._active_guid:
            self.restore_features_requested.emit(self._active_guid)

    def _on_global_wire_btn_toggled(self, checked: bool) -> None:
        self.show_global_wireframe = bool(checked)
        self.global_wireframe_toggled.emit(bool(checked))
        self.update()

    def set_global_wireframe(self, enabled: bool) -> None:
        self.show_global_wireframe = bool(enabled)
        btn = self._toggle_btns.get("global")
        if btn is not None and btn.isChecked() != self.show_global_wireframe:
            btn.blockSignals(True)
            btn.setChecked(self.show_global_wireframe)
            btn.blockSignals(False)
        self.update()

    def set_show_rgb_features(self, enabled: bool) -> None:
        self.show_rgb_features = bool(enabled)
        btn = self._toggle_btns.get("rgb")
        if btn is not None and btn.isChecked() != self.show_rgb_features:
            btn.blockSignals(True)
            btn.setChecked(self.show_rgb_features)
            btn.blockSignals(False)
        self.update()

    def set_overlay_flag(self, attr: str, value: bool) -> None:
        setattr(self, attr, bool(value))
        if attr == "show_original_art":
            self.invalidate_base_cache()
        self.update()

    def set_guide_draw_mode(self, enabled: bool) -> None:
        self.guide_draw_mode = bool(enabled)
        if not self.guide_draw_mode:
            self._active_guide_poly.clear()
        if self._guide_btn.isChecked() != self.guide_draw_mode:
            self._guide_btn.blockSignals(True)
            self._guide_btn.setChecked(self.guide_draw_mode)
            self._guide_btn.blockSignals(False)
        self.setCursor(Qt.CrossCursor if self.guide_draw_mode else Qt.ArrowCursor)
        self.guide_mode_toggled.emit(self.guide_draw_mode)
        self._update_hud()
        self.update()

    def clear_active_guide_lines(self) -> None:
        if self._state is None or not self._active_guid:
            return
        self._active_guide_poly.clear()
        self._state.clear_guide_lines(self._active_guid)
        self.guide_lines_changed.emit(self._active_guid, [])
        self.update()

    def set_state(self, state: ProjectState | None) -> None:
        self._state = state
        self._active_guid = ""
        self._selected_guids.clear()
        self._preview_result = None
        self._active_guide_poly.clear()
        self._last_pick_hits.clear()
        self._geom_cache.clear()
        self._pending_uploads.clear()
        self._global_wire_dirty = True
        self.invalidate_base_cache()
        self._release_gpu_textures()
        if state is not None and state.doc is not None:
            for m in state.render_order:
                self._geom_cache[m.guid_uuid] = _mesh_to_tri_arrays(m)
            self.fit_to_model()
        self._update_hud()
        self.update()

    def set_selection(self, active_guid: str, selected_guids: Sequence[str]) -> None:
        if active_guid != self._active_guid:
            self._active_guide_poly.clear()
        self._active_guid = active_guid
        self._selected_guids = set(selected_guids)
        self._update_hud()
        self.update()

    def set_preview_result(self, guid: str, result: MeshResult | None) -> None:
        if guid == self._active_guid or guid == "":
            self._preview_result = result
            self._update_hud()
            self.update()

    def invalidate_mesh_geometry(self, guid: str) -> None:
        if self._state is not None and guid in self._state.mesh_by_guid:
            m = self._state.mesh_by_guid[guid]
            self._geom_cache[guid] = _mesh_to_tri_arrays(m)
            self._global_wire_dirty = True
            self.invalidate_base_cache()
            self._update_hud()
            self.update()

    def enqueue_texture_upload(self, image_path: str, width: int, height: int, rgba_bytes: bytes) -> None:
        if image_path in self._gpu_textures:
            return
        self._pending_uploads.append((image_path, width, height, rgba_bytes))
        self.update()

    def fit_to_model(self) -> None:
        if self._state is None or self._state.doc is None:
            return
        doc = self._state.doc
        cw, ch = doc.canvas_width, doc.canvas_height
        if cw > 0 and ch > 0:
            x0, y0, x1, y1 = 0.0, 0.0, float(cw), float(ch)
        else:
            xs = [p[0] for m in doc.art_meshes for p in m.positions]
            ys = [p[1] for m in doc.art_meshes for p in m.positions]
            if not xs or not ys:
                return
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
        self.cam_x = (x0 + x1) * 0.5
        self.cam_y = (y0 + y1) * 0.5
        vw = max(100.0, float(self.width()))
        vh = max(100.0, float(self.height()))
        span_x = max(100.0, x1 - x0)
        span_y = max(100.0, y1 - y0)
        self.zoom = min(vw / span_x, vh / span_y) * 0.88
        self._update_hud()
        self.update()

    def focus_on_mesh(self, guid: str) -> None:
        if self._state is None or guid not in self._state.mesh_by_guid:
            return
        mesh = self._state.mesh_by_guid[guid]
        if not mesh.positions:
            return
        xs = [p[0] for p in mesh.positions]
        ys = [p[1] for p in mesh.positions]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        self.cam_x = (x0 + x1) * 0.5
        self.cam_y = (y0 + y1) * 0.5
        vw = max(100.0, float(self.width()))
        vh = max(100.0, float(self.height()))
        span_x = max(40.0, x1 - x0)
        span_y = max(40.0, y1 - y0)
        self.zoom = max(0.05, min(6.0, min(vw / span_x, vh / span_y) * 0.45))
        self._update_hud()
        self.update()

    def screen_to_canvas(self, sx: float, sy: float) -> tuple[float, float]:
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        cx = self.cam_x + (sx - w * 0.5) / max(1e-5, self.zoom)
        cy = self.cam_y + (sy - h * 0.5) / max(1e-5, self.zoom)
        return cx, cy

    def canvas_to_screen(self, cx: float, cy: float) -> tuple[float, float]:
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        sx = (cx - self.cam_x) * self.zoom + w * 0.5
        sy = (cy - self.cam_y) * self.zoom + h * 0.5
        return sx, sy

    def pick_meshes_at_canvas(self, cx: float, cy: float) -> list[str]:
        """Return visible ArtMesh GUIDs at *(cx, cy)* ordered front-to-back using Alpha hit-test."""
        if self._state is None:
            return []
        hits: list[str] = []
        for mesh in reversed(self._state.render_order):
            if not self._state.is_mesh_visible(mesh.guid_uuid):
                continue
            pts = mesh.positions
            idx = mesh.indices
            if len(pts) < 3 or len(idx) < 3:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if cx < min(xs) or cx > max(xs) or cy < min(ys) or cy > max(ys):
                continue

            tri_hit = False
            for k in range(0, (len(idx) // 3) * 3, 3):
                p0 = pts[idx[k]]
                p1 = pts[idx[k + 1]]
                p2 = pts[idx[k + 2]]
                if _point_in_triangle(cx, cy, p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]):
                    tri_hit = True
                    break
            if not tri_hit:
                continue

            # Alpha pixel test if texture is decoded
            if self._texture_cache is not None and mesh.uv_frame is not None:
                cached = self._texture_cache.get(mesh.uv_frame.image_path)
                if cached is not None:
                    w, h, rgba = cached
                    px, py = mesh.uv_frame.canvas_to_raster_px_pt(cx, cy)
                    ix, iy = int(round(px)), int(round(py))
                    if not (0 <= ix < w and 0 <= iy < h):
                        continue
                    if int(rgba[iy, ix, 3]) < 2:
                        continue

            hits.append(mesh.guid_uuid)
        return hits

    def pick_mesh_at_canvas(self, cx: float, cy: float) -> str:
        """Return topmost visible ArtMesh GUID at *(cx, cy)*."""
        hits = self.pick_meshes_at_canvas(cx, cy)
        return hits[0] if hits else ""

    def find_feature_line_at_screen(
        self,
        sx: float,
        sy: float,
        max_dist_px: float = 10.0,
    ) -> str | None:
        """Return feature_id of closest auto red-line within *max_dist_px* screen pixels."""
        res = self._find_closest_feature_line(sx, sy, max_dist_px)
        return res[0] if res is not None else None

    def _find_closest_feature_line(
        self,
        sx: float,
        sy: float,
        max_dist_px: float = 10.0,
    ) -> tuple[str, float] | None:
        if self._state is None or not self._active_guid or self._preview_result is None:
            return None
        mesh = self._state.mesh_by_guid.get(self._active_guid)
        if mesh is None or mesh.uv_frame is None:
            return None
        ov = self._preview_result.overlays
        if not ov.rgb_feature_lines or len(ov.rgb_feature_lines) != len(ov.rgb_feature_ids):
            return None

        uvf = mesh.uv_frame
        best_dist = max_dist_px
        best_id: str | None = None
        for poly, fid in zip(ov.rgb_feature_lines, ov.rgb_feature_ids):
            if len(poly) < 2:
                continue
            scr = [self.canvas_to_screen(*uvf.raster_px_to_canvas_pt(float(p[0]), float(p[1]))) for p in poly]
            for i in range(len(scr) - 1):
                d = _point_to_seg_dist(sx, sy, scr[i][0], scr[i][1], scr[i + 1][0], scr[i + 1][1])
                if d <= best_dist:
                    best_dist = d
                    best_id = fid
        return (best_id, best_dist) if best_id is not None else None

    def find_guide_line_at_screen(
        self,
        sx: float,
        sy: float,
        max_dist_px: float = 10.0,
    ) -> int | None:
        """Return index of closest saved guide line within *max_dist_px* screen pixels."""
        res = self._find_closest_guide_line(sx, sy, max_dist_px)
        return res[0] if res is not None else None

    def _find_closest_guide_line(
        self,
        sx: float,
        sy: float,
        max_dist_px: float = 10.0,
    ) -> tuple[int, float] | None:
        if self._state is None or not self._active_guid:
            return None
        mesh = self._state.mesh_by_guid.get(self._active_guid)
        if mesh is None or mesh.uv_frame is None:
            return None
        guides = self._state.get_guide_lines(self._active_guid)
        if not guides:
            return None

        uvf = mesh.uv_frame
        best_dist = max_dist_px
        best_idx: int | None = None
        for idx, poly in enumerate(guides):
            if len(poly) < 2:
                continue
            scr = [self.canvas_to_screen(*uvf.raster_px_to_canvas_pt(float(p[0]), float(p[1]))) for p in poly]
            for i in range(len(scr) - 1):
                d = _point_to_seg_dist(sx, sy, scr[i][0], scr[i][1], scr[i + 1][0], scr[i + 1][1])
                if d <= best_dist:
                    best_dist = d
                    best_idx = idx
        return (best_idx, best_dist) if best_idx is not None else None

    def _update_hud(self) -> None:
        comp_prefix = "⏳ 计算中... | " if self._is_computing else ""
        if self._state is None or self._state.doc is None:
            self.hud_label.setText(f"{comp_prefix}请打开 .cmo3 模型文件")
            return
        zoom_pct = int(round(self.zoom * 100.0))
        if not self._active_guid or self._active_guid not in self._state.mesh_by_guid:
            self.hud_label.setText(f"{comp_prefix}缩放 {zoom_pct}% | 左键点击人物任意部位即可拾取图层（连点穿透下层）")
            return
        mesh = self._state.mesh_by_guid[self._active_guid]
        name = mesh.name or mesh.drawable_id
        guide_cnt = len(self._state.get_guide_lines(mesh.guid_uuid))
        sel_prefix = f"已选 {len(self._selected_guids)} 个部件 | " if len(self._selected_guids) > 1 else ""
        if self.guide_draw_mode:
            self.hud_label.setText(
                f"{comp_prefix}缩放 {zoom_pct}% | {sel_prefix}✎ 补画引导线 [{name}]：左键按住划动一笔成线（或逐点点击，右键结束），Esc 取消 (已存 {guide_cnt} 条)"
            )
        elif self._preview_result is not None and self._preview_result.metrics.passed_contract:
            m = self._preview_result.metrics
            self.hud_label.setText(
                f"{comp_prefix}缩放 {zoom_pct}% | {sel_prefix}{name} | 预览 {m.vertex_count} 顶点 ({m.elapsed_ms:.0f} ms) / 红线 {m.auto_feature_line_count} 条"
            )
        else:
            self.hud_label.setText(
                f"{comp_prefix}缩放 {zoom_pct}% | {sel_prefix}{name} | 当前 {mesh.vertex_count} 顶点 / {mesh.triangle_count} 三角形"
            )

    # ---- OpenGL lifecycle & rendering ----

    def initializeGL(self) -> None:
        self._tex_prog = QOpenGLShaderProgram(self)
        self._tex_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _TEX_VERT_SRC)
        self._tex_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _TEX_FRAG_SRC)
        self._tex_prog.bindAttributeLocation("a_pos", 0)
        self._tex_prog.bindAttributeLocation("a_uv", 1)
        self._tex_prog.link()

        self._flat_prog = QOpenGLShaderProgram(self)
        self._flat_prog.addShaderFromSourceCode(QOpenGLShader.Vertex, _FLAT_VERT_SRC)
        self._flat_prog.addShaderFromSourceCode(QOpenGLShader.Fragment, _FLAT_FRAG_SRC)
        self._flat_prog.bindAttributeLocation("a_pos", 0)
        self._flat_prog.link()

        self._has_stencil = self.context().format().stencilBufferSize() > 0
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        self._gl_initialized = True

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_initialized:
            return
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _release_gpu_textures(self) -> None:
        self._base_fbo_dirty = True
        if not self._gl_initialized:
            self._gpu_textures.clear()
            self._base_fbo = None
            return
        self.makeCurrent()
        self._base_fbo = None
        tex_ids = list(self._gpu_textures.values())
        self._gpu_textures.clear()
        if tex_ids:
            GL.glDeleteTextures(tex_ids)
        self.doneCurrent()

    def _process_pending_uploads(self, budget: int = 16) -> None:
        count = 0
        uploaded_any = False
        while self._pending_uploads and count < budget:
            img_path, w, h, data = self._pending_uploads.popleft()
            if img_path in self._gpu_textures:
                self._gpu_textures.move_to_end(img_path)
                continue
            tex_id = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA,
                w,
                h,
                0,
                GL.GL_RGBA,
                GL.GL_UNSIGNED_BYTE,
                data,
            )
            self._gpu_textures[img_path] = tex_id
            uploaded_any = True
            while len(self._gpu_textures) > self._max_gpu_textures:
                _old_path, old_tid = self._gpu_textures.popitem(last=False)
                GL.glDeleteTextures([old_tid])
            count += 1
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        if uploaded_any:
            self._base_fbo_dirty = True

    def _get_or_build_global_wire(self) -> np.ndarray:
        if not self._global_wire_dirty:
            return self._global_wire_array
        if self._state is None:
            self._global_wire_array = np.zeros((0, 2), dtype=np.float32)
            self._global_wire_dirty = False
            return self._global_wire_array
        parts: list[np.ndarray] = []
        for mesh in self._state.render_order:
            if not self._state.is_mesh_visible(mesh.guid_uuid):
                continue
            if mesh.guid_uuid == self._active_guid and self._preview_result is not None:
                continue
            geom = self._geom_cache.get(mesh.guid_uuid)
            if geom is not None and len(geom[2]) > 0:
                parts.append(geom[2])
        self._global_wire_array = np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float32)
        self._global_wire_dirty = False
        return self._global_wire_array

    def _draw_flat(
        self,
        mvp_ptr: np.ndarray,
        verts: np.ndarray,
        mode: int,
        color: tuple[float, float, float, float],
        line_width: float = 1.0,
        point_size: float = 5.0,
    ) -> None:
        if len(verts) == 0 or self._flat_prog is None:
            return
        arr = np.ascontiguousarray(verts, dtype=np.float32)
        self._flat_prog.bind()
        GL.glUniformMatrix4fv(self._flat_prog.uniformLocation("u_mvp"), 1, GL.GL_FALSE, mvp_ptr)
        GL.glUniform4f(self._flat_prog.uniformLocation("u_color"), *color)
        GL.glUniform1f(self._flat_prog.uniformLocation("u_point_size"), point_size)
        GL.glLineWidth(line_width)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, arr)
        GL.glDrawArrays(mode, 0, len(arr))
        GL.glDisableVertexAttribArray(0)
        self._flat_prog.release()

    def _draw_textured_mesh(
        self,
        mvp: np.ndarray,
        mesh: ArtMeshInfo,
        dim_factor: float = 1.0,
        opacity_scale: float = 1.0,
        alpha_cutoff: float = 0.001,
    ) -> None:
        if self._tex_prog is None or mesh.uv_frame is None:
            return
        tex_id = self._gpu_textures.get(mesh.uv_frame.image_path)
        if tex_id is None:
            return
        self._gpu_textures.move_to_end(mesh.uv_frame.image_path)
        geom = self._geom_cache.get(mesh.guid_uuid)
        if geom is None or len(geom[0]) == 0:
            return
        tri_pos, tri_uv, _ = geom

        blend_mode = 0
        comp = mesh.color_composition.upper()
        if "MULTIPLY" in comp:
            blend_mode = 1
            GL.glBlendFuncSeparate(GL.GL_DST_COLOR, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ZERO, GL.GL_ONE)
        elif "ADD" in comp:
            blend_mode = 2
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE, GL.GL_ZERO, GL.GL_ONE)
        else:
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)

        self._tex_prog.bind()
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
        GL.glUniform1i(self._tex_prog.uniformLocation("u_tex"), 0)
        GL.glUniformMatrix4fv(self._tex_prog.uniformLocation("u_mvp"), 1, GL.GL_FALSE, mvp)
        GL.glUniform1f(self._tex_prog.uniformLocation("u_opacity"), float(mesh.opacity) * float(opacity_scale))
        GL.glUniform4f(self._tex_prog.uniformLocation("u_multiply"), *mesh.multiply_color)
        GL.glUniform4f(self._tex_prog.uniformLocation("u_screen"), *mesh.screen_color)
        GL.glUniform1f(self._tex_prog.uniformLocation("u_dim"), float(dim_factor))
        GL.glUniform1i(self._tex_prog.uniformLocation("u_blend_mode"), blend_mode)
        GL.glUniform1f(self._tex_prog.uniformLocation("u_alpha_cutoff"), alpha_cutoff)

        pos_arr = np.ascontiguousarray(tri_pos, dtype=np.float32)
        uv_arr = np.ascontiguousarray(tri_uv, dtype=np.float32)
        GL.glEnableVertexAttribArray(0)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, pos_arr)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, uv_arr)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(pos_arr))
        GL.glDisableVertexAttribArray(1)
        GL.glDisableVertexAttribArray(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._tex_prog.release()

    def _render_base_layers_pass(self, mvp: np.ndarray) -> None:
        """Render canvas backdrop and visible original artwork layers."""
        GL.glClearColor(0.086, 0.098, 0.125, 1.0)
        GL.glClearStencil(0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_STENCIL_BUFFER_BIT)

        doc = self._state.doc
        if doc.canvas_width > 0 and doc.canvas_height > 0:
            cw, ch = float(doc.canvas_width), float(doc.canvas_height)
            GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
            bg_quad = np.array(
                [[0.0, 0.0], [cw, 0.0], [cw, ch], [0.0, 0.0], [cw, ch], [0.0, ch]],
                dtype=np.float32,
            )
            self._draw_flat(mvp, bg_quad, GL.GL_TRIANGLES, (0.12, 0.14, 0.18, 0.9))
            border_lines = np.array(
                [[0.0, 0.0], [cw, 0.0], [cw, 0.0], [cw, ch], [cw, ch], [0.0, ch], [0.0, ch], [0.0, 0.0]],
                dtype=np.float32,
            )
            self._draw_flat(mvp, border_lines, GL.GL_LINES, (0.30, 0.36, 0.46, 0.8), line_width=1.0)

        if self.show_original_art:
            for mesh in self._state.render_order:
                if not self._state.is_mesh_visible(mesh.guid_uuid):
                    continue
                is_focus = (
                    not self._active_guid
                    or mesh.guid_uuid == self._active_guid
                    or mesh.guid_uuid in self._selected_guids
                )
                if self.display_mode == "solo" and not is_focus:
                    continue
                opacity_scale = 0.15 if (self.display_mode == "dim" and not is_focus) else 1.0
                dim = 0.85 if (self.display_mode == "dim" and not is_focus) else 1.0

                use_clip = self._has_stencil and bool(mesh.clip_guids)
                if use_clip:
                    GL.glClear(GL.GL_STENCIL_BUFFER_BIT)
                    GL.glEnable(GL.GL_STENCIL_TEST)
                    GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
                    GL.glStencilFunc(GL.GL_ALWAYS, 1, 0xFF)
                    GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_REPLACE)
                    for mask_guid in mesh.clip_guids:
                        mask_mesh = self._state.mesh_by_guid.get(mask_guid)
                        if mask_mesh is not None:
                            self._draw_textured_mesh(mvp, mask_mesh, dim_factor=1.0, opacity_scale=1.0, alpha_cutoff=0.02)
                    GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)
                    GL.glStencilOp(GL.GL_KEEP, GL.GL_KEEP, GL.GL_KEEP)
                    ref_val = 0 if mesh.invert_clipping_mask else 1
                    GL.glStencilFunc(GL.GL_EQUAL, ref_val, 0xFF)

                self._draw_textured_mesh(mvp, mesh, dim_factor=dim, opacity_scale=opacity_scale)

                if use_clip:
                    GL.glDisable(GL.GL_STENCIL_TEST)

    def paintGL(self) -> None:
        if not self._gl_initialized:
            return
        self._process_pending_uploads(budget=16)

        if self._state is None or self._state.doc is None:
            GL.glClearColor(0.086, 0.098, 0.125, 1.0)
            GL.glClearStencil(0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_STENCIL_BUFFER_BIT)
            return

        mvp = _build_ortho_mvp(
            self.cam_x,
            self.cam_y,
            self.zoom,
            float(self.width()),
            float(self.height()),
        )

        # Offscreen static base-layer FBO cache: skip redrawing ~300 base textures when only wireframes update
        dpr = self.devicePixelRatioF()
        fb_w = max(1, int(round(self.width() * dpr)))
        fb_h = max(1, int(round(self.height() * dpr)))
        cur_key = (
            fb_w,
            fb_h,
            round(self.cam_x, 4),
            round(self.cam_y, 4),
            round(self.zoom, 6),
            self.show_original_art,
            self.display_mode,
            self._active_guid if self.display_mode != "all" else "",
            tuple(sorted(self._selected_guids)) if self.display_mode != "all" else (),
        )

        blitted = False
        if self._fbo_supported:
            try:
                if self._base_fbo is None or self._base_fbo.width() != fb_w or self._base_fbo.height() != fb_h:
                    fmt = QOpenGLFramebufferObjectFormat()
                    fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
                    self._base_fbo = QOpenGLFramebufferObject(fb_w, fb_h, fmt)
                    self._base_fbo_dirty = True
                if self._base_fbo.isValid():
                    if self._base_fbo_dirty or cur_key != self._base_fbo_key:
                        self._base_fbo.bind()
                        GL.glViewport(0, 0, fb_w, fb_h)
                        self._render_base_layers_pass(mvp)
                        self._base_fbo.release()
                        self._base_fbo_key = cur_key
                        self._base_fbo_dirty = False
                    target_fbo = int(self.defaultFramebufferObject())
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, int(self._base_fbo.handle()))
                    GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, target_fbo)
                    GL.glBlitFramebuffer(0, 0, fb_w, fb_h, 0, 0, fb_w, fb_h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, target_fbo)
                    GL.glViewport(0, 0, fb_w, fb_h)
                    blitted = True
                else:
                    self._fbo_supported = False
            except Exception:
                self._fbo_supported = False
                self._base_fbo = None

        if not blitted:
            self._render_base_layers_pass(mvp)

        GL.glBlendFuncSeparate(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA, GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)

        # 2. Global Reference Wireframe pass
        if self.show_global_wireframe:
            g_wire = self._get_or_build_global_wire()
            self._draw_flat(mvp, g_wire, GL.GL_LINES, (0.36, 0.72, 0.85, 0.34), line_width=1.0)

        # 3. Active Mesh Overlays (Outer Shell, Vivid Red Auto-Lines, Active Mesh, Guide Lines)
        active_mesh = self._state.mesh_by_guid.get(self._active_guid) if self._active_guid else None
        if active_mesh is not None:
            preview = self._preview_result
            if preview is not None and preview.overlays is not None:
                ov = preview.overlays
                if self.show_outer_rim:
                    outer_lines = _contours_to_lines_canvas(active_mesh, ov.outer_contours, closed=True)
                    self._draw_flat(mvp, outer_lines, GL.GL_LINES, (0.98, 0.65, 0.15, 0.90), line_width=1.6)
                    if ov.inner_contours:
                        in_lines = _contours_to_lines_canvas(active_mesh, ov.inner_contours, closed=True)
                        self._draw_flat(mvp, in_lines, GL.GL_LINES, (0.13, 0.83, 0.93, 0.88), line_width=1.4)
                    if ov.hole_contours:
                        hole_lines = _contours_to_lines_canvas(active_mesh, ov.hole_contours, closed=True)
                        self._draw_flat(mvp, hole_lines, GL.GL_LINES, (0.98, 0.44, 0.52, 0.90), line_width=1.5)

            if self.show_active_mesh:
                # Draw non-active selected meshes synchronously so batch selection & apply are immediately visible
                for sel_guid in self._selected_guids:
                    if sel_guid == active_mesh.guid_uuid:
                        continue
                    if not self._state.is_mesh_visible(sel_guid):
                        continue
                    geom_s = self._geom_cache.get(sel_guid)
                    if geom_s is not None:
                        self._draw_flat(mvp, geom_s[2], GL.GL_LINES, (0.16, 0.88, 0.65, 0.88), line_width=1.3)

                if preview is not None and preview.metrics.passed_contract and preview.points and preview.triangles:
                    wire_pos, _pts = _preview_to_arrays(active_mesh, preview)
                    self._draw_flat(mvp, wire_pos, GL.GL_LINES, (0.24, 0.78, 1.0, 0.96), line_width=1.5)
                else:
                    geom = self._geom_cache.get(active_mesh.guid_uuid)
                    if geom is not None:
                        self._draw_flat(mvp, geom[2], GL.GL_LINES, (0.24, 0.78, 1.0, 0.96), line_width=1.5)

            # Vivid red auto-extracted texture bone-lines drawn ON TOP of wireframe for easy right-click deletion
            if self.show_rgb_features and preview is not None and preview.overlays.rgb_feature_lines:
                red_lines = _contours_to_lines_canvas(active_mesh, preview.overlays.rgb_feature_lines, closed=False)
                self._draw_flat(mvp, red_lines, GL.GL_LINES, (1.0, 0.23, 0.19, 0.96), line_width=2.4)

            if self.show_guide_lines:
                saved_guides = self._state.get_guide_lines(active_mesh.guid_uuid)
                if saved_guides:
                    np_guides = [np.asarray(g, dtype=np.float32) for g in saved_guides]
                    g_lines = _contours_to_lines_canvas(active_mesh, np_guides, closed=False)
                    self._draw_flat(mvp, g_lines, GL.GL_LINES, (0.96, 0.45, 0.71, 1.0), line_width=2.2)
                    uvf = active_mesh.uv_frame
                    if uvf is not None:
                        g_pts = np.asarray(
                            [uvf.raster_px_to_canvas_pt(px, py) for poly in saved_guides for px, py in poly],
                            dtype=np.float32,
                        )
                        self._draw_flat(mvp, g_pts, GL.GL_POINTS, (1.0, 0.92, 0.45, 1.0), point_size=6.5)

                if self._active_guide_poly and active_mesh.uv_frame is not None:
                    uvf = active_mesh.uv_frame
                    cur_pts = [uvf.raster_px_to_canvas_pt(px, py) for px, py in self._active_guide_poly]
                    if self._hover_canvas_pt is not None:
                        cur_pts.append(self._hover_canvas_pt)
                    if len(cur_pts) >= 2:
                        arr_c = np.asarray(cur_pts, dtype=np.float32)
                        segs = np.stack([arr_c[:-1], arr_c[1:]], axis=1).reshape(-1, 2)
                        self._draw_flat(mvp, segs, GL.GL_LINES, (1.0, 0.85, 0.25, 0.95), line_width=2.2)
                    dot_arr = np.asarray(
                        [uvf.raster_px_to_canvas_pt(px, py) for px, py in self._active_guide_poly],
                        dtype=np.float32,
                    )
                    self._draw_flat(mvp, dot_arr, GL.GL_POINTS, (1.0, 0.95, 0.4, 1.0), point_size=7.0)

        if self._pending_uploads:
            self.update()

    # ---- Mouse & keyboard interaction ----

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        pos = event.position()
        before_cx, before_cy = self.screen_to_canvas(pos.x(), pos.y())
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.zoom = max(0.02, min(12.0, self.zoom * factor))
        after_cx, after_cy = self.screen_to_canvas(pos.x(), pos.y())
        self.cam_x += before_cx - after_cx
        self.cam_y += before_cy - after_cy
        self._update_hud()
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        self._last_mouse_pos = pos

        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and (self._space_held or event.modifiers() & Qt.AltModifier)
        ):
            self._panning = True
            self.setCursor(Qt.ClosedHandCursor)
            return

        if self.guide_draw_mode and self._state is not None and self._active_guid:
            mesh = self._state.mesh_by_guid.get(self._active_guid)
            if event.button() == Qt.LeftButton and mesh is not None and mesh.uv_frame is not None:
                cx, cy = self.screen_to_canvas(pos.x(), pos.y())
                px, py = mesh.uv_frame.canvas_to_raster_px_pt(cx, cy)
                if not self._active_guide_poly:
                    self._guide_press_screen_pos = pos
                    self._dragging_guide_stroke = False
                self._active_guide_poly.append((float(px), float(py)))
                self.update()
                return
            if event.button() == Qt.RightButton:
                self._dragging_guide_stroke = False
                self._commit_active_guide_poly()
                return

        if event.button() == Qt.RightButton and not self.guide_draw_mode:
            feat_hit = self._find_closest_feature_line(pos.x(), pos.y())
            guide_hit = self._find_closest_guide_line(pos.x(), pos.y())
            if feat_hit is not None and (guide_hit is None or feat_hit[1] <= guide_hit[1]):
                if self._active_guid:
                    self.feature_line_deleted.emit(self._active_guid, feat_hit[0])
                    return
            elif guide_hit is not None and self._state is not None and self._active_guid:
                guides = self._state.get_guide_lines(self._active_guid)
                g_idx = guide_hit[0]
                if 0 <= g_idx < len(guides):
                    guides.pop(g_idx)
                    self._state.set_guide_lines(self._active_guid, guides)
                    self.guide_lines_changed.emit(self._active_guid, guides)
                    self._update_hud()
                    self.update()
                    return

        if event.button() == Qt.LeftButton and not self.guide_draw_mode:
            cx, cy = self.screen_to_canvas(pos.x(), pos.y())
            hits = self.pick_meshes_at_canvas(cx, cy)
            if hits:
                dist_moved = math.hypot(
                    pos.x() - self._last_pick_pos.x(),
                    pos.y() - self._last_pick_pos.y(),
                )
                if dist_moved <= 6.0 and hits == self._last_pick_hits:
                    self._last_pick_idx = (self._last_pick_idx + 1) % len(hits)
                else:
                    self._last_pick_pos = pos
                    self._last_pick_hits = list(hits)
                    self._last_pick_idx = 0
                self.mesh_picked.emit(hits[self._last_pick_idx])
            else:
                self._panning = True
                self.setCursor(Qt.ClosedHandCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.guide_draw_mode and event.button() == Qt.LeftButton:
            self._commit_active_guide_poly()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._panning:
            dx = (pos.x() - self._last_mouse_pos.x()) / max(1e-5, self.zoom)
            dy = (pos.y() - self._last_mouse_pos.y()) / max(1e-5, self.zoom)
            self.cam_x -= dx
            self.cam_y -= dy
            self._last_mouse_pos = pos
            self.update()
            return
        self._last_mouse_pos = pos
        if (
            self.guide_draw_mode
            and (event.buttons() & Qt.LeftButton)
            and self._active_guide_poly
            and self._state is not None
            and self._active_guid
        ):
            mesh = self._state.mesh_by_guid.get(self._active_guid)
            if mesh is not None and mesh.uv_frame is not None:
                if not self._dragging_guide_stroke:
                    if math.hypot(pos.x() - self._guide_press_screen_pos.x(), pos.y() - self._guide_press_screen_pos.y()) > 6.0:
                        self._dragging_guide_stroke = True
                if self._dragging_guide_stroke:
                    last_px, last_py = self._active_guide_poly[-1]
                    last_sx, last_sy = self.canvas_to_screen(*mesh.uv_frame.raster_px_to_canvas_pt(last_px, last_py))
                    if math.hypot(pos.x() - last_sx, pos.y() - last_sy) >= 4.0:
                        cx, cy = self.screen_to_canvas(pos.x(), pos.y())
                        px, py = mesh.uv_frame.canvas_to_raster_px_pt(cx, cy)
                        self._active_guide_poly.append((float(px), float(py)))
                self._hover_canvas_pt = self.screen_to_canvas(pos.x(), pos.y())
                self.update()
                return
        if self.guide_draw_mode and self._active_guide_poly:
            self._hover_canvas_pt = self.screen_to_canvas(pos.x(), pos.y())
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CrossCursor if self.guide_draw_mode else Qt.ArrowCursor)
        if self.guide_draw_mode and event.button() == Qt.LeftButton and self._dragging_guide_stroke:
            self._dragging_guide_stroke = False
            self._commit_active_guide_poly()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = True
            if not self._panning:
                self.setCursor(Qt.OpenHandCursor)
            return
        if self.guide_draw_mode:
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self._commit_active_guide_poly()
                return
            if event.key() == Qt.Key_Escape:
                self._active_guide_poly.clear()
                self.update()
                return
            if event.key() == Qt.Key_Backspace:
                if self._active_guide_poly:
                    self._active_guide_poly.pop()
                    self.update()
                elif self._state is not None and self._active_guid:
                    guides = self._state.get_guide_lines(self._active_guid)
                    if guides:
                        guides.pop()
                        self._state.set_guide_lines(self._active_guid, guides)
                        self.guide_lines_changed.emit(self._active_guid, guides)
                        self.update()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_Space:
            self._space_held = False
            if not self._panning:
                self.setCursor(Qt.CrossCursor if self.guide_draw_mode else Qt.ArrowCursor)
            return
        super().keyReleaseEvent(event)

    def _commit_active_guide_poly(self) -> None:
        if self._state is None or not self._active_guid:
            self._active_guide_poly.clear()
            return
        if len(self._active_guide_poly) >= 2:
            guides = self._state.get_guide_lines(self._active_guid)
            guides.append(list(self._active_guide_poly))
            self._state.set_guide_lines(self._active_guid, guides)
            self.guide_lines_changed.emit(self._active_guid, guides)
        self._active_guide_poly.clear()
        self._update_hud()
        self.update()
