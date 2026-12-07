"""Left-hand Part & ArtMesh hierarchy tree with search, multi-select, and badges."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cmo3_io import ArtMeshInfo, PartInfo

from .state import ProjectState

ROLE_KIND = Qt.UserRole + 1  # "part" or "mesh"
ROLE_GUID = Qt.UserRole + 2


class LayerTreeWidget(QWidget):
    """Hierarchical Part/ArtMesh tree supporting search, visibility toggles, and multi-select."""

    active_mesh_changed = Signal(str)
    selection_changed = Signal(list)
    selection_state_changed = Signal(str, list)
    visibility_toggled = Signal(list)  # list[tuple[str, bool]]
    batch_apply_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state: ProjectState | None = None
        self._mesh_items: dict[str, QTreeWidgetItem] = {}
        self._part_items: dict[str, QTreeWidgetItem] = {}
        self._suppress_item_changed = False
        self._suppress_selection = False
        self._last_emitted_sel: tuple[str, tuple[str, ...]] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header_row = QHBoxLayout()
        title_lbl = QLabel("图层与部件树")
        title_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #e2e8f0;")
        self.count_label = QLabel("0 部件")
        self.count_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        header_row.addWidget(title_lbl)
        header_row.addStretch()
        header_row.addWidget(self.count_label)
        layout.addLayout(header_row)

        search_row = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("搜索部件或图层名称 / ID...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._apply_filter)
        search_row.addWidget(self.search_input)
        layout.addLayout(search_row)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["部件 / 图层", "顶点"])
        self.tree.setIndentation(11)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.tree.setTextElideMode(Qt.ElideRight)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(44)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        self.tree.setColumnWidth(1, 66)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        if self.tree.selectionModel() is not None:
            self.tree.selectionModel().selectionChanged.connect(
                lambda _sel, _desel: self._on_selection_changed()
            )
        self.tree.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.tree, 1)

        footer_row = QHBoxLayout()
        self.selection_summary = QLabel("未选择部件")
        self.selection_summary.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.batch_btn = QPushButton("应用到已选")
        self.batch_btn.setObjectName("accentBtn")
        self.batch_btn.setEnabled(False)
        self.batch_btn.clicked.connect(self.batch_apply_requested.emit)
        footer_row.addWidget(self.selection_summary, 1)
        footer_row.addWidget(self.batch_btn)
        layout.addLayout(footer_row)

    def populate(self, state: ProjectState) -> None:
        """Rebuild the Part/ArtMesh tree from *state.doc* preserving Cubism hierarchy."""
        self._state = state
        self._mesh_items.clear()
        self._part_items.clear()
        self._last_emitted_sel = None

        self._suppress_item_changed = True
        self._suppress_selection = True
        self.tree.clear()

        doc = state.doc
        if doc is None:
            self.count_label.setText("0 部件")
            self.selection_summary.setText("未加载工程")
            self.batch_btn.setEnabled(False)
            self._suppress_item_changed = False
            self._suppress_selection = False
            return

        part_by_guid: dict[str, PartInfo] = {p.guid_uuid: p for p in doc.parts if p.guid_uuid}
        mesh_by_guid: dict[str, ArtMeshInfo] = {m.guid_uuid: m for m in doc.art_meshes if m.guid_uuid}
        visited_parts: set[str] = set()
        visited_meshes: set[str] = set()

        def make_part_item(part: PartInfo, parent_widget: QTreeWidget | QTreeWidgetItem) -> QTreeWidgetItem:
            item = QTreeWidgetItem(parent_widget)
            item.setText(0, part.name or part.part_id or "Part")
            item.setData(0, ROLE_KIND, "part")
            item.setData(0, ROLE_GUID, part.guid_uuid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            item.setCheckState(0, Qt.Checked if part.is_visible else Qt.Unchecked)
            item.setForeground(0, QBrush(QColor("#cbd5e1")))
            self._part_items[part.guid_uuid] = item
            part_path = self._hierarchy_path(item)
            part_tip = f"路径: {part_path}\nPart ID: {part.part_id}\n子节点数: {len(part.child_guids)}"
            item.setToolTip(0, part_tip)
            item.setToolTip(1, part_tip)
            return item

        def make_mesh_item(mesh: ArtMeshInfo, parent_widget: QTreeWidget | QTreeWidgetItem) -> QTreeWidgetItem:
            item = QTreeWidgetItem(parent_widget)
            item.setData(0, ROLE_KIND, "mesh")
            item.setData(0, ROLE_GUID, mesh.guid_uuid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable | Qt.ItemIsEnabled)
            vis = state.is_mesh_visible(mesh.guid_uuid)
            item.setCheckState(0, Qt.Checked if vis else Qt.Unchecked)
            self._mesh_items[mesh.guid_uuid] = item
            self._update_mesh_item_display(item, mesh, state)
            return item

        def build_subtree(guid: str, parent_widget: QTreeWidget | QTreeWidgetItem) -> None:
            if guid in mesh_by_guid and guid not in visited_meshes:
                visited_meshes.add(guid)
                make_mesh_item(mesh_by_guid[guid], parent_widget)
                return
            part = part_by_guid.get(guid)
            if part is None or guid in visited_parts:
                return
            visited_parts.add(guid)
            p_item = make_part_item(part, parent_widget)
            for cg in part.child_guids:
                build_subtree(cg, p_item)

        roots = [p for p in doc.parts if not p.parent_guid_uuid or p.parent_guid_uuid not in part_by_guid]
        for root_part in roots:
            if root_part.guid_uuid:
                build_subtree(root_part.guid_uuid, self.tree)

        for p in doc.parts:
            if p.guid_uuid and p.guid_uuid not in visited_parts:
                build_subtree(p.guid_uuid, self.tree)

        for m in doc.art_meshes:
            if m.guid_uuid and m.guid_uuid not in visited_meshes:
                visited_meshes.add(m.guid_uuid)
                parent_item = self._part_items.get(m.parent_part_guid or "")
                make_mesh_item(m, parent_item if parent_item is not None else self.tree)

        # Expand top 2 levels by default for quick overview
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            top.setExpanded(True)
            for j in range(top.childCount()):
                top.child(j).setExpanded(True)

        self.count_label.setText(f"{len(doc.art_meshes)} 部件")
        self._suppress_item_changed = False
        self._suppress_selection = False
        self._apply_filter(self.search_input.text())
        self._on_selection_changed()

    @staticmethod
    def _hierarchy_path(item: QTreeWidgetItem) -> str:
        parts: list[str] = []
        cur: QTreeWidgetItem | None = item
        while cur is not None:
            txt = cur.text(0).strip()
            if txt:
                parts.append(txt)
            cur = cur.parent()
        parts.reverse()
        return " / ".join(parts)

    def _update_mesh_item_display(
        self,
        item: QTreeWidgetItem,
        mesh: ArtMeshInfo,
        state: ProjectState,
    ) -> None:
        title = mesh.name or mesh.drawable_id
        item.setText(0, title)

        icons: list[str] = []
        status_notes: list[str] = []
        full_path = self._hierarchy_path(item) or title
        tips: list[str] = [
            f"路径: {full_path}",
            f"ID: {mesh.drawable_id}",
            f"顶点: {mesh.vertex_count}, 三角: {mesh.triangle_count}",
        ]
        if mesh.uv_frame is not None:
            tips.append(f"UV 帧: {mesh.uv_frame.frame.value} ({mesh.uv_frame.image_width}×{mesh.uv_frame.image_height})")
        if mesh.guid_uuid in state.modified_guids:
            icons.append("●")
            status_notes.append("已修改")
        if mesh.binding_guard.is_bound:
            icons.append("🔒")
            status_notes.append("已绑定保护: " + ", ".join(mesh.binding_guard.reasons))
        if mesh.guid_uuid in state.guide_lines_by_guid:
            icons.append("✎")
            status_notes.append(f"手绘引导线: {len(state.guide_lines_by_guid[mesh.guid_uuid])} 条")
        if status_notes:
            tips.extend(status_notes)

        info_text = f"{mesh.vertex_count} {''.join(icons)}" if icons else str(mesh.vertex_count)
        item.setText(1, info_text)
        item.setTextAlignment(1, Qt.AlignRight | Qt.AlignVCenter)
        if mesh.guid_uuid in state.modified_guids:
            item.setForeground(1, QBrush(QColor("#38bdf8")))
        elif mesh.binding_guard.is_bound:
            item.setForeground(1, QBrush(QColor("#fbbf24")))
        else:
            item.setForeground(1, QBrush(QColor("#94a3b8")))

        if mesh.binding_guard.is_bound:
            item.setForeground(0, QBrush(QColor("#fde68a")))
        else:
            item.setForeground(0, QBrush(QColor("#e2e8f0")))
        tip_text = "\n".join(tips)
        item.setToolTip(0, tip_text)
        item.setToolTip(1, tip_text)

    def refresh_mesh_item(self, guid: str) -> None:
        if self._state is None:
            return
        item = self._mesh_items.get(guid)
        mesh = self._state.mesh_by_guid.get(guid)
        if item is not None and mesh is not None:
            self._suppress_item_changed = True
            self._update_mesh_item_display(item, mesh, self._state)
            self._suppress_item_changed = False

    def refresh_all_items(self) -> None:
        if self._state is None:
            return
        self._suppress_item_changed = True
        for guid, item in self._mesh_items.items():
            mesh = self._state.mesh_by_guid.get(guid)
            if mesh is not None:
                self._update_mesh_item_display(item, mesh, self._state)
        self._suppress_item_changed = False

    def select_guid(self, guid: str) -> None:
        """Select a single ArtMesh by *guid*, expand ancestors, and scroll it into view."""
        item = self._mesh_items.get(guid)
        if item is None:
            return
        self._suppress_selection = True
        self.tree.clearSelection()
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(item, 0, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows)
        item.setSelected(True)
        self.tree.scrollToItem(item, QAbstractItemView.PositionAtCenter)
        self._suppress_selection = False
        self._on_selection_changed()

    def get_selected_mesh_guids(self) -> list[str]:
        """Return deduplicated ArtMesh GUIDs from current selection (expanding visible Part children)."""
        ordered: list[str] = []
        seen: set[str] = set()

        def collect_descendants(item: QTreeWidgetItem, from_folder: bool) -> None:
            kind = item.data(0, ROLE_KIND)
            guid = item.data(0, ROLE_GUID)
            if kind == "mesh" and guid and guid not in seen:
                if from_folder and self._state is not None and not self._state.is_mesh_visible(guid):
                    return
                seen.add(guid)
                ordered.append(guid)
                return
            if kind == "part" and from_folder and item.checkState(0) != Qt.Checked:
                return
            for i in range(item.childCount()):
                collect_descendants(item.child(i), from_folder=True)

        for item in self.tree.selectedItems():
            kind = item.data(0, ROLE_KIND)
            collect_descendants(item, from_folder=(kind == "part"))
        return ordered

    def _on_selection_changed(self) -> None:
        if self._suppress_selection:
            return
        guids = self.get_selected_mesh_guids()
        active_guid = ""
        cur = self.tree.currentItem()
        if cur is not None and cur.isSelected() and cur.data(0, ROLE_KIND) == "mesh":
            active_guid = cur.data(0, ROLE_GUID) or ""
        if not active_guid and guids:
            active_guid = guids[0]

        sig_key = (active_guid, tuple(guids))
        if sig_key == self._last_emitted_sel:
            return
        self._last_emitted_sel = sig_key

        n_sel = len(guids)
        if n_sel == 0:
            self.selection_summary.setText("未选择部件")
            self.batch_btn.setText("应用到已选")
        elif n_sel == 1 and self._state is not None:
            m = self._state.mesh_by_guid.get(guids[0])
            name = (m.name or m.drawable_id) if m else guids[0]
            self.selection_summary.setText(f"已选: {name}")
            self.batch_btn.setText("应用到已选 (1)")
        else:
            self.selection_summary.setText(f"已选 {n_sel} 个部件")
            self.batch_btn.setText(f"应用到已选 ({n_sel})")

        self.batch_btn.setEnabled(n_sel > 0)
        self.selection_state_changed.emit(active_guid, guids)
        self.selection_changed.emit(guids)
        self.active_mesh_changed.emit(active_guid)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._suppress_item_changed or column != 0 or self._state is None:
            return
        checked = item.checkState(0) == Qt.Checked
        kind = item.data(0, ROLE_KIND)
        guid = item.data(0, ROLE_GUID)
        updates: list[tuple[str, bool]] = []

        self._suppress_item_changed = True
        try:
            if kind == "mesh" and guid:
                self._state.set_mesh_visible(guid, checked)
                updates.append((guid, checked))
            elif kind == "part":
                def apply_recursive(node: QTreeWidgetItem) -> None:
                    node.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
                    n_kind = node.data(0, ROLE_KIND)
                    n_guid = node.data(0, ROLE_GUID)
                    if n_kind == "mesh" and n_guid:
                        self._state.set_mesh_visible(n_guid, checked)
                        updates.append((n_guid, checked))
                    for i in range(node.childCount()):
                        apply_recursive(node.child(i))

                apply_recursive(item)
        finally:
            self._suppress_item_changed = False

        if updates:
            self.visibility_toggled.emit(updates)

    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()

        def filter_node(item: QTreeWidgetItem) -> bool:
            kind = item.data(0, ROLE_KIND)
            guid = item.data(0, ROLE_GUID) or ""
            label = item.text(0).lower()
            matches_self = not query or query in label
            if not matches_self and kind == "mesh" and self._state is not None:
                m = self._state.mesh_by_guid.get(guid)
                if m is not None and query in m.drawable_id.lower():
                    matches_self = True

            any_child_visible = False
            for i in range(item.childCount()):
                if filter_node(item.child(i)):
                    any_child_visible = True

            visible = matches_self or any_child_visible
            item.setHidden(not visible)
            if query and any_child_visible:
                item.setExpanded(True)
            return visible

        for i in range(self.tree.topLevelItemCount()):
            filter_node(self.tree.topLevelItem(i))
