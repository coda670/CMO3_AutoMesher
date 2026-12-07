"""Non-modal batch review dialog for jumping directly to flagged ArtMeshes."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)


class BatchReviewDialog(QDialog):
    """Floating non-modal checklist allowing one-click navigation to review/failed ArtMeshes."""

    mesh_selected = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowTitle("批量布点复查清单")
        self.resize(440, 340)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.summary_label = QLabel("", self)
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.hint_label = QLabel("点击任意条目将在左侧图层树选中并居中画布聚焦（不关闭本窗口）：", self)
        self.hint_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        self.list_widget = QListWidget(self)
        self.list_widget.itemClicked.connect(self._on_item_activated)
        self.list_widget.itemActivated.connect(self._on_item_activated)
        layout.addWidget(self.list_widget, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.close_btn = QPushButton("关闭", self)
        self.close_btn.clicked.connect(self.close)
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)

    def set_report(
        self,
        title: str,
        succeeded_count: int,
        review_items: list[tuple[str, str, str]],
        failed_items: list[tuple[str, str, str]],
    ) -> None:
        """Populate summary counts and clickable review/failed ArtMesh rows."""
        self.setWindowTitle(title or "批量布点复查清单")
        parts = [f"已应用新网格：{succeeded_count} 个"]
        if review_items:
            parts.append(f"建议复查（已写入网格）：{len(review_items)} 个")
        if failed_items:
            parts.append(f"几何异常/未替换：{len(failed_items)} 个")
        self.summary_label.setText(" | ".join(parts))

        self.list_widget.clear()
        for guid, name, reason in review_items:
            item = QListWidgetItem(f"[复查] {name} — {reason}")
            item.setData(Qt.UserRole, guid)
            item.setForeground(QColor("#fbbf24"))
            self.list_widget.addItem(item)
        for guid, name, reason in failed_items:
            item = QListWidgetItem(f"[失败] {name} — {reason}")
            item.setData(Qt.UserRole, guid)
            item.setForeground(QColor("#f87171"))
            self.list_widget.addItem(item)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        guid = item.data(Qt.UserRole)
        if isinstance(guid, str) and guid:
            self.mesh_selected.emit(guid)
