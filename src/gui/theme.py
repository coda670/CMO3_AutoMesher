"""Clean dark studio stylesheet for CMO3 Auto-Mesher."""

DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #1a1d24;
    color: #e4e8f0;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
}

QToolBar {
    background-color: #20242d;
    border-bottom: 1px solid #2e3440;
    spacing: 6px;
    padding: 4px 8px;
}

QToolBar QToolButton {
    background-color: #272c38;
    border: 1px solid #353c4a;
    border-radius: 5px;
    padding: 5px 10px;
    color: #e4e8f0;
}

QToolBar QToolButton:hover {
    background-color: #323949;
    border-color: #4c8bf5;
}

QToolBar QToolButton:checked {
    background-color: #1f4b6e;
    border-color: #38bdf8;
    color: #ffffff;
}

QToolBar QToolButton:disabled {
    color: #656e7f;
    background-color: #20242d;
    border-color: #2a2f3a;
}

QSplitter::handle {
    background-color: #2c313c;
    width: 4px;
}

QSplitter::handle:hover {
    background-color: #38bdf8;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #14171d;
    border: 1px solid #323846;
    border-radius: 4px;
    padding: 3px 6px;
    color: #edf1f7;
    selection-background-color: #2563eb;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QPushButton {
    background-color: #282e3a;
    border: 1px solid #3a4252;
    border-radius: 5px;
    padding: 5px 10px;
    color: #e6eaf2;
}

QPushButton:hover {
    background-color: #323a4a;
    border-color: #5b9cf6;
}

QPushButton:checked {
    background-color: #1d4ed8;
    border-color: #60a5fa;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#primaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#primaryBtn:hover {
    background-color: #0369a1;
}

QPushButton#accentBtn {
    background-color: #0f766e;
    border-color: #2dd4bf;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#accentBtn:hover {
    background-color: #115e59;
}

QTreeWidget {
    background-color: #161920;
    border: 1px solid #2b303b;
    border-radius: 4px;
    alternate-background-color: #191d25;
    outline: 0;
}

QTreeWidget::item {
    padding: 3px 4px;
}

QTreeWidget::item:selected {
    background-color: #1e3a5f;
    color: #ffffff;
}

QHeaderView::section {
    background-color: #20242d;
    color: #a9b4c7;
    border: none;
    border-bottom: 1px solid #2e3440;
    padding: 4px 6px;
    font-weight: 600;
}

QGroupBox {
    background-color: #1f232c;
    border: 1px solid #2f3542;
    border-radius: 6px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #cbd5e1;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
    color: #38bdf8;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #2f3644;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #e2e8f0;
    border: 1px solid #38bdf8;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background: #161920;
    width: 8px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #353c4b;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}

QScrollBar:horizontal {
    background: #161920;
    height: 8px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background: #353c4b;
    border-radius: 4px;
    min-width: 24px;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

QFrame#metricsBar {
    background-color: #14171e;
    border-top: 1px solid #2e3440;
    border-radius: 0px;
}

QStatusBar {
    background-color: #161920;
    border-top: 1px solid #2b303b;
    color: #94a3b8;
}
"""
