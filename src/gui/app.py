"""Application entry point for CMO3 Auto-Mesher GUI."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from .main_window import MainWindow
from .theme import DARK_STYLESHEET


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    fmt = QSurfaceFormat()
    fmt.setStencilBufferSize(8)
    fmt.setSamples(4)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv[:1] + args)
    app.setApplicationName("CMO3 Auto-Mesher")
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()

    if args:
        candidate = Path(args[0])
        if candidate.exists() and candidate.is_file():
            window.load_cmo3(candidate)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
