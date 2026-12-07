# PyInstaller spec: onedir, windowed, no UPX.
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent

EXCLUDE_QT = [
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuickWidgets", "PySide6.QtQuick3D",
    "PySide6.QtQuickControls2", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtSql", "PySide6.QtNetwork",
    "PySide6.QtBluetooth", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtPositioning",
    "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtSvg", "PySide6.QtSvgWidgets",
    "PySide6.QtTextToSpeech", "PySide6.QtWebSockets", "PySide6.QtWebView",
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT / "src")],
    binaries=[],
    datas=[],
    hiddenimports=[
        "PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets", "cv2", "numpy", "scipy",
        "scipy.spatial", "triangle", "OpenGL", "OpenGL.platform.win32",
        "OpenGL.arrays.numpymodule", "OpenGL.arrays.ctypesarrays",
        "OpenGL.arrays.lists", "OpenGL.arrays.numbers", "OpenGL.arrays.strings",
        "OpenGL.arrays.nones", "OpenGL.arrays.ctypesparameters",
        "OpenGL.arrays.ctypespointers", "OpenGL.arrays.buffers",
        "cmo3_io", "mesher", "gui", "lxml", "lxml.etree",
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "unittest", "IPython", "matplotlib", "pandas", "setuptools", "pydoc"] + EXCLUDE_QT,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="CMO3_AutoMesher",
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="CMO3_AutoMesher")
