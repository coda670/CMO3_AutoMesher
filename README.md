# CMO3 Auto-Mesher

Windows desktop tool (PySide6 GUI) that automatically generates meshes for ArtMeshes in Live2D `.cmo3` files.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the GUI

```powershell
$env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -m gui
# optionally pass a file: ... -m gui path\to\model.cmo3
```

## Tests

```powershell
$env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -m unittest discover -s tests
```

Integration tests that use real `.cmo3` files need your own samples placed in `_test_data/` (e.g. `_test_data/test1.cmo3`); they are git-ignored and skipped when missing.

## Build the portable package

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1
```

Output: `dist\CMO3_AutoMesher\` and `release\CMO3_AutoMesher_Portable.zip`. In the portable build, custom presets are saved to `presets.json` next to the `.exe`.
