# Rebuild portable package: powershell -ExecutionPolicy Bypass -File packaging\build_portable.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
Set-Location $root
& $py -m PyInstaller --noconfirm --clean --distpath "$root\dist" --workpath "$root\build" "$root\packaging\CMO3_AutoMesher.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
New-Item -ItemType Directory -Force "$root\release" | Out-Null
$zip = "$root\release\CMO3_AutoMesher_Portable.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$root\dist\CMO3_AutoMesher" -DestinationPath $zip -CompressionLevel Optimal
"{0}  {1:N1} MB" -f $zip, ((Get-Item $zip).Length / 1MB)
