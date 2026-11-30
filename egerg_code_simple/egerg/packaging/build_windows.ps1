# Builds ERG Cleaner (egerg/app_simple.py) for Windows: a folder with "ERG Cleaner.exe", zipped
# together with the user guide.
#
# Run from the project root in PowerShell:
#     powershell -ExecutionPolicy Bypass -File egerg\packaging\build_windows.ps1
#
# It makes its own clean Python environment (only what the app needs, see requirements-app.txt), so
# the large packages of the development environment (torch, ...) are not packed in.
# Output: egerg\packaging\dist\ERG_Cleaner_Windows.zip

param(
    [string]$Python = "python",
    [string]$Work = "$env:TEMP\erg_cleaner_build",
    [string]$UseEnv = ""          # an existing environment with requirements-app.txt installed
)
$ErrorActionPreference = "Stop"
$root = (Get-Location).Path
$pack = Join-Path $root "egerg\packaging"
$dist = Join-Path $pack "dist"
$envDir = if ($UseEnv) { $UseEnv } else { Join-Path $Work "env" }

if (-not (Test-Path (Join-Path $envDir "Scripts\python.exe"))) {
    & $Python -m venv $envDir
    & "$envDir\Scripts\python.exe" -m pip install --quiet --upgrade pip
    & "$envDir\Scripts\python.exe" -m pip install --quiet -r (Join-Path $pack "requirements-app.txt")
}
$py = Join-Path $envDir "Scripts\python.exe"
if (-not (Test-Path (Join-Path $pack "icon.ico"))) { & $py (Join-Path $pack "make_icon.py") }

& $py -m PyInstaller --noconfirm --clean --windowed `
    --name "ERG Cleaner" `
    --icon (Join-Path $pack "icon.ico") `
    --paths (Join-Path $root "egerg") `
    --distpath (Join-Path $Work "dist") --workpath (Join-Path $Work "build") --specpath $Work `
    (Join-Path $root "egerg\app_simple.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

New-Item -ItemType Directory -Force $dist | Out-Null
$stage = Join-Path $Work "stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item -Recurse (Join-Path $Work "dist\ERG Cleaner") $stage
$guide = Join-Path $pack "guide\ERG_Cleaner_User_Guide.pdf"
if (Test-Path $guide) { Copy-Item $guide $stage }
$zip = Join-Path $dist "ERG_Cleaner_Windows.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip
Write-Host "wrote $zip"
