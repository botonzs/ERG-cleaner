# Packaging ERG Cleaner (`egerg/app_simple.py`)

| File | What it is |
|---|---|
| `requirements-app.txt` | The only packages the app needs, plus PyInstaller; the build uses a clean environment with just these |
| `build_windows.ps1` | Builds `dist/ERG_Cleaner_Windows.zip` (folder with `ERG Cleaner.exe` + the guide) |
| `build_mac.sh` | Builds `dist/ERG_Cleaner_macOS_<arch>.zip` (`ERG Cleaner.app` + the guide); must run on a Mac |
| `../../.github/workflows/build-erg-cleaner.yml` | GitHub Actions workflow that builds both on GitHub's machines |
| `make_icon.py`, `icon.png`, `icon.ico` | The app icon |
| `make_test_recording.py` | A made-up recording in the real file format, for checking a build without data |
| `guide/` | The English user guide (`ERG_Cleaner_User_Guide.tex` -> `.pdf`) and its screenshots |
| `guide_screenshots_v2.py` | Retakes the screenshots: `python egerg/packaging/guide_screenshots_v2.py <recording.csv>` (screen must be unlocked; needs Pillow and a real recording) |

## Windows
From the repository root in PowerShell:

    powershell -ExecutionPolicy Bypass -File egerg\packaging\build_windows.ps1

## macOS
On a Mac, with Python 3.11+ from python.org, from the repository root:

    bash egerg/packaging/build_mac.sh

The app works on Macs of the kind it was built on (Apple silicon or Intel).

## On GitHub
Actions -> "Build ERG Cleaner" -> "Run workflow". The zips are under "Artifacts" on the run's page.
To publish a build, attach the zip to a Release (it is ~90 MB, too large to keep in the repository).

## Checking a build without a screen

    "ERG Cleaner.exe" --selftest <recording.csv> <out_cycles.csv>

loads the recording hidden, draws every tab, saves, and writes `<out_cycles>_selftest.txt`
(`OK` or the error); exit code 0 on success.

## Notes
- Neither build is code-signed, so Windows SmartScreen and macOS Gatekeeper warn on first start;
  the guide tells the user what to click.
- The guide PDF is rebuilt with `pdflatex ERG_Cleaner_User_Guide.tex` (twice) in `guide/`.
