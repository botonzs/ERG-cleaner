#!/bin/bash
# Builds ERG Cleaner (egerg/app_simple.py) for macOS: "ERG Cleaner.app", zipped together with the
# user guide. It must run ON a Mac (PyInstaller cannot build a Mac app on Windows).
#
# Needs Python 3.11 or newer from python.org (it brings a working Tk). From the project root:
#     bash egerg/packaging/build_mac.sh
# Output: egerg/packaging/dist/ERG_Cleaner_macOS_<arm64|x86_64>.zip
# The app runs on Macs of the same kind as the one it was built on (Apple silicon or Intel).
set -euo pipefail

PYTHON="${PYTHON:-python3}"
ROOT="$(pwd)"
PACK="$ROOT/egerg/packaging"
WORK="${WORK:-$TMPDIR/erg_cleaner_build}"
ARCH="$(uname -m)"

if [ ! -x "$WORK/env/bin/python" ]; then
    "$PYTHON" -m venv "$WORK/env"
    "$WORK/env/bin/python" -m pip install --quiet --upgrade pip
    "$WORK/env/bin/python" -m pip install --quiet -r "$PACK/requirements-app.txt" pillow
fi
PY="$WORK/env/bin/python"
[ -f "$PACK/icon.png" ] || "$PY" "$PACK/make_icon.py"

"$PY" -m PyInstaller --noconfirm --clean --windowed \
    --name "ERG Cleaner" \
    --icon "$PACK/icon.png" \
    --osx-bundle-identifier hu.bme.ergcleaner \
    --paths "$ROOT/egerg" \
    --distpath "$WORK/dist" --workpath "$WORK/build" --specpath "$WORK" \
    "$ROOT/egerg/app_simple.py"

# a quick check of the built app, without a screen, on a made-up recording
"$PY" "$PACK/make_test_recording.py" "$WORK/test_recording.csv"
"$WORK/dist/ERG Cleaner.app/Contents/MacOS/ERG Cleaner" --selftest \
    "$WORK/test_recording.csv" "$WORK/test_cycles.csv" || true
cat "$WORK/test_cycles_selftest.txt"
grep -q '^OK' "$WORK/test_cycles_selftest.txt"

STAGE="$WORK/stage"
rm -rf "$STAGE" && mkdir -p "$STAGE" "$PACK/dist"
cp -R "$WORK/dist/ERG Cleaner.app" "$STAGE/"
[ -f "$PACK/guide/ERG_Cleaner_User_Guide.pdf" ] && cp "$PACK/guide/ERG_Cleaner_User_Guide.pdf" "$STAGE/"
ZIP="$PACK/dist/ERG_Cleaner_macOS_${ARCH}.zip"
rm -f "$ZIP"
(cd "$STAGE" && ditto -c -k --sequesterRsrc . "$ZIP")
echo "wrote $ZIP"
