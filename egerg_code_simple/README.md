# ERG Cleaner

A desktop program that cleans a continuous mouse ERG recording made with a flickering light, checks
its light periods, and saves the averaged response.

Besides the response to the light, such recordings usually hold two other rhythms that are not
caused by the light: a slow **second rhythm** (most likely breathing picked up by the electrodes)
and a **fast train of sharp events** (most likely the heartbeat). ERG Cleaner:

1. cuts the recording into light periods, using the sampling and light frequency stored in the file;
2. takes out the second rhythm and the fast train (the method is chosen automatically);
3. flags the periods that do not look like the others (movement artifacts, spikes, signal dropouts);
4. lets you review the periods and saves the average of the ones you keep.

The user guide, with screenshots, is
[`egerg/packaging/guide/ERG_Cleaner_User_Guide.pdf`](egerg/packaging/guide/ERG_Cleaner_User_Guide.pdf).

ERG Cleaner is the simplified version of the analysis program written for the master's thesis
"ERG jelek elemzése" (Budapest University of Technology and Economics, 2026).

## Running it from the source

Python 3.11 or newer, with Tk (included in the python.org installers).

```
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python egerg/app_simple.py
```

A recording can also be given on the command line: `python egerg/app_simple.py recording.csv`.

## Building the program (Windows .exe, macOS .app)

- **Windows**, from this folder in PowerShell:
  `powershell -ExecutionPolicy Bypass -File egerg\packaging\build_windows.ps1`
  → `egerg/packaging/dist/ERG_Cleaner_Windows.zip` (the program folder and the guide).
- **macOS**, on a Mac: `bash egerg/packaging/build_mac.sh`
  → `egerg/packaging/dist/ERG_Cleaner_macOS_<arch>.zip`.
- **On GitHub:** the workflow in `.github/workflows/build-erg-cleaner.yml` builds both. Open
  *Actions → Build ERG Cleaner → Run workflow*; the zips appear under *Artifacts* on the run's page.
  Each build is checked on a made-up recording, so no data is needed.

The builds are not code-signed, so Windows SmartScreen and macOS Gatekeeper warn on first start;
the guide says what to click. More in [`egerg/packaging/README.md`](egerg/packaging/README.md).

## Checking it

```
python -m unittest discover -s egerg/tests -t egerg/tests
python egerg/packaging/make_test_recording.py test_recording.csv
python egerg/app_simple.py --selftest test_recording.csv test_cycles.csv
```

The first runs the unit tests (synthetic signals, no data needed). The other two make a made-up
recording in the real file format and run the program on it without a window: it draws every tab,
saves, and writes `test_cycles_selftest.txt` (`OK` or the error).

## Input files

CSV files exported by the ERG recording system: a first row of settings (`Samples`, `SampleDist`,
…), a header row, and the recorded sweeps as columns. The sweeps are consecutive pieces of one
continuous recording and are joined back together. If the file does not state the sampling or the
light frequency, the program asks for it.

## Layout

| Path | What it is |
|---|---|
| `egerg/app_simple.py` | The program (Tk window) |
| `egerg/rhythm.py`, `tracking.py`, `fast_train.py`, `emg_bursts.py` | The stimulus clock, the second rhythm, the fast train, the muscle bursts |
| `egerg/epoching.py`, `recording_io.py`, `acquisition.py` | Cutting into periods, reading and saving files, sampling settings |
| `egerg/residual_outliers.py`, `shape_outliers.py`, `residual_artifacts.py`, `outliers.py` | Finding outlier periods and short artifacts |
| `egerg/frequency_plot.py`, `artifact_plot.py` | Two of the tabs |
| `egerg/tests/` | Unit tests |
| `egerg/packaging/` | Build scripts, icon, user guide |
