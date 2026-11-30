"""Writes a made-up recording in the format of the real ones, for checking a packaged build
where no real data is at hand (e.g. on a build server).

    python egerg/packaging/make_test_recording.py <out.csv>

60 s at 2048 Hz in sweeps of 2048 samples: an ERG-like response to a 4 Hz light, a slow 2 Hz
second rhythm with a wandering rate, a 7 Hz train of sharp events, noise, and two artifacts.
"""
import sys

import numpy as np

FS, LIGHT, SWEEP, SECONDS = 2048, 4.0, 2048, 60
rng = np.random.default_rng(0)
n = FS * SECONDS
t = np.arange(n) / FS
period = int(FS / LIGHT)
u = np.arange(period) / FS
erg = (-20 * np.exp(-((u - 0.03) / 0.008) ** 2) + 40 * np.exp(-((u - 0.07) / 0.02) ** 2)
       - 10 * np.exp(-((u - 0.15) / 0.05) ** 2)) * 1e-6
signal = np.tile(erg, n // period)
rate = 2.0 + 0.2 * np.sin(2 * np.pi * t / 17)
signal += 60e-6 * np.sin(2 * np.pi * np.cumsum(rate) / FS)
for centre in np.arange(0.05, SECONDS, 1 / 7.0) * FS:
    k = np.arange(-20, 21)
    idx = (int(centre) + k).clip(0, n - 1)
    signal[idx] -= 30e-6 * np.exp(-(k / 6.0) ** 2)
signal += 8e-6 * rng.standard_normal(n)
signal[int(20.3 * FS):int(20.4 * FS)] += 300e-6          # a movement-like bump
signal[int(41 * FS):int(41.25 * FS)] *= 0.05             # a dropout

curves = signal.reshape(-1, SWEEP).T
with open(sys.argv[1], "w", encoding="windows-1252", newline="") as fh:
    fh.write(f"Samples;{SWEEP};Curves ;{curves.shape[1]};SampleDist;{1 / FS:.4E};"
             f"Stimulus;Flimmer {LIGHT:g}Hz\r\n")
    fh.write("Point;" + ";".join(f"Curve_{i + 1}" for i in range(curves.shape[1])) + "\r\n")
    for i in range(SWEEP):
        fh.write(f"{i + 1};" + ";".join(f"{v:.4E}" for v in curves[i]) + "\r\n")
    fh.write("END OF FILE\r\n")
print("wrote", sys.argv[1])
