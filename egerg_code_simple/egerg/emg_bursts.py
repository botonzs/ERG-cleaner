"""The second rhythm's high-frequency bursts, taken out of the residual by a gate.

The residual carries 105-295 Hz bursts of random phase at one fixed phase of every second-rhythm
beat: EMG-like, and if the second rhythm is breathing, most likely respiratory muscle
activity. A template cannot remove them (each burst has another phase), so this is a gated
filter instead: inside the rhythm's burst phases the band is scaled down to its level outside
them, and what is taken out is returned, to be added to the second rhythm's model.

This is measured signal, not a model: whatever lies in the band at those moments goes with it,
up to the background level. Two guards keep it to the bursts:
  * the phase gate: only the phases of the rhythm's cycle where the band's mean envelope rises
    (found from the recording itself); nothing when the envelope hardly depends on the phase;
  * a cap: where the envelope exceeds 'cap' times the background (a spike or an artifact,
    larger than any burst), nothing is taken, so the outlier detectors still see it.
Oscillatory potentials share the band; they are stimulus-locked while the bursts drift against
the clock, so in the clock-locked average the gate takes a random, partial bite of them.
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, iirnotch, sosfiltfilt

BAND = (105.0, 295.0)
BINS = 64


def burst_band(x, fs, band=BAND):
    """The band, zero phase, with the 50 Hz mains harmonics inside it notched out."""
    y = sosfiltfilt(butter(4, band, btype='band', fs=fs, output='sos'), np.asarray(x, dtype=float))
    for k in range(int(np.ceil(band[0] / 50)), int(band[1] // 50) + 1):
        b, a = iirnotch(50.0 * k, 50.0 * k / 6.0, fs=fs)
        y = filtfilt(b, a, y)
    return y


def _smooth(x, width):
    width = max(int(width), 1)
    return np.convolve(x, np.ones(width) / width, mode='same') if width > 1 else x


def rhythm_bursts(residual, fs, rhythm_track, band=BAND, min_modulation=1.5, gate_level=0.3,
                  widen=3, cap=10.0, smooth_s=0.01):
    """The bursts in 'residual' (no clock part, no second rhythm, no fast train) tied to the
    second rhythm's followed phase 'rhythm_track'. Returns a dict:

      'burst'      the part taken out (add it to the rhythm's model, subtract it from the residual)
      'gain'       the gate's gain per sample (0 = untouched, 1 = the band removed)
      'profile'    the band's mean envelope over the rhythm's cycle (BINS phase bins)
      'gate'       the phase gate over the same bins (0-1)
      'modulation' profile max / min; below 'min_modulation' nothing is taken
      'background' the envelope's median outside the gate
      'share'      share of the residual's band power taken out (1 - after / before)
      'capped'     share of the gated samples left alone because of the cap
    """
    x = np.asarray(residual, dtype=float)
    n = len(x)
    hb = burst_band(x, fs, band)
    env = _smooth(np.abs(hilbert(hb)), smooth_s * fs)
    track = np.asarray(rhythm_track, dtype=float)
    phase = (track / (2 * np.pi)) % 1.0
    bins = np.minimum((phase * BINS).astype(int), BINS - 1)
    edge = min(int(2 * fs), n // 4)
    inner = np.zeros(n, dtype=bool)
    inner[edge:n - edge] = True
    counts = np.bincount(bins[inner], minlength=BINS)
    profile = np.bincount(bins[inner], weights=env[inner], minlength=BINS) / np.maximum(counts, 1)
    empty = {'burst': np.zeros(n), 'gain': np.zeros(n), 'profile': profile,
             'gate': np.zeros(BINS), 'modulation': float(profile.max() / max(profile.min(), 1e-30)),
             'background': float(np.median(env)), 'share': 0.0, 'capped': 0.0}
    if empty['modulation'] < min_modulation:
        return empty
    level = profile.min() + gate_level * (profile.max() - profile.min())
    gate = (profile > level).astype(float)
    for _ in range(int(widen)):                      # widen by 'widen' bins on each side
        gate = np.maximum(gate, np.maximum(np.roll(gate, 1), np.roll(gate, -1)))
    taper = np.hanning(7)[1:-1]
    taper = taper / taper.sum()
    wrapped = np.concatenate([gate[-2:], gate, gate[:2]])       # circular: the cycle wraps round
    gate = np.clip(np.convolve(wrapped, taper, mode='valid'), 0.0, 1.0)
    w = np.interp(phase * BINS, np.arange(BINS) + 0.5, gate, period=BINS)
    outside = inner & (w < 0.05)
    background = float(np.median(env[outside])) if outside.any() else float(np.median(env))
    gain = w * np.clip(1.0 - background / np.maximum(env, 1e-30), 0.0, 1.0)
    big = env > cap * background
    capped = float(np.mean(big[w > 0.5])) if np.any(w > 0.5) else 0.0
    gain[big] = 0.0
    gain = np.clip(_smooth(gain, smooth_s * fs), 0.0, 1.0)
    burst = gain * hb
    share = float(1.0 - np.sum((hb - burst)[inner] ** 2) / max(np.sum(hb[inner] ** 2), 1e-30))
    return {'burst': burst, 'gain': gain, 'profile': profile, 'gate': gate,
            'modulation': empty['modulation'], 'background': background, 'share': share,
            'capped': capped}
