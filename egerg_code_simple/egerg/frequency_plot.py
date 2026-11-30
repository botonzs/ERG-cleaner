"""The frequency-domain view of a recording, for the app's "Frequency" tab.

Three pictures of the same signal:

  - its amplitude spectrum over the whole recording (Hann window, one FFT), with the stimulus
    clock's harmonics, the second rhythm's harmonics as bands (its rate wanders) and the
    mains lines marked. The clock gives sharp lines, the wandering rhythm smeared bands;
  - the stimulus harmonics of the cycles cut at the clock: amplitude and phase of the average
    cycle at k * f_stimulus, and the inter-trial coherence (ITC) of each
    harmonic over the cycles. A periodic response has a phase spectrum only at these
    harmonics, and the ITC says which of them are really locked to the light (about 1/sqrt(N)
    for a component that is not);
  - a scrollable complex Morlet scalogram of a window, with the clock's harmonics and the
    followed rate of the second rhythm times k drawn over it: the two rhythms as straight lines
    and wandering curves. Amplitude on a log colour scale (the 4 Hz band would hide the rest), or
    phase measured against the nearest stimulus harmonic (a stroboscope at the clock): a
    component locked to the light keeps one colour, the second rhythm cycles through the colours
    at its distance from the harmonic.
"""

import numpy as np
import pywt
from matplotlib.colors import LogNorm
from scipy.signal import decimate

from epoching import extract_cycles

WAVELET = 'cmor1.5-1.0'
CLOCK_COLOUR, RHYTHM_COLOUR = '#1f4fd8', '#d8541f'


def amplitude_spectrum(x, fs):
    """One-sided amplitude spectrum (same units as x) of the whole signal under a Hann window."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    window = np.hanning(len(x))
    spectrum = np.fft.rfft(x * window) * 2 / window.sum()
    return np.fft.rfftfreq(len(x), 1 / fs), spectrum


def stimulus_harmonics(x, fs, period, n_harmonics):
    """Per harmonic k = 1..n of the clock: frequency, amplitude and phase of the average cycle,
    and the ITC of that harmonic over the cycles. Also the number of cycles."""
    cycles, _ = extract_cycles(np.asarray(x, dtype=float), period, offset=0.0,
                               length=int(round(period)))
    coefficients = np.fft.rfft(cycles, axis=0)[1:n_harmonics + 1]
    mean = coefficients.mean(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        unit = coefficients / np.abs(coefficients)
    itc = np.abs(np.nanmean(unit, axis=1))
    frequency = np.arange(1, len(mean) + 1) * fs / period
    return frequency, 2 * np.abs(mean) / cycles.shape[0], np.degrees(np.angle(mean)), itc, cycles.shape[1]


def scalogram(x, fs, start_s, width_s, f_max, f_min=1.0, n_freqs=90, pad_s=1.0):
    """Complex Morlet CWT of [start, start + width]; computed on a padded stretch and cropped so
    the window's edges are not distorted, after decimating to about 4 * f_max."""
    x = np.asarray(x, dtype=float)
    q = max(1, int(fs // (4 * f_max)))
    pad = int(pad_s * fs)
    a = max(int(start_s * fs) - pad, 0)
    b = min(int((start_s + width_s) * fs) + pad, len(x))
    y = x[a:b] - np.mean(x[a:b])
    if q > 1:
        y = decimate(y, q, ftype='fir', zero_phase=True)
    fs_d = fs / q
    freqs = np.geomspace(f_min, min(f_max, 0.45 * fs_d), n_freqs)
    scales = pywt.frequency2scale(WAVELET, freqs / fs_d)
    coefficients, _ = pywt.cwt(y, scales, WAVELET, sampling_period=1 / fs_d, method='fft')
    t = a / fs + np.arange(coefficients.shape[1]) / fs_d
    keep = (t >= start_s) & (t <= start_s + width_s)
    return t[keep], freqs, coefficients[:, keep]


def draw_spectrum(ax, recording, chosen, fs, f_max, clock_hz, rhythm_range, label, split=None):
    """'split' = (low, high) Hz of the frequency-domain rhythm split, shaded when given."""
    f, s_rec = amplitude_spectrum(recording, fs)
    keep = (f >= 0.5) & (f <= f_max)
    ax.semilogy(f[keep], np.abs(s_rec[keep]) * 1e6, color='0.7', lw=0.6, label='recording')
    if chosen is not None:
        _, s = amplitude_spectrum(chosen, fs)
        ax.semilogy(f[keep], np.abs(s[keep]) * 1e6, color='k', lw=0.7, label=label)
    for k in range(1, int(f_max // clock_hz) + 1):
        ax.axvline(k * clock_hz, color=CLOCK_COLOUR, lw=0.8, ls='--', alpha=0.6,
                   label='stimulus harmonics' if k == 1 else None)
    if rhythm_range is not None:
        low, high = rhythm_range
        # the bands widen with k and cover everything beyond the fifth or so
        for k in range(1, min(int(f_max // low), 5) + 1):
            ax.axvspan(k * low, k * high, color=RHYTHM_COLOUR, alpha=0.15, lw=0,
                       label='second rhythm (5-95% of its rate) x 1..5' if k == 1 else None)
    if split is not None:
        ax.axvspan(0.5, split[0], color='0.5', alpha=0.12, lw=0,
                   label='removed by the frequency split')
        ax.axvspan(split[0], split[1], color='0.5', alpha=0.05, lw=0)
    for mains in range(50, int(f_max) + 1, 50):
        ax.axvline(mains, color='0.4', lw=0.8, ls=':', label='mains' if mains == 50 else None)
    ax.set_xlim(0.5, f_max)
    ax.set_xlabel('Hz')
    ax.set_ylabel('amplitude (µV)')
    ax.set_title('amplitude spectrum of the whole recording', fontsize=9)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=0.3)


def draw_harmonics(ax_amp, ax_phase, x, fs, period, f_max, label):
    n = max(1, min(int(f_max * period / fs), int(period) // 2 - 1))
    freq, amp, phase, itc, n_cycles = stimulus_harmonics(x, fs, period, n)
    chance = 1 / np.sqrt(n_cycles)
    width = 0.7 * fs / period
    ax_amp.bar(freq, amp * 1e6, width=width, color=CLOCK_COLOUR, alpha=0.8)
    ax_amp.set_ylabel('µV')
    ax_amp.set_title(f'{label}: the average cycle at each stimulus harmonic ({n_cycles} cycles)',
                     fontsize=9)
    ax_amp.grid(alpha=0.3)
    locked = itc > 3 * chance
    ax_phase.scatter(freq[locked], phase[locked], c=itc[locked], cmap='viridis', vmin=0, vmax=1,
                     s=30, edgecolors='k', linewidths=0.4, label='phase (ITC > 3x chance)')
    ax_phase.scatter(freq[~locked], phase[~locked], color='0.8', s=12,
                     label='phase (not locked)')
    ax_phase.set_ylim(-190, 190)
    ax_phase.set_yticks([-180, -90, 0, 90, 180])
    ax_phase.set_ylabel('phase (°)')
    ax_phase.set_xlabel('Hz')
    twin = ax_phase.twinx()
    twin.plot(freq, itc, color='#2a9d3c', lw=1, marker='.', ms=3, label='ITC')
    twin.axhline(chance, color='#2a9d3c', ls=':', lw=0.8)
    twin.set_ylim(0, 1.05)
    twin.set_ylabel('ITC', color='#2a9d3c')
    twin.grid(False)
    ax_phase.set_title('phase of each harmonic (colour = ITC) and how locked it is across cycles '
                       '(green; dotted = chance)', fontsize=9)
    ax_phase.grid(alpha=0.3)
    ax_amp.set_xlim(0, f_max)
    ax_phase.set_xlim(0, f_max)
    return twin


def draw_window(ax, chosen, recording, label, fs, start_s, width_s, period):
    """The window the scalogram shows, as a signal: the chosen one, with the recording faintly
    behind it when they differ, and the light periods marked, so a feature of the scalogram can
    be found in the waveform above it."""
    a, b = int(start_s * fs), min(int((start_s + width_s) * fs), len(chosen))
    step = max((b - a) // 6000, 1)
    index = np.arange(a, b, step)
    t = index / fs
    if label != 'recording':
        ax.plot(t, (recording[index] - np.mean(recording[a:b])) * 1e6, color='0.8', lw=0.7,
                label='recording')
    ax.plot(t, (chosen[index] - np.mean(chosen[a:b])) * 1e6, color='k', lw=0.9, label=label)
    for start in np.arange(np.ceil(a / period), b / period) * period / fs:
        ax.axvline(start, color=CLOCK_COLOUR, lw=0.5, alpha=0.35)
    ax.set_ylabel('µV')
    ax.set_title('the signal in this window (blue lines: start of each light period)', fontsize=9)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=0.3)
    ax.tick_params(labelbottom=False)


def draw_scalogram(ax, x, fs, start_s, width_s, f_max, mode, clock_hz, track=None):
    t, freqs, coefficients = scalogram(x, fs, start_s, width_s, f_max)
    amplitude = np.abs(coefficients)
    if mode == 'phase':
        # The raw phase turns at every frequency's own rate and only shows stripes. Each row is
        # measured instead against the nearest stimulus harmonic h = k * f_stimulus, i.e. the
        # phase 2 pi h t is taken away (a stroboscope at the stimulus clock): a component locked
        # to the light keeps one colour, and one at another rate f keeps changing colour at
        # |f - h| (the second rhythm at 3.4 Hz near the 4 Hz line: a full turn every 1.7 s).
        harmonic = np.maximum(np.round(freqs / clock_hz), 1) * clock_hz
        relative = coefficients * np.exp(-2j * np.pi * harmonic[:, None] * t[None, :])
        values = np.degrees(np.angle(relative))
        # the phase is noise where there is nothing: blank it where the amplitude is low
        floor = 0.2 * np.percentile(amplitude, 95, axis=1, keepdims=True)
        values = np.where(amplitude >= floor, values, np.nan)
        image = ax.pcolormesh(t, freqs, values, cmap='twilight', vmin=-180, vmax=180,
                              shading='auto', rasterized=True)
        title = ('wavelet phase against the nearest stimulus harmonic (steady colour = locked to '
                 'the light; blank where the amplitude is low)')
    else:
        top = np.percentile(amplitude, 99.8) or 1.0
        image = ax.pcolormesh(t, freqs, amplitude * 1e6, cmap='magma',
                              norm=LogNorm(vmin=top * 1e6 / 300, vmax=top * 1e6),
                              shading='auto', rasterized=True)
        title = 'wavelet amplitude (µV, log colour scale)'
    ax.set_yscale('log')
    for k in range(1, int(f_max // clock_hz) + 1):
        ax.axhline(k * clock_hz, color='w' if mode != 'phase' else 'k', lw=0.6, ls='--', alpha=0.5)
    if track is not None:
        index = np.clip((t * fs).astype(int), 0, len(track) - 1)
        rate = np.gradient(track) * fs / (2 * np.pi)
        for k in range(1, 6):
            curve = k * rate[index]
            if curve.min() > f_max:
                break
            ax.plot(t, curve, color=RHYTHM_COLOUR, lw=1.0, alpha=0.9,
                    label='second rhythm x k (followed)' if k == 1 else None)
        ax.legend(fontsize=7, loc='upper right')
    ax.set_ylim(freqs[0], freqs[-1])
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel('s')
    ax.set_ylabel('Hz')
    ax.set_title(f'{title}; dashed: stimulus harmonics', fontsize=9)
    return image
