"""The stimulus clock, and removal of a second rhythm that is not driven by the stimulus.

The stimulus runs on a steady clock of exactly 512 samples, four cycles per 2048-sample sweep,
synchronous with the recorder. On top of the stimulus response a recording may carry a second
rhythm at its own, wandering rate, which is not driven by the stimulus.

A component at another rate cancels in the clock-locked average only slowly when its rate is close
to 4 Hz (3.96 Hz beats once in 25 s), so it is removed before averaging: the clock-locked average
is subtracted, the second rhythm is followed in the remainder with tracking.phase_track(), its
average waveform per beat is subtracted from the recording, and the two estimates alternate so
neither absorbs the other.
"""

from dataclasses import dataclass

import numpy as np

from epoching import estimate_period, extract_cycles
from tracking import cut_at, phase_track, tracked_starts, tracking_report

SWEEP = 2048
CLOCK_PERIOD = 512.0           # samples: four stimulus cycles per sweep
SPLIT_EDGES = (0.7, 0.9)       # frequency split: gain 0 below, 1 above, times the light frequency


def clock_cycles(signal, period=CLOCK_PERIOD, offset=0.0):
    """Cycles cut at the stimulus clock, aligned to the sweeps. Returns (cycles, starts)."""
    return extract_cycles(signal, period, offset=offset, length=int(round(period)))


def _floor_ratio(cycles, seed=0):
    """RMS of the average over the RMS of sign-flipped averages (response-free noise floor)."""
    rng = np.random.default_rng(seed)
    average = cycles.mean(axis=1)
    flips = [np.sqrt(np.mean((cycles * np.where(rng.random(cycles.shape[1]) < .5, 1, -1)).mean(axis=1) ** 2))
             for _ in range(20)]
    return float(np.sqrt(np.mean((average - average.mean()) ** 2)) / np.mean(flips))


def find_clock(signal, fs, sweep=SWEEP, f_range=(1.0, 20.0), tolerance=0.8):
    """How many stimulus cycles fit in one sweep, judged by the clock-locked average.

    Every whole number k of cycles per sweep in the search range is tried. The score is the
    covariance between the averages of the first and the second half of the recording, cut at
    sweep / k samples: the power of what repeats in the same way in both halves. Noise adds
    nothing to it, and a slow component drifting against the clock adds nothing or less. A multiple of the
    true period (fewer cycles per sweep) scores the same, a wrong subdivision less, so the largest
    k within 'tolerance' of the best is taken. Returns (period_in_samples, {k: score / best}).
    """
    signal = np.asarray(signal, dtype=float)
    scores = {}
    for k in range(1, 41):
        if f_range[0] <= fs * k / sweep <= f_range[1] and sweep / k >= 16:
            cycles = clock_cycles(signal, sweep / k)[0]
            half = cycles.shape[1] // 2
            first = cycles[:, :half].mean(axis=1)
            second = cycles[:, half:2 * half].mean(axis=1)
            scores[k] = max(float(np.mean((first - first.mean()) * (second - second.mean()))), 0.0)
    best = max(scores.values())
    if best <= 0:
        raise ValueError('no stimulus-locked component at any whole number of cycles per sweep')
    scores = {k: s / best for k, s in scores.items()}
    k = max(k for k, s in scores.items() if s >= tolerance)
    return sweep / k, scores


def clock_strength(signal, period):
    """Sign-flip floor ratio of the clock-locked average (how clearly the clock is there)."""
    return _floor_ratio(clock_cycles(signal, period)[0])


def clock_component(signal, period=CLOCK_PERIOD, offset=0.0):
    """The clock-locked average repeated over the whole recording (the stimulus-locked part)."""
    signal = np.asarray(signal, dtype=float)
    cycles, _ = clock_cycles(signal, period, offset)
    average = cycles.mean(axis=1)
    phase = ((np.arange(len(signal)) - offset) % period)
    return np.interp(phase, np.arange(len(average)), average, period=len(average))


def _reconstruct(template, starts, n):
    """Places one template per beat, each cut off where the next beat starts.

    Beats longer than the template are left at zero and shorter ones are cut mid-waveform, which
    can put steps into the cleaned recording; decompose() uses a phase template instead."""
    out = np.zeros(n)
    grid = np.arange(len(template), dtype=float)
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else start + len(template) - 1
        first, last = int(np.ceil(start)), min(int(np.floor(end)), n - 1, int(start + len(template) - 1))
        if last < first:
            continue
        positions = np.arange(first, last + 1)
        out[positions] = np.interp(positions - start, grid, template)
    return out


def remainder_peak(signal, fs, period=CLOCK_PERIOD, f_range=(0.5, 8.0), smooth_hz=0.05):
    """The strongest rate of what the clock-locked average leaves: the peak of its smoothed
    amplitude spectrum. The remainder has nothing at the exact multiples of the clock, so they
    need no special care.
    """
    x = np.asarray(signal, dtype=float)
    residual = x - clock_component(x, period)
    spectrum = np.abs(np.fft.rfft((residual - residual.mean()) * np.hanning(len(residual))))
    freqs = np.fft.rfftfreq(len(residual), 1.0 / fs)
    width = max(int(round(smooth_hz / freqs[1])), 1)
    spectrum = np.convolve(spectrum, np.ones(width) / width, mode='same')
    inside = (freqs >= f_range[0]) & (freqs <= f_range[1])
    return float(freqs[inside][np.argmax(spectrum[inside])])


def find_rhythm(signal, fs, period=CLOCK_PERIOD, f_range=(1.5, 8.0), exclude=0.005,
                finder='period'):
    """Looks for a second rhythm in what is left after removing the clock-locked part.

    Returns (frequency, report): the dominant rate of the remainder (rates within 'exclude' Hz of
    the clock and its multiples are skipped) and tracking_report() on the remainder, which says
    whether a real periodic process with harmonics is there to follow (the harmonics test).

    finder='period' (the default) takes the rate from estimate_period() over 'f_range';
    finder='spectrum' takes it from remainder_peak() over 0.5-8 Hz, which
    choose_rhythm_pipeline() and the app use.
    """
    residual = np.asarray(signal, dtype=float) - clock_component(signal, period)
    clock_hz = fs / period
    if finder == 'period':
        frequency = estimate_period(residual, fs, f_range=f_range).frequency
    else:
        frequency = remainder_peak(signal, fs, period)
    if np.min(np.abs(frequency / clock_hz - np.round(frequency / clock_hz))) * clock_hz < exclude:
        return frequency, None
    offset = 0.0
    report = tracking_report(residual, fs, fs / frequency, offset, n_shuffle=40)
    return frequency, report


def phase_beats(x, track, points=512):
    """Every beat of the rhythm stretched to 'points' samples between its start and the next.

    The samples are taken where the followed phase reaches 2*pi*(k + j/points). Returns an array
    of shape (beats, points).
    """
    first = np.ceil(track[0] / (2 * np.pi))
    last = np.floor(track[-1] / (2 * np.pi)) - 1
    if last < first:
        return np.zeros((0, points))
    beats = np.arange(first, last + 1)
    targets = 2 * np.pi * (beats[:, None] + np.arange(points)[None, :] / points)
    times = np.interp(targets.ravel(), track, np.arange(len(track), dtype=float))
    return np.interp(times, np.arange(len(x)), x).reshape(targets.shape)


def _phase_template(x, track, points):
    """The rhythm's average waveform as a function of its phase (the mean of phase_beats).
    Beats of every length contribute their whole waveform."""
    beats = phase_beats(x, track, points)
    return beats.mean(axis=0) if len(beats) else np.zeros(points)


def decompose(signal, fs, frequency, period=CLOCK_PERIOD, n_iter=3, smooth_s=2.0, points=512):
    """Splits the recording into the clock-locked part, the second rhythm and the rest.

    Alternates: the clock-locked part is estimated without the rhythm, the rhythm without the
    clock-locked part. The rhythm is rebuilt from its phase template at the followed phase of
    every sample, so it is continuous: beat lengths vary, and a fixed-length template cut off at
    the next beat would leave steps. Returns a dict with 'signal'
    (mean removed), 'clock', 'rhythm', 'cleaned', 'template' (per phase), 'track', 'starts'.
    """
    x = np.asarray(signal, dtype=float) - float(np.mean(signal))
    rhythm = np.zeros_like(x)
    template, track, starts = np.zeros(points), None, np.zeros(0)
    for _ in range(int(n_iter)):
        without_clock = x - clock_component(x - rhythm, period)
        track = phase_track(without_clock, fs, frequency, smooth_s=smooth_s)
        starts = tracked_starts(track)
        if len(starts) < 3:
            break
        template = _phase_template(without_clock, track, points)
        phase = (track / (2 * np.pi)) % 1.0
        rhythm = np.interp(phase * points, np.arange(points), template, period=points)
    clock = clock_component(x - rhythm, period)
    return {"signal": x, "clock": clock, "rhythm": rhythm, "cleaned": x - rhythm,
            "template": template, "track": track, "starts": starts, "method": "model"}


def below_stimulus(signal, fs, stimulus_hz, edges=SPLIT_EDGES):
    """The part of the recording below the light frequency, cut in the frequency domain.

    The gain rises from 0 to 1 along a raised cosine between edges[0] and edges[1] times the
    light frequency over the FFT of the whole recording, and is exactly 1 at the light frequency
    and every multiple of it. The clock-locked average holds nothing but those multiples, so it
    comes out of the split unchanged. Returns (slow part, the rest)."""
    x = np.asarray(signal, dtype=float)
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    low, high = edges[0] * stimulus_hz, edges[1] * stimulus_hz
    ramp = np.clip((freqs - low) / (high - low), 0.0, 1.0)
    rest = np.fft.irfft(spectrum * (0.5 - 0.5 * np.cos(np.pi * ramp)), len(x))
    return x - rest, rest


def split_by_frequency(signal, fs, frequency, period=CLOCK_PERIOD, edges=SPLIT_EDGES,
                       smooth_s=2.0, points=512):
    """The frequency-domain counterpart of decompose(), for a rhythm well below the light
    frequency: 'rhythm' is everything below the split (the rhythm and the slow drift), 'cleaned'
    the rest. Same keys as decompose(); 'track' and 'template' describe the slow part at
    'frequency' for display. 'method' is 'frequency'."""
    x = np.asarray(signal, dtype=float) - float(np.mean(signal))
    slow, rest = below_stimulus(x, fs, fs / period, edges)
    track = phase_track(slow, fs, frequency, smooth_s=smooth_s)
    starts = tracked_starts(track)
    return {"signal": x, "clock": clock_component(rest, period), "rhythm": slow, "cleaned": rest,
            "template": _phase_template(slow, track, points), "track": track, "starts": starts,
            "method": "frequency"}


@dataclass
class RhythmChoice:
    """Which of the two pipelines to use for this recording, and why."""

    frequency: float               # Hz, the remainder's peak
    frequency_range: tuple         # 5th-95th percentile of its followed rate, Hz
    stimulus_hz: float
    slow_share: float              # share of the remainder's power below the split
    report: object                 # tracking_report() on the remainder (the harmonics test)
    method: str                    # 'frequency', 'model' or 'keep'
    reason: str

    @property
    def separable(self):
        return self.frequency_range[1] < SPLIT_EDGES[0] * self.stimulus_hz

    @property
    def worth_applying(self):
        return self.method != 'keep'


def choose_rhythm_pipeline(signal, fs, period=CLOCK_PERIOD, min_share=0.2):
    """Looks for a second rhythm and picks how to remove it, if at all.

    * The rhythm wanders entirely below SPLIT_EDGES[0] times the light frequency and carries at
      least 'min_share' of the remainder's power: split it off in the frequency domain. This
      cannot touch the clock-locked average, so no test of the average is needed.
    * Otherwise it overlaps the response's band: follow its
      beats in the time domain (decompose()) if the harmonics test accepts that.
    * Otherwise keep it.

    The harmonics test asks only whether following the rhythm lines up its harmonics better than
    a fixed period. A near-sinusoidal rhythm has no harmonics to line up, so the test rejects it
    however large it is, which is why the frequency-domain split is checked first.
    """
    x = np.asarray(signal, dtype=float)
    frequency, report = find_rhythm(x, fs, period, finder='spectrum')
    stimulus_hz = fs / period
    remainder = x - clock_component(x, period)
    remainder = remainder - remainder.mean()
    slow, _ = below_stimulus(remainder, fs, stimulus_hz)
    share = float(np.sum(slow ** 2) / np.sum(remainder ** 2))
    rate = np.gradient(phase_track(remainder, fs, frequency)) * fs / (2 * np.pi)
    edge = min(int(2 * fs), len(rate) // 4)
    rate = rate[edge:len(rate) - edge] if edge else rate
    span = (float(np.percentile(rate, 5)), float(np.percentile(rate, 95)))
    cut = SPLIT_EDGES[0] * stimulus_hz
    tested = report is not None and report.worth_applying
    if span[1] < cut and share >= min_share:
        method = 'frequency'
        reason = (f'the rhythm stays below {cut:.1f} Hz and holds {share:.0%} of what the '
                  'average leaves: split it off in the frequency domain (the average is untouched)')
    elif tested:
        method = 'model'
        reason = ('the rhythm reaches the light frequency band; following its beats lines up its '
                  f'harmonics ({report.harmonic_gain:.2f}x, p={report.p_value:.3f}): remove it '
                  'beat by beat')
    else:
        method = 'keep'
        if span[1] < cut:
            reason = f'the slow part holds only {share:.0%} of what the average leaves: keep it'
        else:
            reason = ('the rhythm reaches the light frequency band and following it does not line '
                      'up its harmonics: keep it')
    return RhythmChoice(frequency, span, stimulus_hz, share, report, method, reason)


def remove_rhythm(signal, fs, frequency, period=CLOCK_PERIOD, n_iter=3, smooth_s=2.0):
    """Subtracts the second rhythm at 'frequency' Hz. Returns (cleaned, rhythm, template, starts);
    see decompose()."""
    parts = decompose(signal, fs, frequency, period, n_iter=n_iter, smooth_s=smooth_s)
    return parts["cleaned"], parts["rhythm"], parts["template"], parts["starts"]
