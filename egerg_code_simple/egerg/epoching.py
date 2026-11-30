"""Recovering the stimulus cycles of a continuous flicker recording that has no trigger.

One period and one phase are estimated for the whole recording, and the cycles are
then cut at fixed multiples of that period. Aligning every cycle on its own peak would line up
the noise as well and produce a response-looking bump even in a pure noise recording.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class PeriodEstimate:
    """Result of the period search, including the curves needed for the diagnostic plot."""

    period: float             # cycle length in samples
    frequency: float          # Hz
    confidence: float         # normalised autocorrelation at that lag, roughly 0..1
    candidates: np.ndarray    # the searched periods, in samples
    score: np.ndarray         # combined score over 'candidates'
    harmonic_score: np.ndarray
    acf_score: np.ndarray

    def summary(self):
        return (f'{self.frequency:.3f} Hz  ({self.period:.1f} samples, '
                f'confidence {self.confidence:.2f})')


def _amplitude_spectrum(signal, pad_factor=4):
    """Hann windowed amplitude spectrum, with frequencies in cycles per sample."""
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(max(n * pad_factor, 16))))
    spectrum = np.abs(np.fft.rfft(x * np.hanning(n), n=nfft))
    freqs = np.fft.rfftfreq(nfft)
    return freqs, spectrum


def _normalised_acf(signal, max_lag):
    """Autocorrelation normalised to acf[0] == 1, computed through the FFT."""
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, n=nfft)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[:max_lag + 1]
    if acf[0] <= 0:
        return np.zeros(max_lag + 1)
    # unbiased-ish scaling: fewer overlapping samples at long lags would otherwise be penalised
    counts = np.arange(n, n - max_lag - 1, -1).astype(float)
    counts[counts < 1] = 1.0
    acf = acf / counts
    return acf / acf[0]


def _neighbourhood_max(candidates, score, target, rel_window=0.02):
    """Best score within a small window around 'target' samples, and where it sits."""
    lo, hi = target * (1 - rel_window), target * (1 + rel_window)
    idx = np.flatnonzero((candidates >= lo) & (candidates <= hi))
    if idx.size == 0:
        return None, -np.inf
    j = int(idx[np.argmax(score[idx])])
    return j, float(score[j])


def _segments_match(signal, period, divisor):
    """How well the averaged cycle repeats itself 'divisor' times inside one period.

    Returns the weakest correlation between any two of the equal parts, so every part has to
    look like every other one before the period is called too long.
    """
    cycles, _ = extract_cycles(signal, period, offset=0.0)
    average = cycles.mean(axis=1)
    part_len = len(average) // divisor
    if part_len < 8:
        return -1.0

    parts = [average[i * part_len:(i + 1) * part_len] for i in range(divisor)]
    worst = 1.0
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i] - parts[i].mean(), parts[j] - parts[j].mean()
            denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
            corr = float(np.sum(a * b) / denom) if denom > 0 else 0.0
            worst = min(worst, corr)
    return worst


def _octave_correction(signal, candidates, score, best, max_divisor, match_threshold):
    """Octave correction.

    A recording that repeats every p samples also repeats every 2p, 3p and so on, and both the
    spectrum and the autocorrelation score those longer lags just as well, so the winner can
    easily be a multiple of the real period.

    The test is therefore made on the waveform rather than on the score: if the averaged cycle
    consists of 'divisor' copies of the same shape, the real period is that many times shorter.
    The shortest period that passes wins.
    """
    p_best = candidates[best]
    for divisor in range(max_divisor, 1, -1):
        if p_best / divisor < candidates[0]:
            continue
        if _segments_match(signal, p_best, divisor) >= match_threshold:
            j, _ = _neighbourhood_max(candidates, score, p_best / divisor)
            if j is not None:
                return j
    return best


def _refine(candidates, score, best, grid_step):
    """Parabolic interpolation between the neighbouring grid points."""
    period = float(candidates[best])
    if 0 < best < len(candidates) - 1:
        y0, y1, y2 = score[best - 1], score[best], score[best + 1]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            period += grid_step * 0.5 * (y0 - y2) / denom
    return period


def estimate_period(signal, fs, f_range=(1.0, 20.0), n_harmonics=5, grid_step=0.25,
                    max_divisor=4, segment_match=0.6):
    """Estimates the stimulus period of a periodic recording.

    Two independent cues are combined, because either one alone is easy to fool:

    * a harmonic sum of the amplitude spectrum, since a flicker response is not a sine wave
      and can carry more energy in its harmonics than in its fundamental;
    * the autocorrelation at the candidate lag, which is what 'the signal repeats itself
      after this many samples' actually means, and which does not reward a harmonic.

    Both cues score a multiple of the true period just as highly as the period itself, so a
    final octave correction checks whether the averaged cycle is really several copies of the
    same shape, and shortens the period when it is.

    Returns a PeriodEstimate. 'confidence' is the autocorrelation at the chosen lag, so a
    recording with no periodicity scores near zero.
    """
    signal = np.asarray(signal, dtype=float)
    f_min, f_max = float(f_range[0]), float(f_range[1])
    if f_min <= 0 or f_max <= f_min:
        raise ValueError(f'invalid f_range {f_range}')

    p_min, p_max = fs / f_max, fs / f_min
    if len(signal) < 3 * p_max:
        p_max = min(p_max, len(signal) / 3.0)
    if p_max <= p_min:
        raise ValueError('the recording is too short for the requested frequency range')

    candidates = np.arange(p_min, p_max + grid_step, grid_step)

    # --- cue 1: harmonic sum of the spectrum ---
    freqs, spectrum = _amplitude_spectrum(signal)
    spectrum = spectrum / (spectrum.max() + 1e-30)
    harmonic = np.zeros_like(candidates)
    weights = np.zeros_like(candidates)
    for k in range(1, n_harmonics + 1):
        f_k = k / candidates                      # harmonic position in cycles per sample
        inside = f_k < 0.5                        # ignore anything above Nyquist
        harmonic[inside] += np.interp(f_k[inside], freqs, spectrum)
        weights[inside] += 1.0
    harmonic /= np.maximum(weights, 1.0)
    harmonic /= (harmonic.max() + 1e-30)

    # --- cue 2: autocorrelation at the candidate lag ---
    acf = _normalised_acf(signal, int(np.ceil(p_max)) + 2)
    acf_at = np.interp(candidates, np.arange(len(acf)), acf)

    score = harmonic * np.clip(acf_at, 0.0, None)

    best = int(np.argmax(score))
    best = _octave_correction(signal, candidates, score, best, max_divisor, segment_match)
    period = _refine(candidates, score, best, grid_step)

    return PeriodEstimate(period=period,
                          frequency=fs / period,
                          confidence=float(np.interp(period, np.arange(len(acf)), acf)),
                          candidates=candidates,
                          score=score,
                          harmonic_score=harmonic,
                          acf_score=acf_at)


def estimate_phase_offset(signal, period):
    """Where the first cycle starts, from the phase of the signal's fundamental component.

    One offset is computed for the whole recording, so every cycle is cut at the same place
    relative to the stimulus. Nothing here looks at individual cycles.
    """
    x = np.asarray(signal, dtype=float)
    x = x - x.mean()
    t = np.arange(len(x))
    fundamental = np.sum(x * np.exp(-2j * np.pi * t / period))
    # x ~ A * cos(2*pi*t/period + phase), so the first maximum sits at -phase/(2*pi) * period
    offset = (-np.angle(fundamental) / (2 * np.pi)) * period
    return float(offset % period)


def extract_cycles(signal, period, offset=0.0, length=None):
    """Cuts the recording into cycles at fixed multiples of 'period'.

    The period is kept fractional and the samples are interpolated, so the cut does not
    drift away from the stimulus over several hundred cycles. Only whole cycles are returned.

    Returns (cycles, starts) where cycles has shape (length, n_cycles), matching the
    (samples, signals) layout used by the rest of the project.
    """
    signal = np.asarray(signal, dtype=float)
    n = len(signal)
    period = float(period)
    if period <= 1:
        raise ValueError(f'period must be larger than 1 sample, got {period}')
    if length is None:
        length = int(round(period))

    n_cycles = int(np.floor((n - 1 - offset - (length - 1)) / period)) + 1
    if n_cycles < 1:
        raise ValueError('the recording is shorter than one cycle')

    starts = offset + np.arange(n_cycles) * period
    index = starts[None, :] + np.arange(length)[:, None]
    keep = index[-1, :] <= n - 1
    index, starts = index[:, keep], starts[keep]

    cycles = np.interp(index.ravel(), np.arange(n), signal).reshape(index.shape)
    return cycles, starts


def cycle_time(length, sample_dist):
    """Time axis in seconds for one cycle."""
    return np.arange(length) * sample_dist


def average_cycle(cycles, mask=None, robust=False):
    """Averages the kept cycles. 'mask' is True for the cycles to keep."""
    cycles = np.asarray(cycles, dtype=float)
    if mask is not None:
        cycles = cycles[:, np.asarray(mask, dtype=bool)]
    if cycles.shape[1] == 0:
        return np.full(cycles.shape[0], np.nan)
    return np.median(cycles, axis=1) if robust else np.mean(cycles, axis=1)


# ---------------------------------------------------------------------------
# Phase drift
#
# Tools for a recording whose stimulus phase wanders during the measurement.
#
# Correcting it means rotating each block of cycles back onto a common phase. That is a powerful
# operation and it can just as easily align noise, so nothing here is applied automatically:
# phase_drift_report() measures whether the correction survives a shuffled-order null and whether
# it makes the averaged waveform more reproducible between independent halves of the recording.
# ---------------------------------------------------------------------------

def _fundamental(cycles):
    """Complex amplitude of 'one cycle per window' in each column."""
    cycles = np.asarray(cycles, dtype=float)
    length = cycles.shape[0]
    basis = np.exp(-2j * np.pi * np.arange(length) / length)
    return basis @ (cycles - cycles.mean(axis=0, keepdims=True))


def block_phases(cycles, block=20):
    """Response phase of each block of 'block' cycles.

    The phase is read from the block average rather than from single cycles, because a single
    cycle is mostly noise in these recordings, and it is read from the Fourier component rather
    than from a peak position, which has no ambiguity to resolve.
    """
    cycles = np.asarray(cycles, dtype=float)
    block = int(block)
    n_blocks = cycles.shape[1] // block
    if n_blocks < 1:
        raise ValueError(f'need at least {block} cycles for one block, got {cycles.shape[1]}')
    phases = np.zeros(n_blocks)
    for b in range(n_blocks):
        chunk = cycles[:, b * block:(b + 1) * block].mean(axis=1, keepdims=True)
        phases[b] = np.angle(_fundamental(chunk))[0]
    return phases


def smooth_phases(phases, window=3):
    """Moving average of a phase sequence, done on unit vectors so that ±pi does not wrap wrongly.

    Smoothing keeps the trajectory from following the noise of a single block.
    """
    phases = np.asarray(phases, dtype=float)
    window = int(window)
    if window <= 1 or len(phases) < 3:
        return phases
    vectors = np.exp(1j * phases)
    pad = window // 2
    padded = np.pad(vectors, (pad, pad), mode='edge')
    kernel = np.ones(window) / window
    return np.angle(np.convolve(padded, kernel, mode='valid')[:len(phases)])


def rotate_blocks(cycles, phases, block=20):
    """Rotates each block of cycles by -phase, with an exact Fourier shift.

    Cycles beyond the last whole block are dropped, so the result lines up with 'phases'.
    """
    cycles = np.asarray(cycles, dtype=float)
    length, block = cycles.shape[0], int(block)
    n_blocks = len(phases)
    out = cycles[:, :n_blocks * block].copy()
    freqs = np.fft.rfftfreq(length) * length
    for b in range(n_blocks):
        columns = slice(b * block, (b + 1) * block)
        shift = -phases[b] / (2 * np.pi) * length
        spectrum = np.fft.rfft(out[:, columns], axis=0)
        spectrum *= np.exp(2j * np.pi * freqs[:, None] * shift / length)
        out[:, columns] = np.fft.irfft(spectrum, n=length, axis=0)
    return out


def recut_blocks(signal, period, offset, phases, block=20, length=None):
    """Cuts the cycles again from the continuous recording, each block moved by its phase.

    The same alignment as rotate_blocks(), but done where the shift belongs: on the recording.
    rotate_blocks() shifts each cut cycle circularly, so the end of the cycle comes back in at its
    start; the two rarely match, which leaves a step and Fourier
    ringing at a different point in every block. Here the shifted cycle is filled with the samples
    that really follow it, so nothing is wrapped.

    A block whose shifted start would fall outside the recording is moved by a whole period, which
    keeps its phase and simply uses the neighbouring cycle.
    """
    signal = np.asarray(signal, dtype=float)
    n, period, block = len(signal), float(period), int(block)
    if length is None:
        length = int(round(period))
    starts = []
    for b, phase in enumerate(phases):
        shift = -phase / (2 * np.pi) * period
        for i in range(b * block, (b + 1) * block):
            start = offset + i * period + shift
            while start < 0:
                start += period
            while start + length - 1 > n - 1:
                start -= period
            starts.append(start)
    index = np.asarray(starts)[None, :] + np.arange(length)[:, None]
    return np.interp(index.ravel(), np.arange(n), signal).reshape(index.shape)


def correct_phase_drift(cycles, block=20, smooth=3, phases=None, source=None):
    """Brings every block of cycles onto a common phase.

    Pass 'phases' measured elsewhere (the other channel, say) to keep the correction independent
    of the data it is applied to. Pass 'source' = (signal, period, offset), the recording the
    cycles were cut from, to re-cut the shifted blocks from it instead of rotating them
    (recut_blocks; no wrap-around steps). Returns (corrected_cycles, phases_used).
    """
    if phases is None:
        phases = block_phases(cycles, block=block)
    phases = smooth_phases(phases, window=smooth)
    if source is not None:
        signal, period, offset = source
        return recut_blocks(signal, period, offset, phases, block=block,
                            length=np.asarray(cycles).shape[0]), phases
    return rotate_blocks(cycles, phases, block=block), phases


def _strength(cycles):
    """How strong the averaged cycle is."""
    average = average_cycle(cycles)
    return float(np.sqrt(np.mean((average - average.mean()) ** 2)))


def split_half_agreement(cycles, block=20):
    """Correlation between the average of the first half of the blocks and of the second half.

    This is the honest test of a correction: a real response becomes more reproducible between
    independent halves of the recording, while aligned noise does not.
    """
    cycles = np.asarray(cycles, dtype=float)
    n_blocks = cycles.shape[1] // int(block)
    if n_blocks < 4:
        return float('nan')
    half = (n_blocks // 2) * int(block)
    first, second = average_cycle(cycles[:, :half]), average_cycle(cycles[:, half:2 * half])
    first, second = first - first.mean(), second - second.mean()
    denominator = np.sqrt(np.sum(first ** 2) * np.sum(second ** 2))
    return float(np.sum(first * second) / denominator) if denominator > 0 else float('nan')


@dataclass
class PhaseDriftReport:
    """Whether correcting the phase drift of this recording is justified."""

    gain: float                 # how much stronger the average becomes
    null_mean: float            # the same, with the rotations applied in a shuffled order
    null_95: float
    p_value: float              # how often a shuffled order does at least as well
    split_half_before: float
    split_half_after: float
    phases: np.ndarray
    block: int

    @property
    def worth_applying(self):
        """Real correction: beats the shuffled order, and does not spoil reproducibility."""
        if not np.isfinite(self.gain) or self.gain <= 1.05 or self.p_value >= 0.05:
            return False
        if np.isfinite(self.split_half_before) and np.isfinite(self.split_half_after):
            return self.split_half_after >= self.split_half_before - 0.05
        return True

    def summary(self):
        verdict = 'worth applying' if self.worth_applying else 'not justified'
        return (f'phase drift: {self.gain:.2f}x stronger average (shuffled order '
                f'{self.null_mean:.2f}x, p={self.p_value:.3f}), split-half '
                f'{self.split_half_before:+.2f} -> {self.split_half_after:+.2f} — {verdict}')


def phase_drift_report(cycles, block=20, smooth=3, n_shuffle=200, seed=0, phases=None,
                       source=None):
    """Measures whether a phase drift correction recovers signal or merely aligns noise.

    With 'source' = (signal, period, offset) both the correction and its shuffled null re-cut the
    blocks from the recording, so the check measures the same operation the app applies.
    """
    cycles = np.asarray(cycles, dtype=float)
    block = int(block)
    if cycles.shape[1] // block < 2:
        return PhaseDriftReport(float('nan'), float('nan'), float('nan'), 1.0,
                                float('nan'), float('nan'), np.zeros(0), block)

    corrected, used = correct_phase_drift(cycles, block=block, smooth=smooth, phases=phases,
                                          source=source)
    trimmed = cycles[:, :len(used) * block]
    base = _strength(trimmed)
    gain = _strength(corrected) / base if base > 0 else float('nan')

    def shifted(order):
        if source is None:
            return rotate_blocks(cycles, order, block=block)
        signal, period, offset = source
        return recut_blocks(signal, period, offset, order, block=block, length=cycles.shape[0])

    rng = np.random.default_rng(seed)
    null = np.array([_strength(shifted(rng.permutation(used))) / base
                     for _ in range(int(n_shuffle))]) if base > 0 else np.array([np.nan])

    return PhaseDriftReport(
        gain=gain,
        null_mean=float(np.mean(null)),
        null_95=float(np.percentile(null, 95)),
        p_value=float(np.mean(null >= gain)),
        split_half_before=split_half_agreement(trimmed, block=block),
        split_half_after=split_half_agreement(corrected, block=block),
        phases=used,
        block=block,
    )
