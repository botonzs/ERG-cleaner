"""Following a stimulus rate that changes during the recording.

When the rate wanders over tens of seconds and the recording is cut at one fixed period, the cycles then slide through the
response, and the phase winds through 360 degrees whenever the rate is away from the average.

Here the stimulus phase is followed over time from the response fundamental, and a cycle starts
each time the followed phase completes a turn, which acts like a trigger recovered from the
response. That is again a decision taken from the data, so it can align noise: band-pass noise
near the stimulus rate followed by its own phase averages to a sinusoid. tracking_report()
therefore judges the result only on the harmonics, the part of the waveform above the
fundamental, which the tracker never sees: noise there is independent of the track, so the
harmonics can only line up better if the track follows a real stimulus.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from epoching import average_cycle, extract_cycles, split_half_agreement


def _moving_average(x, width):
    width = max(int(width), 1)
    if width == 1:
        return x
    padded = np.pad(x, (width // 2, width - 1 - width // 2), mode='edge')
    return np.convolve(padded, np.ones(width) / width, mode='valid')


def phase_track(signal, fs, frequency, half_band=0.8, smooth_s=2.0):
    """Unwrapped stimulus phase (radians) at every sample, followed from the response fundamental.

    The fundamental is isolated with a zero-phase band-pass of +-half_band Hz around 'frequency',
    its phase taken from the analytic signal, and the deviation from a constant rate smoothed over
    'smooth_s' seconds so the track follows the stimulus, not the noise of single cycles.
    """
    signal = np.asarray(signal, dtype=float)
    frequency = float(frequency)
    low = max(frequency - half_band, 0.1)
    sos = butter(2, [low, frequency + half_band], btype='band', fs=fs, output='sos')
    phase = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, signal - signal.mean()))))
    nominal = 2 * np.pi * frequency * np.arange(len(signal)) / fs
    track = nominal + _moving_average(phase - nominal, smooth_s * fs)
    return np.maximum.accumulate(track)            # a phase that runs backwards is not a stimulus


def tracked_starts(track, start_phase=0.0):
    """Fractional sample positions where the track passes start_phase + 2*pi*k."""
    first = np.ceil((track[0] - start_phase) / (2 * np.pi))
    last = np.floor((track[-1] - start_phase) / (2 * np.pi))
    targets = start_phase + 2 * np.pi * np.arange(first, last + 1)
    return np.interp(targets, track, np.arange(len(track), dtype=float))


def cut_at(signal, starts, length):
    """Cycles of 'length' samples from each fractional start; those running past the end dropped."""
    signal = np.asarray(signal, dtype=float)
    starts = np.asarray(starts, dtype=float)
    starts = starts[starts + length - 1 <= len(signal) - 1]
    index = starts[None, :] + np.arange(int(length))[:, None]
    return np.interp(index.ravel(), np.arange(len(signal)), signal).reshape(index.shape), starts


def extract_tracked_cycles(signal, fs, frequency, length, half_band=0.8, smooth_s=2.0,
                           track=None):
    """Cycles cut where the followed stimulus phase completes a turn. Returns (cycles, starts).

    Every cycle has the same 'length' (normally the average period) from its own start, so the
    response to the start of the stimulus cycle lines up; when the rate is faster than average the
    end of a cycle overlaps the start of the next one.
    """
    if track is None:
        track = phase_track(signal, fs, frequency, half_band=half_band, smooth_s=smooth_s)
    return cut_at(signal, tracked_starts(track), length)


def harmonics_only(signal, fs, frequency):
    """The recording with the fundamental band removed: what the tracker never sees.

    Steep (order 8, applied forwards and backwards) so that hardly any of the large fundamental
    leaks through: at the fundamental the attenuation is about (1/1.6)^16, below 0.1%. A leak would
    be aligned by the track it came from and inflate the gain.
    """
    sos = butter(8, 1.6 * float(frequency), btype='high', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(signal, dtype=float))


def _strength(cycles):
    average = average_cycle(cycles)
    return float(np.sqrt(np.mean((average - average.mean()) ** 2)))


def _noise_corrected(cycles, rng, n_flip=20):
    """Strength of the average minus what sign-flipped (response-free) averages reach."""
    raw = _strength(cycles)
    flips = [_strength(cycles * np.where(rng.random(cycles.shape[1]) < 0.5, 1.0, -1.0))
             for _ in range(n_flip)]
    return float(np.sqrt(max(raw ** 2 - np.mean(np.square(flips)), 0.0)))


@dataclass
class TrackingReport:
    """Whether following the changing stimulus rate is justified for this recording."""

    frequency_range: tuple        # 5th and 95th percentile of the followed rate, Hz
    harmonic_gain: float          # noise-corrected harmonic strength, tracked / fixed period
    null_mean: float              # the same with the track's wander shuffled in time
    p_value: float
    split_half_fixed: float
    split_half_tracked: float
    n_fixed: int
    n_tracked: int

    @property
    def worth_applying(self):
        if np.isnan(self.harmonic_gain) or self.harmonic_gain <= 1.05 or self.p_value >= 0.05:
            return False
        if np.isfinite(self.split_half_fixed) and np.isfinite(self.split_half_tracked):
            return self.split_half_tracked >= self.split_half_fixed - 0.05
        return True

    def summary(self):
        verdict = 'worth applying' if self.worth_applying else 'not justified'
        low, high = self.frequency_range
        return (f'stimulus rate {low:.2f}-{high:.2f} Hz; harmonics {self.harmonic_gain:.2f}x '
                f'stronger when followed (shuffled wander {self.null_mean:.2f}x, '
                f'p={self.p_value:.3f}), split-half {self.split_half_fixed:+.2f} -> '
                f'{self.split_half_tracked:+.2f} — {verdict}')


def tracking_report(signal, fs, period, offset, half_band=0.8, smooth_s=2.0, n_shuffle=100,
                    block_s=4.0, seed=0):
    """Compares cycles cut at the followed phase with cycles cut at one fixed period.

    The gain is measured on the harmonics only (see the module docstring), and against a null in
    which the track's wander is cut into 'block_s' second pieces and put back in a random order:
    same amount of wander, no relation to the stimulus.
    """
    signal = np.asarray(signal, dtype=float)
    frequency = fs / float(period)
    length = int(round(period))
    rng = np.random.default_rng(seed)

    track = phase_track(signal, fs, frequency, half_band=half_band, smooth_s=smooth_s)
    starts = tracked_starts(track)
    harmonics = harmonics_only(signal, fs, frequency)

    fixed_h, _ = extract_cycles(harmonics, period, offset=offset, length=length)
    tracked_h, kept = cut_at(harmonics, starts, length)
    base = _noise_corrected(fixed_h, rng)
    followed = _noise_corrected(tracked_h, rng)
    # When the fixed period leaves the harmonics at the noise floor, the gain is infinite if
    # following lifts them above the floor, and the null is compared on the unnormalised
    # strengths.
    gain = followed / base if base > 0 else (float('inf') if followed > 0 else float('nan'))

    nominal = 2 * np.pi * frequency * np.arange(len(signal)) / fs
    wander = np.diff(track - nominal, prepend=(track - nominal)[0])
    block = max(int(block_s * fs), 1)
    pieces = [wander[i:i + block] for i in range(0, len(wander), block)]
    null = []
    for _ in range(int(n_shuffle)):
        order = rng.permutation(len(pieces))
        shuffled = nominal + np.cumsum(np.concatenate([pieces[i] for i in order]))
        shuffled = np.maximum.accumulate(shuffled)
        cycles, _ = cut_at(harmonics, tracked_starts(shuffled), length)
        null.append(_noise_corrected(cycles, rng, n_flip=5))
    null = np.asarray(null)

    fixed, _ = extract_cycles(signal, period, offset=offset, length=length)
    tracked, _ = cut_at(signal, starts, length)
    rate = np.gradient(track) * fs / (2 * np.pi)
    edge = min(int(smooth_s * fs), len(rate) // 4)
    rate = rate[edge:len(rate) - edge] if edge else rate
    return TrackingReport(
        frequency_range=(float(np.percentile(rate, 5)), float(np.percentile(rate, 95))),
        harmonic_gain=gain,
        null_mean=float(np.mean(null) / base) if base > 0 else float('nan'),
        p_value=float(np.mean(null >= followed)) if not np.isnan(gain) else 1.0,
        split_half_fixed=split_half_agreement(fixed),
        split_half_tracked=split_half_agreement(tracked),
        n_fixed=int(fixed.shape[1]),
        n_tracked=int(tracked.shape[1]),
    )
