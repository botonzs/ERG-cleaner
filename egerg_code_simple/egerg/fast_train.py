"""A third component of the recording: the fast train of sharp events.

Next to the clock-locked ERG and the second rhythm, most recordings carry a train of short, sharp
events at 5-9 Hz that keeps its own rate (the slanted lines of the 30-300 Hz heatmap). Its rate
and shape fit the QRS complex of the heartbeat, although the recordings cannot prove that. It
drifts against the clock, so it hardly touches the clock-locked average; removing it is for the
model x = s + h + q + r, so that what is left in r is noise and artifacts rather than heartbeats.

The train is found in what the clock-locked part and the second rhythm leave: the envelope of its
30-300 Hz band peaks at the train's rate (find_fast_train). It can be modelled in two ways:

* event_model(): one template per event, the way ECG is removed from EEG. Events are predicted
  from the train's followed phase, each one's time is refined by cross-correlation with the
  template and its size fitted by least squares, and the template is the average of the aligned
  events. The template is tapered to zero at both ends, so it leaves no step where a window ends.
* phase_model(): the second rhythm's method (rhythm.decompose) at the train's rate: the average
  waveform per phase, rebuilt along the followed phase. It cannot follow beat-to-beat timing.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, find_peaks, hilbert, sosfiltfilt
from scipy.signal.windows import tukey

from rhythm import CLOCK_PERIOD, _phase_template, clock_component, phase_beats
from tracking import phase_track, tracked_starts

BAND = (30.0, 300.0)            # Hz: where the sharp events stand out from the slow rhythms
F_RANGE = (5.0, 12.0)           # Hz: where the train's rate is looked for
MIN_CLARITY = 3.5               # envelope peak over the 3-20 Hz median
MIN_LOCKING = 0.7               # phase coherence of the detected events with the train


def _band(x, fs, band=BAND):
    sos = butter(4, [band[0], min(band[1], 0.45 * fs)], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


@dataclass
class FastTrain:
    """Whether a fast train is there, and where."""

    frequency: float               # Hz, envelope-spectrum peak (halved when that is a harmonic)
    clarity: float                 # the peak over the 3-20 Hz median of the envelope spectrum
    locking: float                 # phase coherence R of the detected sharp events with the train
    n_events: int                  # sharp events detected (only the clearest ones)
    track: np.ndarray              # the train's followed phase, radians per sample
    event_phase: float             # where in the followed phase the events sit on average

    @property
    def worth_applying(self):
        return self.clarity >= MIN_CLARITY and self.locking >= MIN_LOCKING


def find_fast_train(residual, fs, f_range=F_RANGE, band=BAND, smooth_s=2.0, period=CLOCK_PERIOD):
    """Looks for the fast train in 'residual' (the recording without the clock-locked part, and
    preferably without the second rhythm).

    The 30-300 Hz band's clock-locked part is removed again (a band-pass of the ERG is still
    clock-locked), the absolute value taken as envelope, and the peak of its amplitude spectrum
    in 'f_range' is the train's rate; if half that rate holds at least half the peak, the peak is
    a harmonic and the half is taken. Sharp events are the negative peaks of the band 5 robust SDs
    deep and 30 ms apart; their phase coherence with the train's followed phase says whether the
    detected events belong to it. 'period' is one stimulus period in samples (the clock part's).
    """
    x = np.asarray(residual, dtype=float)
    high = _band(x, fs, band)
    high = high - clock_component(high, period)
    envelope = np.abs(high)
    spectrum = np.abs(np.fft.rfft(envelope - envelope.mean()))
    freqs = np.fft.rfftfreq(len(envelope), 1.0 / fs)
    spectrum = np.convolve(spectrum, np.ones(9) / 9, mode="same")
    inside = (freqs > f_range[0]) & (freqs < f_range[1])
    i = int(np.flatnonzero(inside)[np.argmax(spectrum[inside])])
    half = int(np.argmin(np.abs(freqs - freqs[i] / 2)))
    if freqs[half] > f_range[0] and spectrum[half] >= 0.5 * spectrum[i]:
        i = half
    reference = (freqs > 3) & (freqs < 20)
    clarity = float(spectrum[i] / np.median(spectrum[reference]))
    frequency = float(freqs[i])
    track = phase_track(envelope, fs, frequency, smooth_s=smooth_s)
    depth = 5 * np.median(np.abs(high)) / 0.6745
    events, _ = find_peaks(-high, height=depth, distance=int(0.03 * fs))
    if len(events):
        mean = np.mean(np.exp(1j * track[events]))
        locking, event_phase = float(np.abs(mean)), float(np.angle(mean))
    else:
        locking, event_phase = 0.0, 0.0
    return FastTrain(frequency, clarity, locking, len(events), track, event_phase)


def _windows(x, centres, half):
    """Segments of 2*half+1 samples around fractional centres (interpolated); off-edge ones dropped."""
    keep = (centres - half >= 0) & (centres + half <= len(x) - 1)
    centres = centres[keep]
    index = centres[:, None] + np.arange(-half, half + 1)[None, :]
    return np.interp(index.ravel(), np.arange(len(x)), x).reshape(index.shape), centres


def _place(n, centres, template, amplitudes, half):
    """The model: each event's scaled template added at its fractional centre."""
    out = np.zeros(n)
    offsets = np.arange(-half, half + 1)
    for centre, amplitude in zip(centres, amplitudes):
        first = int(np.ceil(centre - half))
        positions = np.arange(max(first, 0), min(int(np.floor(centre + half)), n - 1) + 1)
        out[positions] += amplitude * np.interp(positions - centre, offsets, template)
    return out


def event_model(residual, fs, train, window_s=None, shift_s=0.006, max_total_s=0.015, n_iter=3,
                scale=True, held_out=False, highpass=15.0, centres=None):
    """The fast train as one template per event (template subtraction, as for ECG in EEG).

    Events are predicted where the train's followed phase passes its mean event phase. Each
    iteration: the template is the average of the windows around the current event times, times
    a Tukey taper (so the model falls smoothly to zero at both window ends); every event time is
    moved to the cross-correlation peak of its 30-300 Hz band with the template's within
    +-'shift_s' (and at most 'max_total_s' from the predicted time overall); every event's size is the least-squares scale of the template (clipped to 0-3).
    The window is 0.8 of the train's period unless 'window_s' is given, so neighbouring events'
    windows do not overlap at the usual rates.

    held_out=True builds the template for the even events from the odd ones and vice versa, so
    the fit cannot absorb an event's own noise; use it to judge how much the model explains.

    The train is modelled above 'highpass' Hz only (zero-phase), so that the event sizes do not
    follow what the second rhythm leaves in the windows; highpass=None keeps the full band.
    'centres' (samples) replaces the events predicted from the followed phase, e.g. the events
    found directly by detect_train(); 'train' then only gives the rate for the window.
    Returns a dict with 'model', 'template' (the average one), 'centres', 'amplitudes', 'half'.
    """
    x = np.asarray(residual, dtype=float)
    if highpass:
        x = sosfiltfilt(butter(4, highpass, btype="high", fs=fs, output="sos"), x)
    period = fs / train.frequency
    half = int(round((window_s * fs if window_s else 0.8 * period) / 2))
    taper = tukey(2 * half + 1, alpha=0.5)
    centres = (tracked_starts(train.track, train.event_phase) if centres is None
               else np.sort(np.asarray(centres, dtype=float)))
    margin =half + int(round((shift_s + max_total_s) * fs)) + 1
    centres = centres[(centres - margin >= 0) & (centres + margin <= len(x) - 1)]
    predicted = centres.copy()
    high = _band(x, fs)
    max_shift = int(round(shift_s * fs))
    max_total = max_total_s * fs
    amplitudes = np.ones(len(centres))
    groups = [np.arange(len(centres))] if not held_out else [np.arange(0, len(centres), 2),
                                                             np.arange(1, len(centres), 2)]
    templates = {}
    for _ in range(int(n_iter)):
        segments, _ = _windows(x, centres, half)
        for g, members in enumerate(groups):
            source = groups[1 - g] if held_out else members
            templates[g] = taper * (segments[source].mean(axis=0) - segments[source].mean())
        # timing: cross-correlation in the sharp band, then size by least squares
        high_segments, _ = _windows(high, centres, half + max_shift)
        for g, members in enumerate(groups):
            t_high = _band(templates[g], fs) * taper
            for k in members:
                scores = np.correlate(high_segments[k], t_high, mode="valid")
                best = int(np.argmax(scores))
                if 0 < best < len(scores) - 1:        # parabolic refinement between samples
                    a, b, c = scores[best - 1:best + 2]
                    denominator = a - 2 * b + c
                    best = best + (0.5 * (a - c) / denominator if denominator else 0.0)
                centres[k] += best - max_shift
        centres = np.clip(centres, predicted - max_total, predicted + max_total)
    segments, _ = _windows(x, centres, half)
    model = np.zeros(len(x))
    for g, members in enumerate(groups):
        source = groups[1 - g] if held_out else members
        template = taper * (segments[source].mean(axis=0) - segments[source].mean())
        seg = segments[members] - segments[members].mean(axis=1, keepdims=True)
        if scale:
            amplitudes[members] = np.clip(seg @ template / max(template @ template, 1e-30), 0.0, 3.0)
        model += _place(len(x), centres[members], template, amplitudes[members], half)
        templates[g] = template
    average = np.mean([templates[g] for g in templates], axis=0)
    return {"model": model, "template": average, "centres": centres, "amplitudes": amplitudes,
            "half": half, "method": "event"}


def _sharp_power(x, fs, edge):
    return float(np.mean(_band(x, fs)[edge:len(x) - edge] ** 2))


@dataclass
class FastCheck:
    """Whether modelling the fast train is worth it, judged on held-out events."""

    train: FastTrain
    removed: float                 # share of the 30-300 Hz power the held-out model removes
    null_removed: float            # the same at a wrong rate (1.13x): what chance alignment removes
    min_removed: float

    @property
    def worth_applying(self):
        return self.removed >= self.min_removed and self.removed >= 2 * self.null_removed

    @property
    def reason(self):
        verdict = 'model it' if self.worth_applying else 'leave it'
        return (f'fast train at {self.train.frequency:.2f} Hz: held out, its model removes '
                f'{self.removed:.0%} of the 30-300 Hz power (at a wrong rate {self.null_removed:.0%}): '
                f'{verdict}')


def check_fast_train(residual, fs, min_removed=0.10, train=None, period=CLOCK_PERIOD):
    """Finds the fast train and tests whether its model explains real events.

    A clear envelope peak alone is not enough, since a model fitted to all predicted events can
    line up noise with noise. So the event model is built held out (template
    for the even events from the odd ones and vice versa) and compared with the same model at a
    wrong rate, which can only align noise. Worth applying when the held-out model removes at
    least 'min_removed' of the 30-300 Hz power and at least twice what the wrong rate removes.
    """
    x = np.asarray(residual, dtype=float)
    train = train if train is not None else find_fast_train(x, fs, period=period)
    edge = min(int(2 * fs), len(x) // 4)
    base = _sharp_power(x, fs, edge)
    held = event_model(x, fs, train, held_out=True)["model"]
    wrong_hz = train.frequency * 1.13
    wrong = FastTrain(wrong_hz, 0.0, 0.0, 0, 2 * np.pi * wrong_hz * np.arange(len(x)) / fs, 0.0)
    null = event_model(x, fs, wrong, held_out=True)["model"]
    removed = 1 - _sharp_power(x - held, fs, edge) / base
    null_removed = max(1 - _sharp_power(x - null, fs, edge) / base, 0.0)
    return FastCheck(train, float(removed), float(null_removed), min_removed)


def phase_model(residual, fs, train, points=512, held_out=False):
    """The fast train rebuilt from its average waveform per phase (the second rhythm's method).

    held_out=True builds the template for the even beats from the odd beats and vice versa."""
    x = np.asarray(residual, dtype=float)
    track = train.track - train.event_phase + np.pi        # the events sit mid-beat
    phase = (track / (2 * np.pi)) % 1.0
    if not held_out:
        template = _phase_template(x, track, points)
        model = np.interp(phase * points, np.arange(points), template, period=points)
        return {"model": model, "template": template, "method": "phase"}
    beat = np.floor(track / (2 * np.pi)).astype(int)
    model = np.zeros(len(x))
    for parity in (0, 1):
        other = x.copy()
        other[beat % 2 == parity] = np.nan                   # only the other parity's beats
        beats = phase_beats(np.nan_to_num(other), track, points)
        mask = phase_beats((beat % 2 != parity).astype(float), track, points) > 0.5
        template = np.where(mask.sum(axis=0) > 0,
                            (beats * mask).sum(axis=0) / np.maximum(mask.sum(axis=0), 1), 0.0)
        own = beat % 2 == parity
        model[own] = np.interp(phase[own] * points, np.arange(points), template, period=points)
    return {"model": model, "template": None, "method": "phase"}


# ----------------------------------------------------------------------------------------------
# Direct event detection: every event is found by template matching instead of being predicted
# from a followed phase, so any rate is possible and beat-to-beat timing is followed.


@dataclass
class DetectedTrain:
    """The fast train as found event by event (detect_train)."""

    frequency: float               # Hz, 1 / median interval between events
    centres: np.ndarray            # event times, samples
    regularity: float              # CV of the regular intervals (0.6-1.4x the median)
    coverage: float                # events found / beats expected at that rate over the recording
    filled: int                    # events added in gaps of 2-3 intervals (missed beats)
    template: np.ndarray           # the event waveform in the 30-300 Hz band (seed average)
    n_seeds: int                   # clearest events the template was built from
    rhythm_locking: float = float('nan')   # R of the events on the second rhythm's phase
    tied_to_rhythm: bool = False   # what was found was the second rhythm's own beats (rejected)

    @property
    def n_events(self):
        return int(len(self.centres))

    @property
    def found(self):
        return self.n_events >= 10 and np.isfinite(self.frequency)


def _robust_z(x):
    med = np.median(x)
    sd = np.median(np.abs(x - med)) / 0.6745
    return (x - med) / (sd if sd > 0 else (np.std(x) or 1.0))


def _windows_int(x, centres, half):
    keep = (centres - half >= 0) & (centres + half < len(x))
    centres = centres[keep]
    index = centres[:, None] + np.arange(-half, half + 1)[None, :]
    return x[index], centres


def detect_train(residual, fs, band=BAND, rate_range=(1.0, 12.0), seed_z=6.0, find_z=4.0,
                 fill_z=2.5, half_window_s=0.03, n_align=3, rhythm_track=None, tie_locking=0.5,
                 tie_rate=0.08, tie_strong=0.7, period=CLOCK_PERIOD):
    """Finds the fast train's events one by one in 'residual' (no clock part, no second rhythm).

    1. The 30-300 Hz band with its clock-locked part ('period' samples) removed again; its envelope (|analytic|,
       5 ms smoothed). Seeds: envelope peaks above 'seed_z' robust SDs, at least 1/max rate apart.
    2. Template: the band around the seeds, aligned by cross-correlation with their own average
       ('n_align' times, +-5 ms; Woody's method).
    3. Matched filter over the whole band; events are its peaks above 'find_z' robust SDs, first
       at least 1/max rate apart, then at least 0.6 of their median interval apart.
    4. Missed beats: an interval of about 2 or 3 times the median gets the best matched-filter
       peak near each expected place (+-20% of an interval) when it is above 'fill_z'.
    The rate is 1 / median interval, so any rate in 'rate_range' is possible (no 5 Hz floor).

    With the second rhythm's followed phase ('rhythm_track'), a "train" at the rhythm's rate (or
    twice or half of it, within 'tie_rate') whose events keep to one phase of the rhythm (R >=
    'tie_locking'), or a train at any rate locked with R >= 'tie_strong', is what the rhythm
    model left of its own sharp beats, not a train of its own:
    the seeds near that phase are dropped and the search is repeated once; if it is still tied,
    nothing is returned (DetectedTrain.tied_to_rhythm).
    """
    x = np.asarray(residual, dtype=float)
    hp = _band(x, fs, band)
    hp = hp - clock_component(hp, period)
    smooth = max(int(0.005 * fs), 1)
    env = np.convolve(np.abs(hilbert(hp)), np.ones(smooth) / smooth, mode='same')
    min_gap = int(fs / rate_range[1])
    seeds, _ = find_peaks(_robust_z(env), height=seed_z, distance=min_gap)
    args = (hp, fs, rate_range, find_z, fill_z, half_window_s, n_align)
    train = _train_from_seeds(seeds, *args)
    if rhythm_track is None or not train.found:
        return train
    track = np.asarray(rhythm_track, dtype=float)
    rhythm_hz = float(np.median(np.gradient(track))) * fs / (2 * np.pi)

    def tie(t):
        locking = np.mean(np.exp(1j * track[t.centres.astype(int)]))
        near = any(abs(t.frequency / (k * rhythm_hz) - 1) <= tie_rate for k in (0.5, 1.0, 2.0))
        return float(np.abs(locking)), float(np.angle(locking)), near

    def tied(locking, near):
        # moderately locked at the rhythm's rate, or strongly locked at any rate (the median
        # interval of a wandering rhythm's leftovers can miss its median rate by more than 8%)
        return (near and locking >= tie_locking) or locking >= tie_strong

    locking, phase, near = tie(train)
    train.rhythm_locking = locking
    if not tied(locking, near):
        return train
    off = np.angle(np.exp(1j * (track[seeds] - phase)))
    retry = _train_from_seeds(seeds[np.abs(off) > 0.4 * np.pi], *args)
    if retry.found:
        locking2, _, near2 = tie(retry)
        retry.rhythm_locking = locking2
        if not tied(locking2, near2):
            return retry
    empty = _empty_train()
    empty.tied_to_rhythm, empty.rhythm_locking = True, locking
    return empty


def _empty_train():
    return DetectedTrain(float('nan'), np.zeros(0), float('nan'), 0.0, 0, np.zeros(0), 0)


def _train_from_seeds(seeds, hp, fs, rate_range, find_z, fill_z, half_window_s, n_align):
    """Steps 2-4 of detect_train() from the given seed samples."""
    n = len(hp)
    empty = _empty_train()
    min_gap = int(fs / rate_range[1])
    half = int(round(half_window_s * fs))
    seeds = seeds[(seeds - half - int(0.005 * fs) >= 0) & (seeds + half + int(0.005 * fs) < n)]
    if len(seeds) < 10:
        return empty
    # template, Woody-aligned on the seeds
    shift = int(0.005 * fs)
    centres = seeds.copy()
    for _ in range(int(n_align)):
        segments, centres = _windows_int(hp, centres, half)
        template = segments.mean(axis=0)
        wide, _ = _windows_int(hp, centres, half + shift)
        scores = np.array([np.correlate(w, template, mode='valid') for w in wide])
        centres = centres + np.argmax(scores, axis=1) - shift
    segments, centres = _windows_int(hp, centres, half)
    template = segments.mean(axis=0)
    template = template - template.mean()
    if not np.any(template):
        return empty
    # matched filter over the whole band
    mf = _robust_z(fftconvolve(hp, template[::-1], mode='same'))
    events, _ = find_peaks(mf, height=find_z, distance=min_gap)
    if len(events) < 10:
        return empty
    interval = float(np.median(np.diff(events)))
    events, _ = find_peaks(mf, height=find_z, distance=max(int(0.6 * interval), 1))
    if len(events) < 10:
        return empty
    interval = float(np.median(np.diff(events)))
    # missed beats in gaps of about 2 or 3 intervals
    added = []
    reach = int(0.2 * interval)
    for a, b in zip(events[:-1], events[1:]):
        k = int(round((b - a) / interval))
        if k < 2 or k > 3 or abs((b - a) / interval - k) > 0.3:
            continue
        for j in range(1, k):
            guess = int(a + j * (b - a) / k)
            lo, hi = max(guess - reach, 0), min(guess + reach + 1, n)
            best = lo + int(np.argmax(mf[lo:hi]))
            if mf[best] >= fill_z:
                added.append(best)
    events = np.sort(np.concatenate([events, np.asarray(added, dtype=int)]))
    gaps = np.diff(events)
    interval = float(np.median(gaps))
    regular = gaps[(gaps > 0.6 * interval) & (gaps < 1.4 * interval)]
    regularity = float(np.std(regular) / np.mean(regular)) if len(regular) > 2 else float('nan')
    frequency = fs / interval
    if not (rate_range[0] <= frequency <= rate_range[1]):
        return empty
    coverage = float(len(events) / max((events[-1] - events[0]) / interval + 1, 1))
    return DetectedTrain(frequency, events.astype(float), regularity, coverage, len(added),
                         template, int(len(seeds)))


def _local_power(x, fs, centres, half):
    """30-300 Hz power within +-half samples of the centres (each sample counted once)."""
    hp = _band(x, fs)
    mask = np.zeros(len(hp), dtype=bool)
    for c in np.asarray(centres, dtype=int):
        mask[max(c - half, 0):min(c + half + 1, len(hp))] = True
    return float(np.mean(hp[mask] ** 2)) if mask.any() else 0.0


@dataclass
class DetectedCheck:
    """Whether the directly detected train is real and worth modelling."""

    train: DetectedTrain
    removed: float                 # share of the 30-300 Hz power AROUND the events the held-out model removes
    null_removed: float            # the same with every event moved half an interval (between beats)
    removed_band: float            # share of the whole 30-300 Hz band removed (as the first check)
    min_removed: float
    max_irregularity: float

    @property
    def worth_applying(self):
        t = self.train
        return (t.found and self.removed >= self.min_removed and self.removed >= 2 * self.null_removed
                and np.isfinite(t.regularity) and t.regularity <= self.max_irregularity)

    @property
    def reason(self):
        t = self.train
        if t.tied_to_rhythm:
            return ('the only train found keeps to the second rhythm (its own sharp beats, R = '
                    f'{t.rhythm_locking:.2f}): no fast train of its own')
        if not t.found:
            return 'no fast train found (fewer than 10 clear events)'
        verdict = 'model it' if self.worth_applying else 'leave it'
        return (f'fast train at {t.frequency:.2f} Hz ({60 * t.frequency:.0f}/min), {t.n_events} events found '
                f'directly ({t.filled} missed beats filled, {t.coverage:.0%} of the beats, interval CV '
                f'{t.regularity:.2f}); held out, its model removes {self.removed:.0%} of the 30-300 Hz '
                f'power around the events (between the events {self.null_removed:.0%}): {verdict}')


def check_detected(residual, fs, train=None, min_removed=0.2, max_irregularity=0.3,
                   rhythm_track=None, period=CLOCK_PERIOD):
    """detect_train(), then the held-out event model at the found events against the same model
    with every event moved by half an interval, judged on the 30-300 Hz power around the events
    (so other content of the band does not dilute it)."""
    x = np.asarray(residual, dtype=float)
    train = train if train is not None else detect_train(x, fs, rhythm_track=rhythm_track, period=period)
    if not train.found:
        return DetectedCheck(train, 0.0, 0.0, 0.0, min_removed, max_irregularity)
    half = int(round(0.4 * fs / train.frequency))
    centres = train.centres
    held = event_model(x, fs, train, held_out=True, centres=centres)['model']
    moved = centres + 0.5 * fs / train.frequency
    moved = moved[moved < len(x) - half - 1]
    null = event_model(x, fs, train, held_out=True, centres=moved)['model']
    removed = 1 - _local_power(x - held, fs, centres, half) / _local_power(x, fs, centres, half)
    null_removed = max(1 - _local_power(x - null, fs, moved, half) / _local_power(x, fs, moved, half), 0.0)
    edge = min(int(2 * fs), len(x) // 4)
    removed_band = 1 - _sharp_power(x - held, fs, edge) / _sharp_power(x, fs, edge)
    return DetectedCheck(train, float(removed), float(null_removed), float(removed_band), min_removed,
                         max_irregularity)


FAST_METHODS = ('auto', 'direct', 'phase')   # event by event first, the phase-predicted way as fallback


@dataclass
class FastChoice:
    """Which way the fast train was found and modelled."""

    method: str                    # 'direct' or 'phase': the one whose model is used
    check: object                  # DetectedCheck or FastCheck of that method
    parts: dict                    # event_model() at its events
    note: str                      # why this one (for the app)

    @property
    def worth_applying(self):
        return self.check.worth_applying

    @property
    def reason(self):
        return f'{self.check.reason}{self.note}'


def choose_fast_train(residual, fs, method='auto', rhythm_track=None, period=CLOCK_PERIOD):
    """The fast train found and modelled by 'method':

    * 'direct': detect_train() + check_detected();
    * 'phase': find_fast_train() + check_fast_train() at the phase-predicted events;
    * 'auto': 'direct' when its check passes, otherwise 'phase' when that one's passes, otherwise
      'direct' (unapplied) so its reason is shown.
    'period' is one stimulus period in samples: the clock part removed before the search.
    """
    x = np.asarray(residual, dtype=float)

    def direct():
        check = check_detected(x, fs, rhythm_track=rhythm_track, period=period)
        parts = (event_model(x, fs, check.train, centres=check.train.centres) if check.train.found
                 else {'model': np.zeros(len(x)), 'template': np.zeros(1), 'centres': np.zeros(0),
                       'amplitudes': np.ones(1), 'half': 0, 'method': 'event'})
        return FastChoice('direct', check, parts, '')

    def phase():
        check = check_fast_train(x, fs, period=period)
        return FastChoice('phase', check, event_model(x, fs, check.train), '')

    if method == 'direct':
        return direct()
    if method == 'phase':
        return phase()
    first = direct()
    if first.worth_applying:
        return first
    second = phase()
    if second.worth_applying:
        second.note = ' [found from the followed phase; direct detection: ' + first.check.reason + ']'
        return second
    return first
