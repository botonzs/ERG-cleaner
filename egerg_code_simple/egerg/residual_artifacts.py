"""Artifact detection that knows about the second rhythm and its sharp dips.

The per-cycle detectors in outliers.py score whole 512-sample cycles on amplitude, RMS, jumps and
similarity. After the second rhythm is removed (rhythm.decompose) what is left in a cycle is mostly
the rhythm's leftovers, in particular occasional sharp dips loosely tied to the
rhythm's phase, which those detectors would flag as whole 250 ms cycles.

Here detection works on the residual of the full model, residual = recording - stimulus part -
rhythm, which holds artifacts, dips and noise but no stimulus response, so selecting on it cannot
bias the response's shape. Steps:

  1. Recurring sharp events (the dips; either sign is allowed): peaks of the 15 Hz high-passed
     residual beyond 5 robust SDs are candidates, separately for each sign; each sign's median
     waveform (+-25 ms) is its template; candidates that match it (correlation >= 0.7) and are not
     extreme (<= 3x the median candidate size) form the class. A class is accepted as a known
     event of the rhythm only if it has at least 5 events tied to the rhythm's phase (Rayleigh
     p < 0.01); artifacts come at random times relative to the rhythm and stay artifacts. Accepted
     events are masked over +-25 ms. The median match tells whether they are one waveform.
     Within +-50 ms of an accepted event only signal loss counts as an artifact: the event's own
     size is limited at acceptance, and its flanks reach beyond its window.
  2. The normal size of the residual is estimated with the dip windows left out.
  3. Artifact score per sample: the largest one-sided robust z of
       - the residual's excursion (0.5 Hz high-passed: steps, bumps, spikes),
       - its sample-to-sample change (spikes and step edges),
       - the loss of signal in 100 ms windows (dropouts: the recording itself goes flat).
     Samples above the threshold, widened by 20 ms each side, are artifacts. The first and last
     second are not flagged: the rhythm model is unreliable at the ends of the recording.
  4. Masks are applied to samples, not cycles: the clock-locked average is the mean over the
     cycles that are not masked at each sample. Optionally each cycle is weighted by the inverse of
     its residual variance instead (weighted averaging), with no threshold.
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from rhythm import CLOCK_PERIOD

JUMP_STRICTNESS = 2.0


def _robust_scale(x, keep=None):
    values = x[keep] if keep is not None else x
    values = values[np.isfinite(values)]
    mad = 1.4826 * np.median(np.abs(values - np.median(values)))
    return mad if mad > 0 else (np.std(values) or 1.0)


def _dilate(mask, half):
    if half <= 0 or not mask.any():
        return mask.copy()
    kernel = np.ones(2 * half + 1)
    return np.convolve(mask.astype(float), kernel, mode='same') > 0


def _moving_rms(x, width):
    width = max(int(width), 1)
    padded = np.pad(x ** 2, (width // 2, width - 1 - width // 2), mode='edge')
    return np.sqrt(np.convolve(padded, np.ones(width) / width, mode='valid'))


@dataclass
class ArtifactResult:
    residual: np.ndarray          # recording - stimulus part - rhythm
    score: np.ndarray             # artifact score per sample (robust z, dips excluded from scale)
    feature_names: tuple
    features: np.ndarray          # (3, n) the one-sided robust z of each feature
    threshold: float
    dip_candidates: np.ndarray    # sample positions of all candidate dips
    dip_match: np.ndarray         # their correlation with the dip template
    dip_depth: np.ndarray         # their depth (V, positive)
    dips: np.ndarray              # sample positions of the accepted dips
    dip_template: np.ndarray      # median candidate waveform (15 Hz high-passed), V
    dip_half: int
    consistency: float            # median template match of the accepted events
    dip_mask: np.ndarray
    artifact_mask: np.ndarray
    fs: float

    @property
    def mask(self):
        return self.dip_mask | self.artifact_mask

    @property
    def dip_consistency(self):
        """Median correlation of the candidates with the dip template (1 = one waveform)."""
        return float(np.median(self.dip_match)) if len(self.dip_match) else float('nan')

    def summary(self):
        n = len(self.residual)
        return (f'{len(self.dips)} dips (shape match {self.dip_consistency:.2f}) masking '
                f'{100 * self.dip_mask.mean():.1f}% of the samples; artifacts mask '
                f'{100 * (self.artifact_mask & ~self.dip_mask).mean():.1f}% '
                f'({_count_runs(self.artifact_mask)} stretches) at z > {self.threshold:g}')


def _count_runs(mask):
    return int(np.sum(np.diff(np.r_[0, mask.astype(int)]) == 1))


def detect_artifacts(parts, fs, threshold=5.0, dip_z=5.0, dip_half_s=0.025, margin_s=0.02,
                     dip_match=0.7, dropout_s=0.1, dip_zone_s=0.05, edge_s=1.0):
    """Dips and artifacts in the residual of rhythm.decompose()'s model. See the module docstring."""
    x = parts['signal']
    residual = x - parts['clock'] - parts['rhythm']
    n = len(residual)

    # 1. recurring sharp events of the rhythm ("dips"; either sign)
    sharp = sosfiltfilt(butter(4, 15, btype='high', fs=fs, output='sos'), residual)
    sharp_scale = _robust_scale(sharp)
    half = int(dip_half_s * fs)
    track = parts.get('track')
    all_candidates, all_match, all_depth, dips = [], [], [], []
    template = np.zeros(2 * half + 1)
    best_class = -1
    for sign in (-1.0, 1.0):
        candidates, _ = find_peaks(sign * sharp, height=dip_z * sharp_scale, distance=int(0.12 * fs))
        candidates = candidates[(candidates >= half) & (candidates < n - half)]
        depth = sign * sharp[candidates]
        match = np.zeros(len(candidates))
        if len(candidates) >= 3:
            segments = np.array([sharp[c - half:c + half + 1] for c in candidates])
            class_template = np.median(segments, axis=0)
            centred = segments - segments.mean(axis=1, keepdims=True)
            t0 = class_template - class_template.mean()
            match = (centred @ t0) / (np.linalg.norm(centred, axis=1) * np.linalg.norm(t0) + 1e-30)
            consistent = (match >= dip_match) & (depth <= 3 * np.median(depth))
            # A class is a known event of the rhythm only if it is tied to the rhythm's phase
            # (artifacts come at random times relative to it).
            # Rayleigh test: p ~ exp(-n R^2).
            accepted = consistent
            if track is not None and consistent.sum() >= 5:
                phase = np.interp(candidates[consistent], np.arange(len(track)), track)
                k = int(consistent.sum())
                r = abs(np.mean(np.exp(1j * phase)))
                if np.exp(-k * r ** 2) >= 0.01:
                    accepted = np.zeros(len(candidates), dtype=bool)
            elif consistent.sum() < 5:
                accepted = np.zeros(len(candidates), dtype=bool)
            dips.extend(candidates[accepted].tolist())
            if accepted.sum() > best_class:
                best_class, template = accepted.sum(), class_template
        all_candidates.extend(candidates.tolist())
        all_match.extend(match.tolist())
        all_depth.extend(depth.tolist())
    order = np.argsort(all_candidates)
    candidates = np.asarray(all_candidates, dtype=int)[order]
    match = np.asarray(all_match)[order]
    depth = np.asarray(all_depth)[order]
    dips = np.sort(np.asarray(dips, dtype=int))
    in_class = np.isin(candidates, dips)
    consistency = float(np.median(match[in_class])) if in_class.any() else (
        float(np.median(match)) if len(match) else float('nan'))
    dip_mask = np.zeros(n, dtype=bool)
    dip_mask[dips] = True
    dip_mask = _dilate(dip_mask, half)

    # 2-3. artifact features, scaled without the dips and the edges.
    # The excursion and the jump are symmetric quantities: their robust z is taken on the signed
    # values (|x - median| / (1.4826 MAD)).
    # The rhythm's beat timing is smoothed over 2 s, so within edge_s of either end the model is
    # unreliable and its leftover looks like an artifact: nothing is flagged there.
    edge = int(edge_s * fs)
    inner = np.zeros(n, dtype=bool)
    inner[edge:n - edge] = True
    keep = ~dip_mask & inner
    slow = sosfiltfilt(butter(2, 0.5, btype='high', fs=fs, output='sos'), residual)
    jump = np.r_[0.0, np.diff(residual)]
    local = _moving_rms(sosfiltfilt(butter(2, 0.5, btype='high', fs=fs, output='sos'), x),
                        dropout_s * fs)
    loss = -np.log(np.maximum(local, 1e-30))       # large when the recording goes flat
    features = []
    for value in (slow, jump):
        centre = np.median(value[keep])
        features.append(np.abs(value - centre) / _robust_scale(value, keep))
    centre = np.median(loss[keep])
    features.append(np.maximum((loss - centre) / _robust_scale(loss, keep), 0.0))
    # The sample-to-sample change amplifies high frequencies and is heavy-tailed, so ordinary
    # high-frequency bursts can cross the threshold on it. Electrode spikes and step edges are far
    # larger, so this feature counts at half weight (its effective threshold is twice the others').
    features[1] = features[1] / JUMP_STRICTNESS
    features = np.array(features)
    score = features.max(axis=0)
    # A dip's slower flanks reach beyond its masked window and lift the excursion score next to
    # it: within +-dip_zone_s of an accepted dip only extreme scores count as artifacts.
    zone = np.zeros(n, dtype=bool)
    zone[dips] = True
    zone = _dilate(zone, int(dip_zone_s * fs))
    # An accepted event's own size is already limited at acceptance (<= 3x the typical one), so
    # near it the excursion and the jump it causes do not count again; signal loss still does.
    near_score = np.where(zone, features[2], score)
    flagged = (near_score > threshold) & inner
    artifact_mask = _dilate(flagged, int(margin_s * fs))
    return ArtifactResult(residual=residual, score=score,
                          feature_names=('excursion', 'jump', 'signal loss'), features=features,
                          threshold=float(threshold), dip_candidates=candidates, dip_match=match,
                          dip_depth=depth, dips=dips, dip_template=template, dip_half=half, consistency=consistency,
                          dip_mask=dip_mask, artifact_mask=artifact_mask, fs=float(fs))


def cycle_view(values, period=CLOCK_PERIOD):
    """Splits a per-sample array into clock cycles, shape (samples per cycle, cycles)."""
    length = int(round(period))
    count = len(values) // length
    return np.asarray(values[:count * length]).reshape(count, length).T


def masked_average(cycles, cycle_mask):
    """Mean over the cycles not masked at each sample; also returns how many were used there."""
    data = np.where(cycle_mask, np.nan, cycles)
    used = np.sum(~cycle_mask, axis=1)
    with np.errstate(invalid='ignore'):
        average = np.nanmean(data, axis=1)
    return average, used


def weighted_average(cycles, residual_cycles, cycle_mask=None):
    """Each cycle weighted by the inverse of its residual variance (no threshold)."""
    res = residual_cycles if cycle_mask is None else np.where(cycle_mask, np.nan, residual_cycles)
    variance = np.nanvar(res, axis=0)
    weights = 1.0 / np.maximum(variance, np.nanmedian(variance) * 1e-3)
    weights /= weights.sum()
    data = cycles if cycle_mask is None else np.where(cycle_mask, np.nan, cycles)
    w = np.where(np.isnan(data), 0.0, weights[None, :])
    return np.nansum(np.nan_to_num(data) * w, axis=1) / np.maximum(w.sum(axis=1), 1e-30), weights
