"""Outlier scoring for the extracted cycles.

Several detectors sit behind one interface so that they can be compared on the same recording.
Every detector returns an OutlierResult whose 'score' is one
value per cycle, where a higher value always means more suspicious, so the same plot and the same
list can serve all of them.

The cycles are expected in the (samples, n_cycles) layout used by the rest of the project.
"""

from dataclasses import dataclass, field

import numpy as np

# turns a median absolute deviation into something comparable to a standard deviation
MAD_TO_SD = 1.4826

# which direction of a feature is suspicious
DIRECTIONS = {
    'peak_to_peak': 'both',    # too large is an artifact, too small is a dead trace
    'rms': 'both',
    'max_jump': 'high',        # a step or spike in the middle of the cycle
    'template_corr': 'low',    # a cycle that does not look like the others
}

FEATURE_LABELS = {
    'peak_to_peak': 'peak-to-peak amplitude',
    'rms': 'RMS',
    'max_jump': 'largest sample-to-sample jump',
    'template_corr': 'correlation with the median cycle',
    'residual_rms': 'residual RMS',                      # residual_outliers.py
    'residual_ptp': 'residual peak-to-peak',
    'residual_jump': 'largest jump in the residual',
    'shape_corr': 'form differs from the model',         # shape_outliers.py
    'gain': 'size differs from the model',
    'lag': 'shifted against the model',
}


@dataclass
class OutlierResult:
    """Scores and flags for one recording, plus what produced them."""

    method: str
    score: np.ndarray          # per cycle, higher = more suspicious
    mask: np.ndarray           # True = flagged
    knob: float                # the single setting that was used
    unit: str                  # what 'score' is measured in
    features: dict = field(default_factory=dict)        # raw feature values per cycle
    feature_scores: dict = field(default_factory=dict)  # directional robust z per cycle

    @property
    def n_flagged(self):
        return int(np.count_nonzero(self.mask))

    def reason(self, index):
        """Which feature made this cycle stand out, for the list in the app."""
        if not self.feature_scores:
            return f'{self.unit} {self.score[index]:.2f}'
        worst_name, worst_value = None, -np.inf
        for name, values in self.feature_scores.items():
            if values[index] > worst_value:
                worst_name, worst_value = name, values[index]
        return f'{FEATURE_LABELS.get(worst_name, worst_name)} ({worst_value:+.1f})'


def robust_z(values):
    """Median/MAD z-score: a few extreme cycles cannot hide themselves by inflating the spread.

    When more than half the values are identical the MAD is exactly zero — a recording with many
    flat or zeroed cycles does this — so the spread falls back to the interquartile range and then
    to the mean absolute deviation. It deliberately does NOT fall back to the standard deviation,
    which the extreme values inflate themselves: with 100 identical values and 10 far-off ones,
    the standard deviation puts those ten at only 3.5 sigma, while the mean absolute deviation puts
    them at 11.
    """
    values = np.asarray(values, dtype=float)
    median = np.median(values)
    deviations = np.abs(values - median)

    spread = np.median(deviations) * MAD_TO_SD
    if spread <= 0:
        spread = (np.percentile(values, 75) - np.percentile(values, 25)) / 1.349
    if spread <= 0:
        spread = np.mean(deviations)
    if spread <= 0:
        return np.zeros_like(values)
    return (values - median) / spread


def cycle_features(cycles):
    """Per-cycle summary values.

    Every cycle is divided by ONE common scale taken from the whole recording, never by its own
    spread, so that a cycle which is simply too big stays too big.
    """
    cycles = np.asarray(cycles, dtype=float)
    scale = np.median(np.abs(cycles - np.median(cycles))) * MAD_TO_SD
    if scale <= 0:
        scale = np.std(cycles) or 1.0
    x = cycles / scale

    centred = x - x.mean(axis=0, keepdims=True)
    template = np.median(x, axis=1)
    template_centred = template - template.mean()

    denominator = np.sqrt(np.sum(centred ** 2, axis=0) * np.sum(template_centred ** 2))
    correlation = np.where(denominator > 0,
                           np.sum(centred * template_centred[:, None], axis=0),
                           0.0) / np.where(denominator > 0, denominator, 1.0)

    features = {
        'peak_to_peak': np.ptp(x, axis=0),
        'rms': np.sqrt(np.mean(centred ** 2, axis=0)),
        'max_jump': np.max(np.abs(np.diff(x, axis=0)), axis=0),
        'template_corr': correlation,
    }
    return features, template, scale


def _feature_z(name, values):
    """Robust z of one feature, after straightening it out if it is a bounded quantity.

    A correlation cannot exceed 1 and in a clean recording the cycles pile up just below it, so
    its median absolute deviation is tiny and perfectly ordinary cycles come out several 'sigma'
    away. The Fisher
    transform (arctanh) spreads that pile out and removes the effect.
    """
    values = np.asarray(values, dtype=float)
    if name == 'template_corr':
        values = np.arctanh(np.clip(values, -0.999999, 0.999999))
    return robust_z(values)


def _directional_scores(features):
    """Turns each feature into 'how suspicious', in robust-z units."""
    scores = {}
    for name, values in features.items():
        z = _feature_z(name, values)
        direction = DIRECTIONS.get(name, 'both')
        if direction == 'both':
            scores[name] = np.abs(z)
        elif direction == 'high':
            scores[name] = z
        else:
            scores[name] = -z
    return scores


def detect_robust_z(cycles, knob=3.5):
    """Default detector: flag a cycle when ANY feature is far from the median cycle.

    'knob' is a threshold in robust-z units and means the same thing in every recording.
    """
    features, _, _ = cycle_features(cycles)
    feature_scores = _directional_scores(features)
    score = np.max(np.stack(list(feature_scores.values())), axis=0)
    return OutlierResult('robust_z', score, score > knob, knob, 'robust z',
                         features, feature_scores)


def detect_isolation_forest(cycles, knob=0.05, random_state=42):
    """Isolation Forest on the same interpretable features.

    'knob' is the expected fraction of outliers (contamination), NOT a threshold. The flags come
    from the model's own decision, not from thresholding a rescaled score.
    """
    from sklearn.ensemble import IsolationForest

    features, _, _ = cycle_features(cycles)
    X = np.column_stack([robust_z(values) for values in features.values()])

    contamination = float(np.clip(knob, 0.001, 0.5))
    model = IsolationForest(contamination=contamination, random_state=random_state)
    predictions = model.fit_predict(X)
    score = -model.score_samples(X)  # score_samples: higher = more normal, so flip it

    return OutlierResult('isolation_forest', score, predictions == -1, knob,
                         'anomaly score', features, _directional_scores(features))


def detect_amplitude_z(cycles, knob=3.0):
    """A simple baseline: the classic mean/SD z-score of the largest deflection.
    """
    cycles = np.asarray(cycles, dtype=float)
    peak = np.max(np.abs(cycles), axis=0)
    spread = np.std(peak, ddof=1)
    score = np.abs(peak - np.mean(peak)) / (spread if spread > 0 else 1.0)
    features, _, _ = cycle_features(cycles)
    return OutlierResult('amplitude_z', score, score > knob, knob, 'z',
                         features, {'peak_amplitude': score})


def detect_dtw_template(cycles, knob=3.5, downsample=4):
    """DTW distance from each cycle to the median cycle, then a robust z-score of the distances.

    Slower than the others, and mostly interesting because it tolerates small timing differences
    between cycles. 'downsample' keeps it usable on several hundred cycles.
    """
    try:
        from fastdtw import fastdtw
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the DTW detector needs the 'fastdtw' package (pip install fastdtw)") from exc

    features, template, scale = cycle_features(cycles)
    x = np.asarray(cycles, dtype=float) / scale

    step = max(int(downsample), 1)
    reference = np.ascontiguousarray(template[::step], dtype=float)

    def distance(a, b):
        return float(abs(a - b))

    distances = np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        current = np.ascontiguousarray(x[::step, i], dtype=float)
        distances[i], _ = fastdtw(current, reference, dist=distance)

    score = robust_z(distances)
    feature_scores = _directional_scores(features)
    feature_scores['dtw_distance'] = score
    return OutlierResult('dtw_template', score, score > knob, knob, 'robust z',
                         {**features, 'dtw_distance': distances}, feature_scores)


@dataclass
class MethodSpec:
    """Everything the app needs to offer one detector."""

    key: str
    label: str
    knob_label: str
    default: float
    limits: tuple
    function: callable
    note: str = ''


METHODS = {
    'robust_z': MethodSpec(
        'robust_z', 'Robust z-score (features)', 'Threshold (robust z)', 3.5, (1.0, 10.0),
        detect_robust_z, 'Flags a cycle when any feature is far from the median cycle.'),
    'isolation_forest': MethodSpec(
        'isolation_forest', 'Isolation Forest', 'Expected outlier fraction', 0.05, (0.01, 0.5),
        detect_isolation_forest, 'Unsupervised model fitted on the same features.'),
    'amplitude_z': MethodSpec(
        'amplitude_z', 'Amplitude z-score (simple baseline)', 'Threshold (z)', 3.0, (1.0, 10.0),
        detect_amplitude_z, 'The classic mean/SD z-score of the largest deflection.'),
    'dtw_template': MethodSpec(
        'dtw_template', 'DTW distance to median cycle', 'Threshold (robust z)', 3.5, (1.0, 10.0),
        detect_dtw_template, 'Tolerates small timing differences; slower.'),
}

DEFAULT_METHOD = 'robust_z'


def detect(cycles, method=DEFAULT_METHOD, knob=None, **kwargs):
    """Runs one detector by name."""
    if method not in METHODS:
        raise KeyError(f'unknown method {method!r}, choose from {sorted(METHODS)}')
    spec = METHODS[method]
    return spec.function(cycles, knob=spec.default if knob is None else knob, **kwargs)
