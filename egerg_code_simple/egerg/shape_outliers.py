"""Whole periods flagged when the recording departs from the FORM of the model.

residual_outliers.py asks how large the residual is in a period. This asks how well the model's
waveform describes the period, allowing the two things a real period may legitimately vary in:
its size, and the timing of the second rhythm. For every stimulus period the model's segment is
fitted to the recording as

    a * (stimulus response(t) + rhythm(t - lag)) + b,

with the lag searched within +-max_lag_s. Only the rhythm is shifted: the stimulus response is
locked to the light and cannot move, but the second rhythm varies from
beat to beat in timing, which its model, followed with a 2 s smoothing, does not follow, so a
fixed alignment would call ordinary beats "of another form". Two features are scored:

  - shape_corr: the correlation at the best lag. Low = the form differs from the model's, whatever
    the size (a period replaced by something else, a beat of another shape, an artifact that
    changes the form). Fisher-transformed, since a correlation is bounded and piles up near 1
    (as in outliers.py), and scored low-sided.
  - gain: the size of the period against the model's, as log(RMS of the period / RMS of the
    model's segment), so it does not depend on the form (a regression coefficient would: it
    falls towards 0 whenever the correlation is low). Far from the usual in either direction =
    a much larger or smaller beat, or a dropout that shrinks everything.

The best lag is reported as a feature but not scored: it measures the second rhythm's beat-to-beat
timing, which is physiology, not an artifact.

Each score is a robust z against the periods away from the first and last second (the rhythm model
is least reliable there); a period's score is the larger of the two, and it is flagged above the
threshold. combined_outliers() also takes the residual detector's features, so one score
covers both "too much is unexplained" and "the form or size is wrong".
"""

import numpy as np

from epoching import extract_cycles
from outliers import MAD_TO_SD, MethodSpec, OutlierResult
from residual_outliers import residual_period_outliers

MAX_LAG_S = 0.04


def _z(values, reference):
    median = np.median(values[reference])
    spread = np.median(np.abs(values[reference] - median)) * MAD_TO_SD
    if spread <= 0:
        spread = np.std(values[reference]) or 1.0
    return (values - median) / spread


def _inner(starts, length, n, fs, edge_s):
    inner = (starts >= edge_s * fs) & (starts + length <= n - edge_s * fs)
    return inner if inner.sum() >= 10 else np.ones(len(starts), dtype=bool)


def _segments(series, starts, length, lag=0):
    index = np.clip(starts[None, :] + np.arange(length)[:, None] - lag, 0, len(series) - 1)
    return np.interp(index.ravel(), np.arange(len(series)), series).reshape(index.shape)


def shape_features(signal, model, period, fs, rhythm=None, offset=0.0, max_lag_s=MAX_LAG_S,
                   lag_step=1):
    """Per period: correlation at the best rhythm lag, log RMS ratio to the model there, and the
    best lag (s). 'rhythm' is the part of 'model' that may shift; without it nothing shifts."""
    signal = np.asarray(signal, dtype=float)
    model = np.asarray(model, dtype=float)
    length = int(round(period))
    cycles, starts = extract_cycles(signal, period, offset=offset, length=length)
    x = cycles - cycles.mean(axis=0, keepdims=True)
    x_norm = np.sqrt(np.sum(x ** 2, axis=0))
    if rhythm is None:
        fixed, moving, lags = _segments(model, starts, length), None, [0]
    else:
        rhythm = np.asarray(rhythm, dtype=float)
        fixed = _segments(model - rhythm, starts, length)
        max_lag = int(round(max_lag_s * fs))
        lags = range(-max_lag, max_lag + 1, max(int(lag_step), 1))
    best_corr = np.full(len(starts), -np.inf)
    best_gain = np.zeros(len(starts))
    best_lag = np.zeros(len(starts))
    for lag in lags:
        m = fixed if rhythm is None else fixed + _segments(rhythm, starts, length, lag)
        m = m - m.mean(axis=0, keepdims=True)
        m_norm = np.sqrt(np.sum(m ** 2, axis=0))
        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.where(m_norm > 0, np.sum(x * m, axis=0) / (x_norm * m_norm), 0.0)
        better = corr > best_corr
        best_corr[better] = corr[better]
        best_gain[better] = np.log(np.maximum(x_norm, 1e-30) / np.maximum(m_norm, 1e-30))[better]
        best_lag[better] = lag / fs
    return {'shape_corr': best_corr, 'gain': best_gain, 'lag': best_lag}, starts


def model_shape_outliers(signal, model, period, fs, knob=4.0, rhythm=None, offset=0.0,
                         edge_s=1.0, max_lag_s=MAX_LAG_S):
    """Scores every stimulus period on how well the model's form fits it. An OutlierResult."""
    features, starts = shape_features(signal, model, period, fs, rhythm, offset, max_lag_s)
    inner = _inner(starts, int(round(period)), len(signal), fs, edge_s)
    fisher = np.arctanh(np.clip(features['shape_corr'], -0.999999, 0.999999))
    scores = {
        'shape_corr': np.maximum(-_z(fisher, inner), 0.0),
        'gain': np.abs(_z(features['gain'], inner)),
    }
    score = np.max(np.stack(list(scores.values())), axis=0)
    return OutlierResult('shape', score, score > knob, knob, 'robust z', features, scores)


def combined_outliers(signal, model, period, fs, knob=4.0, rhythm=None, offset=0.0, edge_s=1.0):
    """The residual detector's features and the shape features together: the largest of all."""
    residual = residual_period_outliers(np.asarray(signal) - np.asarray(model), period, fs,
                                        knob=knob, offset=offset, edge_s=edge_s)
    shape = model_shape_outliers(signal, model, period, fs, knob=knob, rhythm=rhythm,
                                 offset=offset, edge_s=edge_s)
    features = {**residual.features, **shape.features}
    scores = {**residual.feature_scores, **shape.feature_scores}
    score = np.max(np.stack(list(scores.values())), axis=0)
    return OutlierResult('combined', score, score > knob, knob, 'robust z', features, scores)


def _needs_model(cycles, knob=None):
    raise ValueError('this detector needs the signal model; call model_shape_outliers() or '
                     'combined_outliers() with the recording and the model instead')


SHAPE_SPEC = MethodSpec(
    'shape', 'Model shape (form and size)', 'Threshold (robust z)', 4.0, (2.0, 12.0),
    _needs_model, 'Fits the model to every period (its size free, the heartbeat allowed to shift '
                  'by up to 40 ms) and flags a period whose form or size does not match it.')
COMBINED_SPEC = MethodSpec(
    'combined', 'Model residual + shape', 'Threshold (robust z)', 4.0, (2.0, 12.0),
    _needs_model, 'Both model-based detectors at once: flags a period if too much is unexplained '
                  'or its form or size does not match the model.')
