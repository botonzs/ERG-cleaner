"""Whole stimulus periods flagged from the residual of the signal model.

The model is the stimulus response (the clock-locked average) plus the second rhythm (rhythm.py);
the residual is the recording minus the model. The response and the second rhythm's average beat
are not in the residual, so what makes a period stand out there is something the model does not
explain: an artifact, signal loss (the residual then holds minus the model), or an unusual beat.

Each period is scored on three features of its residual, each a one-sided robust z-score (only
too large is suspicious): RMS, peak-to-peak and the largest sample-to-sample jump. The jump picks
up high-frequency content and is heavy-tailed, so it counts at half weight, as in
residual_artifacts.py. The median and spread come from the periods away from the first and
last second, where the rhythm model is least reliable, but every period is scored. A period is
flagged when its score passes the threshold.

Unlike residual_artifacts.detect_artifacts(), which masks single samples, this flags whole periods,
which is what the app's list and its clickable recording view work with.
"""

import numpy as np

from epoching import extract_cycles
from outliers import MAD_TO_SD, MethodSpec, OutlierResult

JUMP_WEIGHT = 0.5


def _one_sided_z(values, reference):
    median = np.median(values[reference])
    spread = np.median(np.abs(values[reference] - median)) * MAD_TO_SD
    if spread <= 0:
        spread = np.std(values[reference]) or 1.0
    return np.maximum((values - median) / spread, 0.0)


def period_residuals(residual, period, offset=0.0):
    """The residual cut into stimulus periods, shape (samples, periods), and their starts."""
    return extract_cycles(np.asarray(residual, dtype=float), period, offset=offset,
                          length=int(round(period)))


def residual_period_outliers(residual, period, fs, knob=4.0, offset=0.0, edge_s=1.0):
    """Scores every stimulus period on its residual. Returns an outliers.OutlierResult."""
    cycles, starts = period_residuals(residual, period, offset)
    centred = cycles - cycles.mean(axis=0, keepdims=True)
    features = {
        'residual_rms': np.sqrt(np.mean(centred ** 2, axis=0)),
        'residual_ptp': np.ptp(cycles, axis=0),
        'residual_jump': np.max(np.abs(np.diff(cycles, axis=0)), axis=0),
    }
    edge = edge_s * fs
    inner = (starts >= edge) & (starts + cycles.shape[0] <= len(residual) - edge)
    if inner.sum() < 10:
        inner = np.ones(len(starts), dtype=bool)
    scores = {name: _one_sided_z(values, inner) for name, values in features.items()}
    scores['residual_jump'] = JUMP_WEIGHT * scores['residual_jump']
    score = np.max(np.stack(list(scores.values())), axis=0)
    return OutlierResult('residual', score, score > knob, knob, 'robust z', features, scores)


def _needs_model(cycles, knob=None):
    raise ValueError('the residual detector needs the signal model; call '
                     'residual_period_outliers() with the residual instead')


# Offered by the app next to outliers.METHODS; not in that registry, whose detectors take the
# cycles only, because this one needs the model's residual.
SPEC = MethodSpec(
    'residual', 'Model residual (whole periods)', 'Threshold (robust z)', 4.0, (2.0, 12.0),
    _needs_model, 'Flags a period where the recording departs from the model (stimulus response + '
                  'second rhythm): what the model does not explain.')
