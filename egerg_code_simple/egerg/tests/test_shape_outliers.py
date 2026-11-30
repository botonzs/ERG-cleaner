"""Whole periods flagged when the recording departs from the model's form."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from shape_outliers import combined_outliers, model_shape_outliers

FS, L = 2048.0, 512


def recording(n=200, seed=2, with_rhythm=False):
    """A model (a 4 Hz response plus a wandering 3.4 Hz wave) and the recording = model + noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n * L) / FS
    response = np.tile(np.exp(-((np.arange(L) / FS - 0.06) / 0.02) ** 2), n)
    phase = 2 * np.pi * np.cumsum(3.4 + 0.1 * np.sin(2 * np.pi * t / 30)) / FS
    rhythm = 1.5 * np.sin(phase) + 0.5 * np.sin(2 * phase)
    model = response + rhythm
    x = model + rng.normal(0, 0.3, len(model))
    return (x, model, rhythm) if with_rhythm else (x, model)


class ShapeOutlierTests(unittest.TestCase):
    def test_clean_recording_flags_almost_nothing(self):
        x, model = recording()
        self.assertLessEqual(model_shape_outliers(x, model, L, FS).n_flagged, 2)

    def test_a_period_of_another_form_is_flagged_by_its_form(self):
        x, model = recording()
        c = 80
        seg = slice(c * L, (c + 1) * L)
        x[seg] = x[seg].mean() + np.roll(x[seg] - x[seg].mean(), L // 2)[::-1]   # same values, other form
        result = model_shape_outliers(x, model, L, FS)
        self.assertTrue(result.mask[c])
        self.assertIn('form', result.reason(c))

    def test_a_period_of_another_size_is_flagged_by_its_size(self):
        x, model = recording()
        c = 120
        seg = slice(c * L, (c + 1) * L)
        x[seg] = x[seg].mean() + 2.5 * (x[seg] - x[seg].mean())
        result = model_shape_outliers(x, model, L, FS)
        self.assertTrue(result.mask[c])
        self.assertIn('size', result.reason(c))

    def test_a_heartbeat_that_comes_late_is_tolerated_and_its_lag_reported(self):
        """Beat-to-beat timing of the second rhythm is physiology: only the rhythm may shift."""
        x, model, rhythm = recording(seed=4, with_rhythm=True)
        c = 60
        seg = slice(c * L, (c + 1) * L)
        late = slice(c * L - 50, (c + 1) * L - 50)                 # the beat 24 ms late
        x[seg] = (model - rhythm)[seg] + rhythm[late] + 0.3 * np.random.default_rng(9).normal(size=L)
        result = model_shape_outliers(x, model, L, FS, rhythm=rhythm)
        self.assertAlmostEqual(result.features['lag'][c], 50 / FS, delta=3 / FS)
        self.assertFalse(result.mask[c])
        fixed = model_shape_outliers(x, model, L, FS)               # without the rhythm: no shift
        self.assertEqual(fixed.features['lag'][c], 0.0)

    def test_combined_covers_a_spike_the_form_hardly_sees(self):
        x, model = recording()
        x[40 * L + 200] += 25.0
        self.assertTrue(combined_outliers(x, model, L, FS).mask[40])


if __name__ == '__main__':
    unittest.main()
