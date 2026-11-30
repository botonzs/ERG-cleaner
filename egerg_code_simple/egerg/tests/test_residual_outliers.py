"""Whole periods flagged on the residual of the signal model."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from residual_outliers import residual_period_outliers

FS, PERIOD = 2048.0, 512.0


class ResidualOutlierTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.residual = self.rng.normal(0, 1.0, int(200 * PERIOD))

    def test_clean_residual_flags_almost_nothing(self):
        result = residual_period_outliers(self.residual, PERIOD, FS, knob=4.0)
        self.assertEqual(len(result.score), 200)
        self.assertLessEqual(result.n_flagged, 1)

    def test_planted_artifacts_flag_their_periods(self):
        r = self.residual.copy()
        r[50 * 512 + 100] += 40.0                      # spike
        r[90 * 512 + 200:91 * 512] += 8.0              # step to the end of the period
        r[130 * 512:131 * 512] += 5 * np.sin(np.linspace(0, np.pi, 512))   # movement bump
        result = residual_period_outliers(r, PERIOD, FS, knob=4.0)
        flagged = set(np.flatnonzero(result.mask).tolist())
        self.assertTrue({50, 90, 130} <= flagged, flagged)
        self.assertLessEqual(len(flagged - {50, 90, 130}), 2)
        self.assertIn('residual', result.reason(50))

    def test_one_period_per_light_period_and_fractional_periods(self):
        result = residual_period_outliers(self.rng.normal(size=int(100 * 600.5)), 600.5, FS)
        self.assertEqual(len(result.score), 100)
        shorter = residual_period_outliers(self.rng.normal(size=int(99.5 * 600.5)), 600.5, FS)
        self.assertEqual(len(shorter.score), 99)       # the last, incomplete period is dropped

    def test_only_too_large_is_suspicious(self):
        r = self.residual.copy()
        r[70 * 512:71 * 512] *= 0.05                   # a quiet residual is a period the model fits
        result = residual_period_outliers(r, PERIOD, FS, knob=4.0)
        self.assertFalse(result.mask[70])


if __name__ == '__main__':
    unittest.main()
