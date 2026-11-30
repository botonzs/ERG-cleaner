"""Tests for the outlier detectors.

Two of them guard against specific failures: an Isolation Forest that flags most of a
recording, and a correlation feature that flags many cycles of a clean one.
"""

import unittest

import numpy as np

import outliers
from helpers import plant_artifacts, synthetic_cycles


class TestFeatures(unittest.TestCase):

    def test_amplitude_information_is_kept(self):
        """A cycle six times too large must look six times too large, not be normalised away."""
        cycles = synthetic_cycles(n_cycles=50)
        cycles[:, 0] *= 6.0
        features, _, _ = outliers.cycle_features(cycles)
        self.assertGreater(features['peak_to_peak'][0],
                           4 * np.median(features['peak_to_peak'][1:]))

    def test_correlation_feature_is_not_oversensitive(self):
        """Correlations pile up just below 1 and must not flag clean cycles."""
        cycles = synthetic_cycles(n_cycles=300)
        features, _, _ = outliers.cycle_features(cycles)
        scores = outliers._directional_scores(features)
        flagged = int(np.count_nonzero(scores['template_corr'] > 3.5))
        self.assertLessEqual(flagged, 5, f'{flagged} clean cycles flagged by correlation alone')

    def test_robust_z_is_not_inflated_by_the_outliers_themselves(self):
        values = np.concatenate([np.ones(100), np.full(10, 50.0)])
        z = outliers.robust_z(values)
        self.assertGreater(z[-1], 5.0)


class TestDetectors(unittest.TestCase):

    def test_default_finds_every_kind_of_planted_artifact(self):
        cycles, truth, groups = plant_artifacts(synthetic_cycles(n_cycles=200))
        result = outliers.detect(cycles, 'robust_z')
        for name, indices in groups.items():
            with self.subTest(artifact=name):
                self.assertTrue(result.mask[indices].all(), f'missed a {name} cycle')
        self.assertLessEqual(int(np.count_nonzero(result.mask & ~truth)), 5)

    def test_clean_recording_is_left_almost_alone(self):
        result = outliers.detect(synthetic_cycles(n_cycles=200), 'robust_z')
        self.assertLessEqual(result.n_flagged, 10)

    def test_isolation_forest_flags_about_the_requested_fraction(self):
        """At its default the Isolation Forest flags about the expected share, not most cycles."""
        cycles = synthetic_cycles(n_cycles=200)
        result = outliers.detect(cycles, 'isolation_forest', knob=0.05)
        self.assertLessEqual(result.n_flagged, 30)

    def test_amplitude_baseline_finds_oversized_cycles(self):
        cycles = synthetic_cycles(n_cycles=100)
        cycles[:, 0] *= 8.0
        result = outliers.detect(cycles, 'amplitude_z')
        self.assertTrue(result.mask[0])

    @unittest.skipUnless(__import__('importlib').util.find_spec('fastdtw'),
                         'fastdtw is not installed')
    def test_dtw_detector_runs_and_finds_a_bad_cycle(self):
        cycles = synthetic_cycles(n_cycles=40, length=128)
        cycles[:, 0] *= 6.0
        result = outliers.detect(cycles, 'dtw_template')
        self.assertTrue(result.mask[0])

    def test_every_method_returns_the_same_kind_of_result(self):
        cycles = synthetic_cycles(n_cycles=60, length=128)
        for key, spec in outliers.METHODS.items():
            if key == 'dtw_template' and not __import__('importlib').util.find_spec('fastdtw'):
                continue
            with self.subTest(method=key):
                result = outliers.detect(cycles, key)
                self.assertEqual(result.score.shape, (cycles.shape[1],))
                self.assertEqual(result.mask.shape, (cycles.shape[1],))
                self.assertEqual(result.mask.dtype, np.dtype(bool))
                self.assertTrue(np.all(np.isfinite(result.score)))
                self.assertIsInstance(result.reason(0), str)
                self.assertEqual(result.method, key)
                self.assertTrue(spec.limits[0] <= spec.default <= spec.limits[1])

    def test_higher_threshold_flags_fewer_cycles(self):
        cycles, _, _ = plant_artifacts(synthetic_cycles(n_cycles=200))
        loose = outliers.detect(cycles, 'robust_z', knob=3.0).n_flagged
        strict = outliers.detect(cycles, 'robust_z', knob=8.0).n_flagged
        self.assertGreaterEqual(loose, strict)

    def test_unknown_method_is_rejected(self):
        with self.assertRaises(KeyError):
            outliers.detect(synthetic_cycles(n_cycles=10, length=64), 'no_such_method')


if __name__ == '__main__':
    unittest.main()
