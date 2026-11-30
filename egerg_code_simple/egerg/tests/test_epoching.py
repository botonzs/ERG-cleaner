"""Tests for the cycle extraction.

The important one is test_pure_noise_averages_flat: aligning every cycle on its own peak makes a
response-shaped average out of pure noise, and the fixed-period cut must not.
Run with:  python -m unittest discover -s egerg/tests -t egerg/tests
"""

import unittest

import numpy as np
from scipy.signal import find_peaks

from helpers import FS, drifting_recording, synthetic_recording
from epoching import (average_cycle, block_phases, correct_phase_drift, estimate_period,
                      estimate_phase_offset, extract_cycles, phase_drift_report,
                      smooth_phases, split_half_agreement)


class TestPeriodEstimation(unittest.TestCase):

    def test_recovers_known_period(self):
        for period in (512.0, 512.37, 597.5, 610.0):
            with self.subTest(period=period):
                signal = synthetic_recording(period=period, n_cycles=200, snr=5.0)
                estimate = estimate_period(signal, FS)
                self.assertAlmostEqual(estimate.period, period, delta=period * 0.005)

    def test_survives_heavy_noise(self):
        signal = synthetic_recording(period=512.0, n_cycles=300, snr=0.3)
        estimate = estimate_period(signal, FS)
        self.assertAlmostEqual(estimate.period, 512.0, delta=5.0)

    def test_does_not_lock_onto_a_multiple_of_the_period(self):
        """A period found twice too long: two identical humps inside one 'cycle'."""
        signal = synthetic_recording(period=1200.0, n_cycles=150, snr=3.0, repeats_per_cycle=2)
        estimate = estimate_period(signal, FS)
        self.assertAlmostEqual(estimate.period, 600.0, delta=15.0)

    def test_confidence_is_low_for_noise(self):
        rng = np.random.default_rng(0)
        estimate = estimate_period(rng.normal(size=100_000), FS)
        self.assertLess(estimate.confidence, 0.2)

    def test_confidence_is_high_for_a_clean_signal(self):
        signal = synthetic_recording(period=512.0, n_cycles=200, snr=8.0)
        self.assertGreater(estimate_period(signal, FS).confidence, 0.5)


class TestCycleExtraction(unittest.TestCase):

    def test_pure_noise_averages_flat(self):
        """Pure noise must not produce a response. Peak alignment fails this; fixed cuts pass."""
        rng = np.random.default_rng(0)
        noise = rng.normal(size=300 * 512)

        cycles, _ = extract_cycles(noise, 512.0, offset=0.0)
        fixed = np.ptp(average_cycle(cycles))

        # aligning every cycle on its own peak, for contrast
        inverted = -noise
        peaks, _ = find_peaks(inverted, distance=int(512 * 0.75))
        windows = [inverted[p - 256:p + 256] for p in peaks
                   if p - 256 >= 0 and p + 256 <= len(inverted)]
        peak_aligned = np.ptp(np.mean(windows, axis=0))

        self.assertLess(fixed, 0.8, 'fixed-period average should stay near the noise floor')
        self.assertGreater(peak_aligned, 3 * fixed,
                           'the peak-aligned average should show the artifact this test guards')

    def test_cuts_do_not_drift(self):
        cycles, starts = extract_cycles(np.zeros(100_000), 512.4, offset=3.0)
        spacing = np.diff(starts)
        self.assertTrue(np.allclose(spacing, 512.4))
        self.assertAlmostEqual(starts[0], 3.0)

    def test_fractional_period_keeps_more_signal_than_rounding(self):
        period = 512.4
        signal = synthetic_recording(period=period, n_cycles=300, snr=3.0)
        offset = estimate_phase_offset(signal, period)

        fractional, _ = extract_cycles(signal, period, offset=offset)
        rounded, _ = extract_cycles(signal, round(period), offset=offset)
        self.assertGreater(np.ptp(average_cycle(fractional)),
                           1.3 * np.ptp(average_cycle(rounded)))

    def test_shape_and_count(self):
        cycles, starts = extract_cycles(np.arange(10_000, dtype=float), 500.0, offset=0.0)
        self.assertEqual(cycles.shape[0], 500)
        self.assertEqual(cycles.shape[1], len(starts))
        self.assertEqual(cycles.shape[1], 20)

    def test_polarity_is_preserved(self):
        """A positive-going response must stay positive-going."""
        rng = np.random.default_rng(0)
        period = 512.0
        n = int(period * 100)
        phase = (np.arange(n) / period) % 1.0
        signal = np.exp(-((phase - 0.3) ** 2) / 0.004) + rng.normal(0, 0.1, n)

        offset = estimate_phase_offset(signal, period)
        cycles, _ = extract_cycles(signal, period, offset=offset)
        average = average_cycle(cycles)
        self.assertGreater(np.max(average), abs(np.min(average)))

    def test_phase_offset_is_consistent_under_a_shift(self):
        period = 512.0
        signal = synthetic_recording(period=period, n_cycles=200, snr=5.0)
        base = estimate_phase_offset(signal, period)
        shifted = estimate_phase_offset(np.roll(signal, 100), period)
        self.assertAlmostEqual((shifted - base) % period, 100.0, delta=5.0)

    def test_averaging_respects_the_mask(self):
        cycles = np.ones((10, 4))
        cycles[:, 1] = 5.0
        mask = np.array([True, False, True, True])
        self.assertTrue(np.allclose(average_cycle(cycles, mask=mask), 1.0))


class TestPhaseDrift(unittest.TestCase):
    """The correction must recover a real drift and must refuse to 'find' one in noise."""

    def _cycles(self, signal, period=512.0):
        return extract_cycles(signal, period, offset=estimate_phase_offset(signal, period))[0]

    def test_smoothing_handles_the_wrap_at_pi(self):
        smoothed = smooth_phases(np.array([3.10, -3.10, 3.12, -3.12, 3.14]), window=3)
        self.assertTrue(np.all(np.abs(np.abs(smoothed) - np.pi) < 0.2),
                        f'smoothing wrapped through zero: {smoothed}')

    def test_measures_a_known_drift(self):
        cycles = self._cycles(drifting_recording(drift=0.8, snr=5.0))
        phases = block_phases(cycles, block=20)
        self.assertGreater(np.ptp(np.unwrap(phases)), 0.8)

    def test_correction_recovers_a_real_drift(self):
        cycles = self._cycles(drifting_recording(drift=0.9, snr=3.0, n_cycles=300))
        report = phase_drift_report(cycles, block=20, n_shuffle=100)
        self.assertGreater(report.gain, 1.1)
        self.assertLess(report.p_value, 0.05)
        self.assertTrue(report.worth_applying, report.summary())

    def test_correction_improves_reproducibility_of_a_real_drift(self):
        cycles = self._cycles(drifting_recording(drift=1.2, snr=3.0, n_cycles=400))
        corrected, _ = correct_phase_drift(cycles, block=20)
        self.assertGreater(split_half_agreement(corrected, block=20),
                           split_half_agreement(cycles, block=20))

    def test_refuses_to_correct_pure_noise(self):
        """The guard that matters: rotating blocks can align anything, including noise."""
        rng = np.random.default_rng(0)
        noise = rng.normal(size=(512, 300))
        report = phase_drift_report(noise, block=20, n_shuffle=100)
        self.assertFalse(report.worth_applying, report.summary())

    def test_refuses_when_there_is_no_drift(self):
        cycles = self._cycles(synthetic_recording(period=512.0, n_cycles=300, snr=5.0))
        report = phase_drift_report(cycles, block=20, n_shuffle=100)
        self.assertFalse(report.worth_applying, report.summary())

    def test_zero_phases_leave_the_cycles_alone(self):
        cycles = self._cycles(synthetic_recording(period=512.0, n_cycles=100, snr=8.0))
        corrected, _ = correct_phase_drift(cycles, block=20, smooth=1,
                                           phases=np.zeros(cycles.shape[1] // 20))
        self.assertTrue(np.allclose(corrected, cycles[:, :corrected.shape[1]], atol=1e-9))

    def _source(self, signal, period=512.0):
        offset = estimate_phase_offset(signal, period)
        return extract_cycles(signal, period, offset=offset)[0], (signal, period, offset)

    def test_recut_leaves_no_wrap_around_step(self):
        """Rotating each cycle wraps its end round to its start, leaving a step wherever the wrap
        lands. Re-cutting from the recording must not."""
        signal = drifting_recording(drift=1.2, snr=50.0, n_cycles=300)
        t = np.arange(len(signal))
        signal = signal + 2.0 * np.sin(2 * np.pi * t / (10.3 * 512.0))   # slow baseline wander
        cycles, source = self._source(signal)
        typical = np.median(np.abs(np.diff(cycles, axis=0)))
        rotated, _ = correct_phase_drift(cycles, block=20)
        recut, _ = correct_phase_drift(cycles, block=20, source=source)
        jumps = lambda c: int(np.sum(np.abs(np.diff(c, axis=0)) > 20 * typical))
        self.assertGreater(jumps(rotated), 0, 'the test signal should expose the wrap')
        self.assertEqual(jumps(recut), 0)

    def test_recut_matches_rotation_on_a_periodic_signal(self):
        """Without baseline wander the two methods are the same shift."""
        signal = drifting_recording(drift=1.0, snr=1e6, n_cycles=200)
        cycles, source = self._source(signal)
        rotated, _ = correct_phase_drift(cycles, block=20)
        recut, _ = correct_phase_drift(cycles, block=20, source=source)
        # not exact: the phase keeps drifting inside a cycle, which only the re-cut follows
        error = np.sqrt(np.mean((rotated - recut) ** 2) / np.mean(rotated ** 2))
        self.assertLess(error, 0.05)

    def test_recut_recovers_a_real_drift_and_refuses_noise(self):
        cycles, source = self._source(drifting_recording(drift=0.9, snr=3.0, n_cycles=300))
        report = phase_drift_report(cycles, block=20, n_shuffle=100, source=source)
        self.assertTrue(report.worth_applying, report.summary())
        noise = np.random.default_rng(0).normal(size=512 * 300)
        cycles, source = self._source(noise)
        report = phase_drift_report(cycles, block=20, n_shuffle=100, source=source)
        self.assertFalse(report.worth_applying, report.summary())

    def test_report_is_safe_with_too_few_cycles(self):
        report = phase_drift_report(np.zeros((512, 10)), block=20)
        self.assertFalse(report.worth_applying)


if __name__ == '__main__':
    unittest.main()
