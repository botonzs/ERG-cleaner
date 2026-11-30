"""Tests for following a changing stimulus rate.

The guard that matters is test_refuses_pure_noise: following the phase of noise near the stimulus
rate lines the noise up into a sinusoid, so the check must be judged on what the tracker never
sees and must refuse it.
"""

import unittest

import numpy as np

from helpers import FS, response_shape
from epoching import average_cycle, estimate_period, estimate_phase_offset, extract_cycles
from tracking import extract_tracked_cycles, phase_track, tracked_starts, tracking_report


def wandering_recording(n_cycles=400, period=600.0, wander=0.06, snr=1.0, seed=0):
    """A recording whose stimulus rate drifts by about +-wander (fraction) over tens of seconds."""
    rng = np.random.default_rng(seed)
    n = int(n_cycles * period)
    t = np.arange(n)
    slow = np.cumsum(rng.normal(size=n // 4096 + 2))
    slow = np.interp(t, np.linspace(0, n, len(slow)), (slow - slow.mean()) / (np.ptp(slow) + 1e-9))
    phase = np.cumsum((1.0 / period) * (1 + 2 * wander * slow)) % 1.0
    clean = response_shape(phase)
    return clean / np.abs(clean).max() + rng.normal(0, 1 / snr, n), phase


def _report(signal):
    estimate = estimate_period(signal, FS)
    return tracking_report(signal, FS, estimate.period,
                           estimate_phase_offset(signal, estimate.period), n_shuffle=40)


class TestTracking(unittest.TestCase):

    def test_starts_follow_a_known_wandering_rate(self):
        signal, true_phase = wandering_recording(snr=3.0)
        track = phase_track(signal, FS, FS / 600.0)
        starts = tracked_starts(track).astype(int)
        # at every recovered start the true stimulus phase should be the same
        phases = true_phase[starts[(starts > 4096) & (starts < len(signal) - 4096)]]
        spread = np.abs(np.mean(np.exp(2j * np.pi * phases)))
        self.assertGreater(spread, 0.95)

    def test_recovers_the_response_a_fixed_period_smears(self):
        signal, _ = wandering_recording(snr=1.0)
        estimate = estimate_period(signal, FS)
        fixed, _ = extract_cycles(signal, estimate.period,
                                  offset=estimate_phase_offset(signal, estimate.period))
        tracked, _ = extract_tracked_cycles(signal, FS, estimate.frequency,
                                            int(round(estimate.period)))
        self.assertGreater(np.ptp(average_cycle(tracked)), 2 * np.ptp(average_cycle(fixed)))

    def test_accepts_a_wandering_rate(self):
        report = _report(wandering_recording(snr=1.0)[0])
        self.assertTrue(report.worth_applying, report.summary())

    def test_refuses_pure_noise(self):
        noise = np.random.default_rng(0).normal(size=600 * 400)
        report = _report(noise)
        self.assertFalse(report.worth_applying, report.summary())

    def test_refuses_a_constant_rate(self):
        """Nothing to follow: a fixed period is already right, and tracking must not be sold."""
        report = _report(wandering_recording(wander=0.0, snr=1.0)[0])
        self.assertFalse(report.worth_applying, report.summary())

    def test_track_never_runs_backwards(self):
        noise = np.random.default_rng(1).normal(size=600 * 100)
        track = phase_track(noise, FS, 3.4)
        self.assertTrue(np.all(np.diff(track) >= 0))


if __name__ == '__main__':
    unittest.main()
