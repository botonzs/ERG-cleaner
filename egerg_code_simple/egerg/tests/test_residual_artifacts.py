"""Tests for the rhythm- and dip-aware artifact detection.

The guards that matter: an injected artifact is masked; recurring dips of one shape are recognised
as dips and not flagged as artifacts; a clean recording is hardly masked at all; and masking with
an empty mask leaves the average unchanged.
"""

import unittest

import numpy as np

from residual_artifacts import cycle_view, detect_artifacts, masked_average, weighted_average
from rhythm import decompose, find_rhythm
from test_rhythm import FS, recording


def _dip(width_s=0.008):
    t = np.arange(-int(0.025 * FS), int(0.025 * FS) + 1) / FS
    return -np.exp(-(t / width_s) ** 2)


def _add_dips(x, depth=3.0, share=0.1, seed=4):
    """Dips as in the real recordings: in a random tenth of the beats, near one phase of the
    rhythm (with some spread), not in every beat and not at random times."""
    rng = np.random.default_rng(seed)
    frequency, _ = find_rhythm(x, FS)
    track = decompose(x, FS, frequency)['track']
    beats = np.arange(np.ceil(track[0] / (2 * np.pi)) + 2, np.floor(track[-1] / (2 * np.pi)) - 2)
    chosen = rng.choice(beats, size=int(share * len(beats)), replace=False)
    targets = 2 * np.pi * (chosen + 0.6 + rng.normal(0, 0.05, len(chosen)))
    positions = np.interp(targets, track, np.arange(len(track))).astype(int)
    y = x.copy()
    shape = _dip()
    for p in positions:
        y[p - len(shape) // 2:p + len(shape) // 2 + 1] += depth * shape
    return y, positions


def _detect(x):
    frequency, _ = find_rhythm(x, FS)
    parts = decompose(x, FS, frequency)
    return parts, detect_artifacts(parts, FS)


def smooth_recording(n_cycles=200, noise=0.3, seed=0):
    """Like the real recordings: the 4 Hz response plus a smooth, wandering second rhythm (its
    average beat is a smooth wave) and noise; no sharp event in every beat."""
    from test_rhythm import RESPONSE
    rng = np.random.default_rng(seed)
    n = n_cycles * 512
    slow = np.cumsum(rng.normal(size=n // 4096 + 2))
    slow = np.interp(np.arange(n), np.linspace(0, n, len(slow)), (slow - slow.min()) / (np.ptp(slow) + 1e-9))
    phase = np.cumsum((3.3 + 0.4 * slow) / FS)
    return np.tile(RESPONSE, n_cycles) + 3.0 * np.cos(2 * np.pi * phase) + rng.normal(0, noise, n)


class TestResidualArtifacts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.clean = smooth_recording()

    def test_clean_recording_is_hardly_masked(self):
        _, art = _detect(self.clean)
        self.assertLess(art.mask.mean(), 0.01, art.summary())

    def test_sharp_event_in_every_beat_is_a_known_event(self):
        """Harsher than the real data: a sharp spike in every beat, which the smoothed beat timing
        blurs out of the rhythm template. Tied to the rhythm's phase, most of it is recognised as a
        known event; its side lobes still leave a few per cent flagged (a known limitation)."""
        _, art = _detect(recording(3.3, 3.7, noise=0.3, n_cycles=200))
        self.assertGreater(len(art.dips), 100, art.summary())
        self.assertLess((art.artifact_mask & ~art.dip_mask).mean(), 0.06, art.summary())

    def test_random_spikes_stay_artifacts(self):
        """Many identical spikes at random times are not tied to the rhythm: still artifacts."""
        x = self.clean.copy()
        rng = np.random.default_rng(7)
        positions = rng.choice(np.arange(2 * 512, len(x) - 2 * 512), size=20, replace=False)
        for p in positions:
            x[p:p + 5] += 15.0 * np.hanning(7)[1:-1]
        _, art = _detect(x)
        self.assertGreater(np.mean([art.artifact_mask[p:p + 5].any() for p in positions]), 0.9,
                           art.summary())

    def test_injected_spike_and_dropout_are_masked(self):
        x = self.clean.copy()
        spike_at = 70 * 512 + 200
        x[spike_at:spike_at + 5] += 15.0 * np.hanning(7)[1:-1]
        drop = slice(130 * 512, 131 * 512)
        x[drop] = x[drop].mean() + 0.05 * (x[drop] - x[drop].mean())
        _, art = _detect(x)
        self.assertTrue(art.artifact_mask[spike_at:spike_at + 5].any(), art.summary())
        self.assertGreater(art.artifact_mask[drop].mean(), 0.5, art.summary())

    def test_recurring_dips_are_recognised_not_flagged(self):
        x, positions = _add_dips(self.clean)
        _, art = _detect(x)
        found = sum(np.min(np.abs(art.dips - p)) < 0.01 * FS for p in positions) if len(art.dips) else 0
        self.assertGreater(found, 0.7 * len(positions), art.summary())
        self.assertGreater(art.dip_consistency, 0.8)
        at_dips = np.array([art.artifact_mask[p] for p in positions])
        self.assertLess(at_dips.mean(), 0.2, art.summary())

    def test_empty_mask_leaves_the_average_unchanged(self):
        cycles = cycle_view(self.clean)
        average, used = masked_average(cycles, np.zeros(cycles.shape, dtype=bool))
        self.assertTrue(np.allclose(average, cycles.mean(axis=1)))
        self.assertTrue(np.all(used == cycles.shape[1]))

    def test_weighting_favours_quiet_cycles(self):
        cycles = cycle_view(self.clean)
        residual = np.random.default_rng(0).normal(size=cycles.shape)
        residual[:, :10] *= 10
        _, weights = weighted_average(cycles, residual)
        self.assertLess(weights[:10].mean(), 0.1 * weights[10:].mean())


if __name__ == '__main__':
    unittest.main()
