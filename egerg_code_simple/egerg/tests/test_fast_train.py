"""Tests for the third component, the fast train of sharp events.

The guards that matter: the model must find and remove a real spike train, must be refused on
noise, where a template fitted to predicted times only lines up noise with noise, and must not
leave steps where its window ends.
"""

import unittest

import numpy as np

from fast_train import (_band, check_fast_train, choose_fast_train, detect_train, event_model,
                        find_fast_train)
from rhythm import clock_component

FS = 2048.0
T = np.arange(512) / FS
RESPONSE = (-np.exp(-((T - 0.03) / 0.008) ** 2) + 1.6 * np.exp(-((T - 0.06) / 0.02) ** 2))


def spikes(n, rate=7.3, wander=0.4, jitter_s=0.002, amp=8.0, seed=1):
    """A QRS-like train: a sharp biphasic event ~10 ms wide at a slowly wandering rate, with
    beat-to-beat timing jitter and size variation. Returns (train, event times in samples)."""
    rng = np.random.default_rng(seed)
    times, t = [], 0.05 * FS
    while t < n - 0.05 * FS:
        times.append(t + rng.normal(0, jitter_s * FS))
        local = rate + wander * np.sin(2 * np.pi * t / FS / 20)
        t += FS / local
    out = np.zeros(n)
    grid = np.arange(n)
    for c in times:
        near = slice(max(int(c) - 60, 0), min(int(c) + 60, n))
        u = (grid[near] - c) / FS
        out[near] += amp * rng.uniform(0.7, 1.3) * (-np.exp(-(u / 0.002) ** 2) + 0.4 * np.exp(-((u - 0.006) / 0.003) ** 2))
    return out, np.array(times)


def recording(n_cycles=320, with_spikes=True, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = n_cycles * 512
    x = 20 * np.tile(RESPONSE, n_cycles) + rng.normal(0, noise, n)
    x += 30 * np.sin(2 * np.pi * 2.1 * np.arange(n) / FS)     # a slow second rhythm
    train, times = spikes(n) if with_spikes else (np.zeros(n), np.zeros(0))
    return x + train, train, times


def residual_of(x):
    """What the ERG and the (known) slow rhythm leave."""
    r = x - clock_component(x)
    return r - 30 * np.sin(2 * np.pi * 2.1 * np.arange(len(x)) / FS)


class TestFastTrain(unittest.TestCase):

    def test_finds_the_rate(self):
        x, _, _ = recording()
        train = find_fast_train(residual_of(x), FS)
        self.assertAlmostEqual(train.frequency, 7.3, delta=0.45)     # the rate wanders 6.9-7.7 Hz
        self.assertTrue(train.worth_applying)

    def test_removes_the_train(self):
        x, truth, _ = recording()
        r1 = residual_of(x)
        check = check_fast_train(r1, FS)
        self.assertTrue(check.worth_applying, check.reason)
        self.assertGreater(check.removed, 0.5)
        model = event_model(r1, FS, check.train)["model"]
        edge = int(2 * FS)
        sl = slice(edge, len(x) - edge)
        corr = np.corrcoef(_band(model, FS)[sl], _band(truth, FS)[sl])[0, 1]
        self.assertGreater(corr, 0.9)

    def test_refused_on_noise(self):
        x, _, _ = recording(with_spikes=False)
        check = check_fast_train(residual_of(x), FS)
        self.assertFalse(check.worth_applying, check.reason)

    def test_leaves_the_clock_average(self):
        x, _, _ = recording()
        r1 = residual_of(x)
        model = event_model(r1, FS, check_fast_train(r1, FS).train)["model"]
        before = clock_component(x)[:512]
        after = clock_component(x - model)[:512]
        self.assertLess(np.sqrt(np.mean((after - before) ** 2)), 0.05 * np.sqrt(np.mean((before - before.mean()) ** 2)))

    def test_no_step_at_window_ends(self):
        x, _, _ = recording()
        r1 = residual_of(x)
        m = event_model(r1, FS, find_fast_train(r1, FS))
        model, half = m["model"], m["half"]
        # the tapered template is zero at its ends, so the model is ~0 where windows end
        self.assertLess(abs(m["template"][0]) + abs(m["template"][-1]), 1e-9)
        jumps = np.abs(np.diff(model))
        self.assertLess(jumps.max(), 1.5 * np.abs(np.diff(m["template"])).max() * m["amplitudes"].max())


    def test_clock_part_removed_at_the_given_period(self):
        """The band's clock part is removed at the recording's period, not at 512 samples."""
        period = 410                                       # e.g. a ~5 Hz light at 2048 Hz
        u = (np.arange(period) - 60) / FS
        cycle = 8 * (-np.exp(-(u / 0.002) ** 2) + 0.4 * np.exp(-((u - 0.006) / 0.003) ** 2))
        x = np.tile(cycle, 400) + np.random.default_rng(3).normal(0, 1, 400 * period)
        self.assertFalse(detect_train(x, FS, period=period).found)
        self.assertFalse(choose_fast_train(x, FS, "auto", period=period).worth_applying)
        # at 512 samples the same clock-locked events stay in the band and pass for a train
        wrong = detect_train(x, FS)
        self.assertTrue(wrong.found)
        self.assertAlmostEqual(wrong.frequency, FS / period, delta=0.1)


if __name__ == "__main__":
    unittest.main()
