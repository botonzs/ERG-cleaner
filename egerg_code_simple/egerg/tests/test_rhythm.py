"""Tests for the stimulus clock and the removal of a second rhythm.

The guards that matter: removing a rhythm must not eat into the stimulus-locked response, and must
be refused where there is no second rhythm.
"""

import unittest

import numpy as np

from rhythm import (CLOCK_PERIOD, below_stimulus, choose_rhythm_pipeline, clock_component,
                    clock_cycles, find_clock, find_rhythm, remove_rhythm, split_by_frequency)

FS = 2048.0
T = np.arange(512) / FS
RESPONSE = (-np.exp(-((T - 0.03) / 0.008) ** 2) + 1.6 * np.exp(-((T - 0.06) / 0.02) ** 2)
            - 0.5 * np.exp(-((T - 0.15) / 0.05) ** 2))


def recording(rate_lo=3.3, rate_hi=3.7, rhythm_amp=3.0, n_cycles=400, noise=1.0, seed=0):
    """The 4 Hz response on a 512-sample clock, a wandering second rhythm and noise."""
    rng = np.random.default_rng(seed)
    n = n_cycles * 512
    x = np.tile(RESPONSE, n_cycles) + rng.normal(0, noise, n)
    if rhythm_amp:
        slow = np.cumsum(rng.normal(size=n // 4096 + 2))
        slow = np.interp(np.arange(n), np.linspace(0, n, len(slow)),
                         (slow - slow.min()) / (np.ptp(slow) + 1e-9))
        phase = np.cumsum((rate_lo + (rate_hi - rate_lo) * slow) / FS) % 1.0
        x += rhythm_amp * (2 * np.exp(-((phase - 0.2) / 0.006) ** 2) - 0.6 * np.sin(2 * np.pi * phase))
    return x


def error(average):
    truth = RESPONSE - RESPONSE.mean()
    return np.sqrt(np.mean((average - average.mean() - truth) ** 2) / np.mean(truth ** 2))


class TestClock(unittest.TestCase):

    def test_finds_four_cycles_per_sweep(self):
        period, scores = find_clock(recording(rhythm_amp=0.0), FS)
        self.assertEqual(period, CLOCK_PERIOD)

    def test_not_fooled_by_a_slow_component_drifting_near_half_the_clock(self):
        """A component near 2 Hz drifting against the clock makes alternate cycles differ
        (reversing between the halves); the clock must still be found at 512 samples."""
        x = recording(rhythm_amp=0.0)
        n = len(x)
        # 2.01 Hz slips one full cycle against a 2 Hz clock in 100 s: reversed between the halves
        phase = 2 * np.pi * 2.01 * np.arange(n) / FS
        x = x + 2.0 * np.sin(phase)
        period, _ = find_clock(x, FS)
        self.assertEqual(period, CLOCK_PERIOD)

    def test_clock_component_repeats_the_average(self):
        x = recording(rhythm_amp=0.0, noise=0.0, n_cycles=20)
        self.assertTrue(np.allclose(clock_component(x), x, atol=1e-9))


class TestSecondRhythm(unittest.TestCase):

    def test_removal_recovers_a_response_hidden_by_a_rhythm_near_the_clock(self):
        """A rhythm at 3.985-3.995 Hz beats less than once against the clock in 100 s, so it hardly
        cancels in the clock average; removal must fix that."""
        x = recording(3.985, 3.995)
        frequency, report = find_rhythm(x, FS)
        before = error(clock_cycles(x)[0].mean(axis=1))
        after = error(clock_cycles(remove_rhythm(x, FS, frequency)[0])[0].mean(axis=1))
        self.assertGreater(before, 0.25)
        self.assertLess(after, 0.6 * before)

    def test_removal_does_not_hurt_when_the_rhythm_is_far_from_the_clock(self):
        x = recording(3.3, 3.7)
        frequency, _ = find_rhythm(x, FS)
        before = error(clock_cycles(x)[0].mean(axis=1))
        after = error(clock_cycles(remove_rhythm(x, FS, frequency)[0])[0].mean(axis=1))
        self.assertLess(after, before + 0.02)

    def test_removal_leaves_no_steps(self):
        """A fixed-length template cut off at the next beat leaves steps wherever a beat is longer
        or shorter than the template; the phase template must not."""
        x = recording(3.3, 3.7, noise=0.05)
        frequency, _ = find_rhythm(x, FS)
        cleaned, rhythm, _, _ = remove_rhythm(x, FS, frequency)
        typical = np.median(np.abs(np.diff(x)))
        self.assertEqual(int(np.sum(np.abs(np.diff(rhythm)) > 20 * typical)), 0)

    def test_accepts_a_real_rhythm(self):
        _, report = find_rhythm(recording(3.3, 3.7), FS)
        self.assertIsNotNone(report)
        self.assertTrue(report.worth_applying, report.summary())

    def test_refuses_when_there_is_no_second_rhythm(self):
        _, report = find_rhythm(recording(rhythm_amp=0.0), FS)
        self.assertTrue(report is None or not report.worth_applying,
                        report.summary() if report else '')


def slow_recording(rate_lo=1.6, rate_hi=2.3, amp=3.0, n_cycles=400, noise=1.0, seed=0):
    """A near-sinusoidal rhythm well below the 4 Hz light frequency."""
    rng = np.random.default_rng(seed)
    n = n_cycles * 512
    slow = np.cumsum(rng.normal(size=n // 4096 + 2))
    slow = np.interp(np.arange(n), np.linspace(0, n, len(slow)), (slow - slow.min()) / (np.ptp(slow) + 1e-9))
    phase = 2 * np.pi * np.cumsum((rate_lo + (rate_hi - rate_lo) * slow) / FS)
    x = np.tile(RESPONSE, n_cycles) + rng.normal(0, noise, n) + amp * np.sin(phase)
    return x


class TestFrequencyPipeline(unittest.TestCase):

    def test_split_leaves_the_clock_average_unchanged(self):
        x = slow_recording()
        _, rest = below_stimulus(x, FS, FS / CLOCK_PERIOD)
        a, b = clock_cycles(x)[0].mean(axis=1), clock_cycles(rest)[0].mean(axis=1)
        self.assertLess(np.max(np.abs((a - a.mean()) - (b - b.mean()))), 1e-9)

    def test_split_removes_the_slow_rhythm_from_single_cycles(self):
        x = slow_recording(noise=0.1)
        parts = split_by_frequency(x, FS, 2.0)
        before = np.std(x - clock_component(x))
        after = np.std(parts['cleaned'] - parts['clock'])
        self.assertLess(after, 0.25 * before)

    def test_chooses_the_frequency_split_for_a_slow_rhythm(self):
        choice = choose_rhythm_pipeline(slow_recording(), FS)
        self.assertEqual(choice.method, 'frequency', choice.reason)
        self.assertTrue(1.5 < choice.frequency < 2.4)
        self.assertGreater(choice.slow_share, 0.5)

    def test_chooses_beat_by_beat_for_a_rhythm_near_the_light_frequency(self):
        choice = choose_rhythm_pipeline(recording(3.3, 3.7), FS)
        self.assertEqual(choice.method, 'model', choice.reason)

    def test_keeps_it_without_a_second_rhythm(self):
        choice = choose_rhythm_pipeline(recording(rhythm_amp=0.0), FS)
        self.assertEqual(choice.method, 'keep', choice.reason)


if __name__ == '__main__':
    unittest.main()
