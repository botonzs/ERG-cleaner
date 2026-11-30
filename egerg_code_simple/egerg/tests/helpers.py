"""Shared synthetic signals for the tests, so each test file does not invent its own."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FS = 2048.0  # same sampling rate as the real mouse recordings


def response_shape(phase):
    """A rough flicker response: a sharp negative trough followed by a slower positive lobe.

    'phase' runs from 0 to 1 over one cycle.
    """
    return (-np.exp(-((phase - 0.15) ** 2) / 0.004)
            + 0.8 * np.exp(-((phase - 0.35) ** 2) / 0.02))


def synthetic_recording(period=512.0, n_cycles=200, snr=5.0, seed=0, repeats_per_cycle=1):
    """A continuous recording whose true period is known.

    'repeats_per_cycle' > 1 puts that many copies of the response inside one 'period', a case
    in which a period estimator can settle on a multiple of the real period.
    """
    rng = np.random.default_rng(seed)
    n = int(round(period * n_cycles))
    phase = (np.arange(n) / period) % 1.0
    clean = response_shape((phase * repeats_per_cycle) % 1.0)
    clean = clean / np.abs(clean).max()
    return clean + rng.normal(0.0, 1.0 / snr, n)


def drifting_recording(period=512.0, n_cycles=200, snr=5.0, drift=0.8, swings=2.0, seed=0):
    """A recording whose stimulus phase wanders slowly, like the real 'high' files.

    'drift' is the size of the wander in radians of cycle phase; 'swings' how many slow swings
    happen over the whole recording. The period itself stays constant, so a fixed-period cut is
    correct and only the phase moves.
    """
    rng = np.random.default_rng(seed)
    n = int(round(period * n_cycles))
    t = np.arange(n)
    wander = drift * np.sin(2 * np.pi * swings * t / n)
    phase = (t / period + wander / (2 * np.pi)) % 1.0
    clean = response_shape(phase)
    clean = clean / np.abs(clean).max()
    return clean + rng.normal(0.0, 1.0 / snr, n)


def synthetic_cycles(n_cycles=200, length=512, seed=0):
    """Clean cycles of one shape, with a little amplitude and sample noise."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length, endpoint=False)
    shape = response_shape(t)
    return (shape[:, None] * (1 + 0.05 * rng.normal(size=n_cycles))
            + 0.05 * rng.normal(size=(length, n_cycles)))


def two_state_cycles(n_cycles=300, length=512, snr=3.0, gap=np.pi, runs=6, seed=0):
    """Cycles whose response sits in one phase state for a run, then jumps to another.

    'gap' is the phase difference between the states, so the default pi makes the two states
    opposite, which is what the real recordings do. Averaging every cycle together then cancels
    most of the response, exactly as it does on the real data.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length, endpoint=False)
    run_length = max(n_cycles // runs, 1)
    states = (np.arange(n_cycles) // run_length) % 2

    cycles = np.zeros((length, n_cycles))
    for i in range(n_cycles):
        shift = gap if states[i] else 0.0
        shape = response_shape((t + shift / (2 * np.pi)) % 1.0)
        cycles[:, i] = shape / np.abs(shape).max() + rng.normal(0, 1.0 / snr, length)
    return cycles, states


def plant_artifacts(cycles, seed=1):
    """Damages 20 cycles in four different ways. Returns (cycles, truth mask, groups)."""
    rng = np.random.default_rng(seed)
    cycles = cycles.copy()
    length = cycles.shape[0]
    groups = {
        'too_big': list(range(0, 5)),
        'flat': list(range(5, 10)),
        'step': list(range(10, 15)),
        'shifted': list(range(15, 20)),
    }
    cycles[:, groups['too_big']] *= 6.0
    cycles[:, groups['flat']] = 0.02 * rng.normal(size=(length, 5))
    for i in groups['step']:
        cycles[length // 2:, i] += 3.0
    cycles[:, groups['shifted']] = np.roll(cycles[:, groups['shifted']], length // 3, axis=0)

    truth = np.zeros(cycles.shape[1], dtype=bool)
    truth[:20] = True
    return cycles, truth, groups
