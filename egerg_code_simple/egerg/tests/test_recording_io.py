"""Tests for reading the raw files and writing the results.

These build their own miniature recording, so they pass without the data folder being present.
"""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from recording_io import read_recording, save_average, save_cycles

RAW_HEADER = 'Samples;{n};Curves ;{k};SampleDist;4.883E-04;Stímulus;Flimmer 4Hz'


def write_raw(path, curves, sample_dist='4.883E-04'):
    """Writes a file in the same shape as the real exports, including the END OF FILE line."""
    n, k = curves.shape
    with open(path, 'w', encoding='windows-1252', newline='') as f:
        f.write(RAW_HEADER.format(n=n, k=k) + '\n')
        f.write(';'.join(['Point'] + [f'Curve_{i + 1}' for i in range(k)]) + '\n')
        for i in range(n):
            f.write(';'.join([str(i + 1)] + [f'{v:.4E}' for v in curves[i, :]]) + '\n')
        f.write('END OF FILE\n')


class TestReading(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        self.curves = rng.normal(0, 1e-5, size=(64, 5))
        self.path = os.path.join(self.tmp, 'mini.csv')
        write_raw(self.path, self.curves)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reads_metadata_and_shape(self):
        rec = read_recording(self.path)
        self.assertEqual(rec.metadata['Samples'], 64)
        self.assertEqual(rec.metadata['Curves'], 5)
        self.assertAlmostEqual(rec.sample_dist, 4.883e-04)
        self.assertAlmostEqual(rec.fs, 1 / 4.883e-04, places=3)
        self.assertEqual(rec.curves.shape, (64, 5))
        self.assertEqual(rec.name, 'mini')

    def test_end_of_file_marker_is_dropped(self):
        self.assertEqual(read_recording(self.path).curves.shape[0], 64)

    def test_sweeps_are_concatenated_in_recording_order(self):
        """Sweep 2 must follow sweep 1, i.e. column after column."""
        rec = read_recording(self.path)
        self.assertEqual(len(rec.signal), 64 * 5)
        self.assertTrue(np.allclose(rec.signal[:64], self.curves[:, 0], rtol=1e-3))
        self.assertTrue(np.allclose(rec.signal[64:128], self.curves[:, 1], rtol=1e-3))

    def test_columns_holding_nan_are_dropped(self):
        curves = self.curves.copy()
        curves[3, 2] = np.nan
        path = os.path.join(self.tmp, 'with_nan.csv')
        with open(path, 'w', encoding='windows-1252', newline='') as f:
            f.write(RAW_HEADER.format(n=64, k=5) + '\n')
            f.write(';'.join(['Point'] + [f'Curve_{i + 1}' for i in range(5)]) + '\n')
            for i in range(64):
                values = ['' if np.isnan(v) else f'{v:.4E}' for v in curves[i, :]]
                f.write(';'.join([str(i + 1)] + values) + '\n')
            f.write('END OF FILE\n')
        self.assertEqual(read_recording(path).curves.shape, (64, 4))

    def test_missing_sample_dist_is_reported(self):
        path = os.path.join(self.tmp, 'no_dist.csv')
        with open(path, 'w', encoding='windows-1252', newline='') as f:
            f.write('Samples;4;Curves ;1\n')
            f.write('Point;Curve_1\n')
            for i in range(4):
                f.write(f'{i + 1};1.0E-05\n')
            f.write('END OF FILE\n')
        with self.assertRaises(ValueError):
            read_recording(path)
        self.assertEqual(read_recording(path, sample_dist=1e-3).curves.shape, (4, 1))


class TestWriting(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        self.cycles = rng.normal(0, 1e-5, size=(128, 7))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cycles_round_trip(self):
        path = os.path.join(self.tmp, 'out_cycles.csv')
        info = {'Source': 'unit test', 'Period': 512.25, 'Offset': 1.5,
                'RejectedCycles': [2, 5], 'Method': 'robust_z'}
        written, sidecar = save_cycles(path, self.cycles, info=info, sample_dist=4.883e-04)

        back = read_recording(written)
        self.assertEqual(back.curves.shape, self.cycles.shape)
        self.assertTrue(np.allclose(back.curves, self.cycles, rtol=1e-3))
        self.assertEqual(back.metadata['Cycles'], 7)
        self.assertEqual(back.metadata['Samples'], 128)

        with open(sidecar, encoding='utf-8') as f:
            saved = json.load(f)
        self.assertEqual(saved['RejectedCycles'], [2, 5])
        self.assertEqual(saved['Method'], 'robust_z')

    def test_header_matches_the_number_of_cycles(self):
        """The written header describes the written data, not the source file."""
        path = os.path.join(self.tmp, 'header.csv')
        save_cycles(path, self.cycles, info={}, sample_dist=4.883e-04)
        with open(path, encoding='windows-1252') as f:
            f.readline()
            header = f.readline().strip().split(';')
        self.assertEqual(header[0], 'Point')
        self.assertEqual(len(header), self.cycles.shape[1] + 1)
        self.assertEqual(header[-1], f'Cycle_{self.cycles.shape[1]}')

    def test_average_is_written_with_a_time_axis(self):
        path = os.path.join(self.tmp, 'avg.csv')
        average = self.cycles.mean(axis=1)
        save_average(path, average, sample_dist=4.883e-04, info={'Source': 'unit test'})
        with open(path, encoding='windows-1252') as f:
            lines = f.read().strip().splitlines()
        self.assertTrue(lines[0].startswith('Samples;128'))
        self.assertEqual(lines[1], 'Time;Average')
        self.assertEqual(len(lines), 2 + len(average) + 1)  # metadata, header, data, END OF FILE
        first_time, first_value = lines[2].split(';')
        self.assertAlmostEqual(float(first_time), 0.0)
        self.assertAlmostEqual(float(first_value), average[0], delta=abs(average[0]) * 1e-3)


if __name__ == '__main__':
    unittest.main()
