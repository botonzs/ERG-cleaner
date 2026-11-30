"""Sampling and light frequency from a file's metadata."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from acquisition import from_metadata, frequency_in_text, snap_rate, suggestion_from_name


class AcquisitionTests(unittest.TestCase):
    def test_mouse_header(self):
        """The mouse files: 1/2048 s stored rounded, and the stimulus as text."""
        a = from_metadata({'Samples': 2048, 'Curves ': 80, 'SampleDist': 4.883e-4,
                           'Stímulus': 'Flimmer 4Hz'})
        self.assertTrue(a.complete)
        self.assertEqual(a.fs, 2048.0)
        self.assertEqual(a.stimulus_hz, 4.0)
        self.assertEqual(a.period, 512.0)
        self.assertIn('taken as 2048', a.fs_source)

    def test_a_rate_that_is_not_a_rounded_whole_number_is_kept(self):
        self.assertEqual(snap_rate(1000.0), (1000.0, True))
        self.assertEqual(snap_rate(1 / 4.883e-4), (2048.0, True))   # the mouse files
        self.assertEqual(snap_rate(1030.5), (1030.5, False))         # half a hertz off: kept

    def test_rate_given_directly(self):
        a = from_metadata({'SamplingRate': '1000', 'Stimulus frequency': '8.5'})
        self.assertEqual((a.fs, a.stimulus_hz), (1000.0, 8.5))

    def test_missing_values_stay_unknown(self):
        """Nothing is guessed: what the file does not hold is left for the user to give."""
        a = from_metadata({'SampleDist': 4.883e-4, 'Note': 'none'}, name='saw4Hzlow_s1')
        self.assertFalse(a.complete)
        self.assertIsNone(a.stimulus_hz)
        self.assertEqual(a.fs, 2048.0)
        self.assertIsNone(from_metadata({}).fs)

    def test_text_and_name(self):
        self.assertEqual(frequency_in_text('Flimmer 4Hz'), 4.0)
        self.assertEqual(frequency_in_text('flicker 12,5 Hz'), 12.5)
        self.assertIsNone(frequency_in_text('Flimmer'))
        self.assertEqual(suggestion_from_name('saw4Hzhigh_s1_c1_5cv710'), 4.0)


if __name__ == '__main__':
    unittest.main()
