"""Sampling frequency and stimulus (light) frequency of a recording, and where each came from.

Both numbers decide how the recording is cut: one stimulus period is fs / f_stimulus samples
(2048 Hz / 4 Hz = 512 for the mouse files). They are read from the file when it holds them; what
the file does not hold has to be given by the user (the app asks); it is never guessed.

The mouse files store the sampling interval as 'SampleDist;4.883E-04', i.e. 1/2048 s rounded to four
significant digits, which reads back as 2047.92 Hz. A rate within 1e-4 (relative) of a whole number
of hertz is taken to be that whole number, and the note says so; four significant digits cannot
tell the two apart, while 2048 makes one sweep exactly one second and one stimulus cycle exactly 512
samples.
"""

import re
import unicodedata
from dataclasses import dataclass

SNAP_TOLERANCE = 1e-4

# metadata keys that hold the sampling interval (s) or the sampling rate (Hz), compared after
# lower-casing and removing accents and non-letters
_INTERVAL_KEYS = ('sampledist', 'sampleinterval', 'samplinginterval', 'dt')
_RATE_KEYS = ('samplerate', 'samplingrate', 'samplingfrequency', 'fs', 'samplefrequency')
_STIMULUS_KEYS = ('stimulus', 'stimulusfrequency', 'stimfrequency', 'flicker', 'flickerfrequency',
                  'frequency')
_HZ = re.compile(r'(\d+(?:[.,]\d+)?)\s*hz', re.IGNORECASE)


def _plain(text):
    """'Stímulus ' -> 'stimulus': lower case, no accents, letters and digits only."""
    text = unicodedata.normalize('NFKD', str(text))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]', '', text.lower())


def _number(value):
    try:
        return float(str(value).replace(',', '.'))
    except (TypeError, ValueError):
        return None


def frequency_in_text(text):
    """The first '<number> Hz' in a piece of text ('Flimmer 4Hz' -> 4.0), or None."""
    match = _HZ.search(str(text))
    return float(match.group(1).replace(',', '.')) if match else None


def snap_rate(fs):
    """A sampling rate read back from a rounded interval, put back on the whole hertz it means."""
    whole = round(fs)
    if whole > 0 and abs(fs - whole) / fs < SNAP_TOLERANCE:
        return float(whole), True
    return float(fs), False


@dataclass
class Acquisition:
    """The two numbers the cut depends on, each with a note on where it came from."""

    fs: float = None
    fs_source: str = ''
    stimulus_hz: float = None
    stimulus_source: str = ''

    @property
    def complete(self):
        return bool(self.fs) and bool(self.stimulus_hz)

    @property
    def period(self):
        """One stimulus cycle in samples."""
        return self.fs / self.stimulus_hz if self.complete else None

    def summary(self):
        fs = f'{self.fs:g} Hz' if self.fs else 'unknown'
        stim = f'{self.stimulus_hz:g} Hz' if self.stimulus_hz else 'unknown'
        text = f'sampling {fs} ({self.fs_source or "not given"}); light {stim} ({self.stimulus_source or "not given"})'
        if self.complete:
            text += f' -> one period = {self.period:g} samples'
        return text


def from_metadata(metadata, name=''):
    """Reads both numbers from a file's metadata row. Missing ones stay None.

    'name' (the file name) is used only to suggest a light frequency the user still has to
    confirm: see suggestion_from_name().
    """
    result = Acquisition()
    plain = {_plain(k): (k, v) for k, v in dict(metadata).items()}

    for key in _RATE_KEYS:
        if key in plain and _number(plain[key][1]):
            original, value = plain[key]
            result.fs, result.fs_source = _number(value), f'file: {original.strip()} = {value}'
            break
    if result.fs is None:
        for key in _INTERVAL_KEYS:
            if key in plain and _number(plain[key][1]):
                original, value = plain[key]
                raw = 1.0 / _number(value)
                result.fs, snapped = snap_rate(raw)
                result.fs_source = f'file: {original.strip()} = {value} s'
                if snapped:
                    result.fs_source += f' ({raw:.2f} Hz, taken as {result.fs:g} Hz)'
                break

    for key in _STIMULUS_KEYS:
        if key in plain:
            original, value = plain[key]
            hz = _number(value) if key != 'stimulus' else None
            hz = hz or frequency_in_text(value)
            if hz:
                result.stimulus_hz = hz
                result.stimulus_source = f'file: {original.strip()} = "{value}"'
                break
    return result


def suggestion_from_name(name):
    """A light frequency suggested by the file name ('saw4Hzlow_...' -> 4.0), or None."""
    return frequency_in_text(name)
