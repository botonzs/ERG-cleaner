"""Reading and writing of the mouse ERG recordings.

Named recording_io rather than io, so that it does not shadow Python's own io module.

The raw files have the structure:
    Row 1: metadata key/value pairs separated by ';'  (Samples;2048;Curves ;200;SampleDist;4.883E-04;...)
    Row 2: header (Point;Curve_1;Curve_2;...)
    Row 3+: data, closed by an 'END OF FILE' marker in the first column.

The stored 'curves' are consecutive pieces of ONE continuous recording, not repeated
responses, so they are concatenated back into a single signal.
"""

import csv
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ENCODING = 'windows-1252'
DELIMITER = ';'


@dataclass
class Recording:
    """One continuous measurement, together with the sweeps it was stored in."""

    path: str
    metadata: dict
    curves: np.ndarray          # (samples_per_sweep, n_sweeps) as stored in the file
    signal: np.ndarray          # the same data concatenated into one 1D recording
    sample_dist: float          # seconds between two samples
    header: list = field(default_factory=list)

    @property
    def name(self):
        return os.path.splitext(os.path.basename(self.path))[0]

    @property
    def fs(self):
        """Sampling frequency in Hz."""
        return 1.0 / self.sample_dist

    @property
    def duration(self):
        """Length of the recording in seconds."""
        return len(self.signal) * self.sample_dist


def _parse_metadata(path):
    """Reads the first row of the file as Key;Value;Key;Value;... pairs."""
    with open(path, 'r', encoding=ENCODING) as f:
        meta_row = next(csv.reader(f, delimiter=DELIMITER))

    metadata = {}
    for i in range(0, len(meta_row) - 1, 2):
        key = meta_row[i].strip()
        if not key:
            continue
        val = meta_row[i + 1].strip()
        try:
            val = float(val) if ('.' in val or 'E' in val or 'e' in val) else int(val)
        except ValueError:
            pass  # keep it as a string
        metadata[key] = val
    return metadata


def read_metadata(path):
    """The metadata row of a raw file, without reading the data (the app checks it first)."""
    return _parse_metadata(path)


def read_recording(path, sample_dist=None):
    """Reads one raw CSV into a Recording.

    Sweeps holding NaN are dropped, since the concatenation assumes a gapless signal.
    'sample_dist' overrides the value found in the metadata.
    """
    metadata = _parse_metadata(path)

    df = pd.read_csv(path, skiprows=1, delimiter=DELIMITER, encoding=ENCODING)
    header = list(df.columns)
    df = df[df.iloc[:, 0].astype(str).str.strip() != 'END OF FILE']

    curves = df.iloc[:, 1:].astype(float).to_numpy()
    curves = curves[:, ~np.isnan(curves).any(axis=0)]

    if sample_dist is None:
        sample_dist = metadata.get('SampleDist')
    if sample_dist is None:
        raise ValueError(f"no 'SampleDist' in the metadata of {path}, pass sample_dist explicitly")

    # order='F' walks column by column, i.e. sweep after sweep, which is the recording order
    signal = curves.flatten(order='F')

    return Recording(path=path, metadata=metadata, curves=curves, signal=signal,
                     sample_dist=float(sample_dist), header=header)


def save_cycles(path, cycles, info=None, sample_dist=None):
    """Writes the extracted cycles as columns, plus a JSON sidecar holding the settings.

    The metadata row describes what is actually in THIS file (cycle count and length),
    not what was in the source recording, so the output can be read back on its own.
    """
    cycles = np.asarray(cycles, dtype=float)
    n_points, n_cycles = cycles.shape
    info = dict(info or {})

    metadata = {'Samples': n_points, 'Cycles': n_cycles}
    if sample_dist is not None:
        metadata['SampleDist'] = f'{sample_dist:.3E}'
    for key in ('Source', 'Period', 'Offset', 'Frequency'):
        if key in info:
            metadata[key] = info[key]

    with open(path, 'w', newline='', encoding=ENCODING) as f:
        writer = csv.writer(f, delimiter=DELIMITER)

        meta_row = []
        for key, value in metadata.items():
            meta_row.extend([str(key), str(value)])
        writer.writerow(meta_row)

        writer.writerow(['Point'] + [f'Cycle_{i + 1}' for i in range(n_cycles)])
        for i in range(n_points):
            # same scientific notation as the source files, rather than 17 digit floats
            writer.writerow([i + 1] + [f'{x:.4E}' for x in cycles[i, :]])
        writer.writerow(['END OF FILE'])

    sidecar = os.path.splitext(path)[0] + '.json'
    with open(sidecar, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    return path, sidecar


def save_average(path, average, sample_dist=None, info=None):
    """Writes a single averaged cycle as a two column CSV (time in seconds, value)."""
    average = np.asarray(average, dtype=float)
    info = dict(info or {})

    with open(path, 'w', newline='', encoding=ENCODING) as f:
        writer = csv.writer(f, delimiter=DELIMITER)
        meta_row = []
        for key, value in {'Samples': len(average), **info}.items():
            meta_row.extend([str(key), str(value)])
        writer.writerow(meta_row)

        writer.writerow(['Time', 'Average'])
        for i, value in enumerate(average):
            t = i * sample_dist if sample_dist else i
            writer.writerow([f'{t:.6E}', f'{value:.4E}'])
        writer.writerow(['END OF FILE'])
    return path
