"""Check pp benchmark crop times against a separate harmonic onset proxy.

Pitch names are available for these isolated *test sources* only. Neither
this script nor the crop detector is used in the transcription pipeline.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pretty_midi
import soundfile as sf

from prepare_stress import sample_attack


def harmonic_attack(x, rate, hz):
    """Time in seconds at sustained onset of the known key's harmonic energy."""
    size = round(.032 * rate)
    hop = round(.002 * rate)
    harmonics = np.arange(1, min(8, int(5000 / hz)) + 1)
    phase = -2j*np.pi * hz * np.arange(size)[:, None] * harmonics / rate
    kernels = np.hanning(size)[:, None] * np.exp(phase)
    kernels -= kernels.mean(axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    energy = np.linalg.norm(windows @ kernels, axis=1)
    above = energy > .10 * energy.max()
    # Eleven samples span ten 2 ms intervals.
    stable = np.lib.stride_tricks.sliding_window_view(above, 11).all(axis=1)
    starts = np.flatnonzero(stable)
    if not len(starts):
        raise ValueError('No sustained partials for this key')
    return float((starts[0]*hop + size/2) / rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tones', type=Path, required=True)
    args = parser.parse_args()
    output = csv.writer(sys.stdout, lineterminator='\n')
    output.writerow(['source', 'legacy_ms', 'crop_ms', 'harmonic_ms',
                     'legacy_error_ms', 'crop_error_ms'])
    count = 0
    for path in sorted(args.tones.glob('*.aiff')):
        name = path.stem.removeprefix('Piano.')
        if not name.startswith('pp.'):
            continue
        pitch = pretty_midi.note_name_to_number(name.split('.')[1])
        with sf.SoundFile(str(path)) as stream:
            rate = stream.samplerate
            x = stream.read(round(rate * 1.35), always_2d=True).mean(axis=1)
        old = np.argmax(abs(x) >= .05*abs(x).max()) / rate
        new = sample_attack(x, rate) / rate
        ref = harmonic_attack(x, rate, pretty_midi.note_number_to_hz(pitch))
        output.writerow([path.name, *(round(t*1000, 3) for t in (old, new, ref, old-ref, new-ref))])
        count += 1
    if not count:
        parser.error('Expected isolated pp.*.aiff samples')


if __name__ == '__main__':
    main()
