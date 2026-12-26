"""Build a separate >30 s stress test with randomly timed isolated pp attacks."""
import argparse
from pathlib import Path
import random

import numpy as np
import pretty_midi
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from prepare_eval import _render


def sample_attack(x, rate):
    """Detect sustained AC energy, avoiding DC and sporadic pre-roll clicks."""
    w = max(2, round(.004*rate))
    if len(x) < max(16, 4*w) or not np.isfinite(x).all() or np.ptp(x) < 1.e-10:
        raise ValueError('Expected a nonconstant, finite isolated piano tone')
    filtered = sosfiltfilt(butter(2, 23, 'highpass', fs=rate, output='sos'), x)
    blocks = filtered[:len(x)//w*w].reshape(-1, w)
    rms = uniform_filter1d(np.sqrt(np.mean(blocks*blocks, axis=1)), 3)
    level = max(.14*rms.max(), min(4*np.percentile(rms, 8), .22*rms.max()))
    # Test four consecutive 4 ms bins, without reflecting the final bin.
    starts = np.flatnonzero(minimum_filter1d(rms, 4, origin=-2, mode='constant') > level)
    if not len(starts):
        raise ValueError('No stable attack')
    return int(starts[0]*w)


def prepare(source, out, seed=20261226, legacy_crops=False):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError('Use an empty output folder')
    bank = {}
    for name in sorted(source.glob('*.aiff')):
        stem = name.stem.removeprefix('Piano.')
        if not stem.startswith('pp.'):
            continue
        with sf.SoundFile(str(name)) as stream:
            rate = stream.samplerate
            y = stream.read(round(rate * 1.35), always_2d=True).mean(axis=1)
        key = pretty_midi.note_name_to_number(stem.split('.')[1])
        if not np.any(y):
            continue
        legacy = int(np.argmax(abs(y) >= .05 * abs(y).max()))
        onset = legacy if legacy_crops else sample_attack(y, rate)
        y = y[onset:]
        if len(y) >= .38 * rate:
            bank[key] = (rate, y)
    if len(bank) < 8 or len({r for r, y in bank.values()}) != 1:
        raise ValueError('Provide at least 8 valid pp samples with equal sample rates')
    rng = random.Random(seed)
    events = []
    last = {}
    t = .38
    for _ in range(96):
        available = [k for k in sorted(bank) if last.get(k, 0) < t]
        count = min(len(available), rng.choice([1, 1, 2, 3]))
        for pitch in rng.sample(available, count):
            onset = t + rng.uniform(0, .022)
            length = rng.uniform(.16, .66)
            events.append((pitch, onset, length))
            last[pitch] = onset + length + .075
        t += rng.uniform(.19, .47)
    _render(out, 'pp_random', bank, next(iter(bank.values()))[0], events)
    print(f'{len(bank)} sources, {len(events)} isolated or overlapping random key events')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tones', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261226)
    parser.add_argument('--legacy-crops', action='store_true',
                        help='Reproduce 2.0 crops including false pre-roll triggers')
    args = parser.parse_args()
    prepare(args.tones, args.out, args.seed, args.legacy_crops)
