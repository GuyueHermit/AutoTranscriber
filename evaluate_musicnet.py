"""Evaluate real solo performances against time-aligned MusicNet note labels.

The engine reads audio only. Labels are used exclusively in the scorer.
Download is opt-in and limited to fourteen public-domain piano performances.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import soundfile as sf

import benchmark as bench
from piano import __version__, transcribe


# MusicNet id -> (piece, reported approximate duration in s).
PIECES = {
    2310: ("BWV860 Prelude", 55), 2238: ("BWV868 Prelude", 60),
    2207: ("BWV855 Fugue", 89), 2234: ("BWV856 Prelude", 64),
    2305: ("BWV859 Prelude", 65), 2247: ("BWV854 Fugue", 81),
    2303: ("BWV850 Prelude", 92),
    1759: ("D958 III", 194), 1755: ("D784 II", 229), 1768: ("D664 II", 290),
    2196: ("BWV848 Prelude", 75), 2228: ("BWV851 Prelude", 98),
    1756: ("D784 III", 371), 1758: ("D958 II", 468),
}
SPLITS = {"dev": (2310, 2238, 2207), "test": (2234, 2305, 2247, 2303),
          "external": (1759, 1755, 1768), "final": (2196, 2228, 1756, 1758)}
SOURCE = ("https://huggingface.co/datasets/J1mmymm/MIMuT_Data_v2/resolve/main/"
          "data/musicnet_em/musicnet_yourmt3_16k/")


def acquire(folder, key):
    if key not in PIECES:
        raise ValueError('Unknown performance')
    group = 'test' if key in (2303, 1759) else 'train'
    for section, ext in [('labels', 'csv'), ('data', 'wav')]:
        dest = folder / f'{key}.{ext}'
        if dest.exists():
            continue
        url = SOURCE + f'{group}_{section}/{dest.name}'
        for attempt in range(3):
            try:
                with urlopen(url, timeout=35) as response:
                    payload = response.read(32_000_001)
                if len(payload) > 32_000_000 or not payload.startswith(
                        b'RIFF' if ext == 'wav' else b'start_time'):
                    raise ValueError(f'Unexpected payload for {dest.name}')
                with dest.open('xb') as out:
                    out.write(payload)
                break
            except OSError as exc:
                print('Retry', dest.name, type(exc).__name__, getattr(exc, 'code', ''), flush=True)
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def reference(path, duration):
    """Original MusicNet label times count 44.1 kHz samples even on resampled audio."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(int(r['instrument']) != 1 for r in rows):
        raise ValueError('Expected nonempty solo piano labels')
    notes = [dict(pitch=int(r['note']), start=int(r['start_time']) / 44100,
                  end=int(r['end_time']) / 44100) for r in rows]
    last = max(n['end'] for n in notes)
    if not duration-12 < last < duration+1:
        raise ValueError(f'Label/audio mismatch: {last:.3f} vs {duration:.3f}')
    return notes


def measure(audio, labels):
    start = time.perf_counter()
    result = transcribe(audio)
    elapsed = time.perf_counter() - start
    notes = result['notes']
    stats = bench.score(labels, notes)
    stats['seconds'] = round(elapsed, 3)
    ref, est = bench._events(labels), bench._events(notes)
    matched = bench._matches(ref, est)
    pairs = list(matched.items())
    stats['onset_bias_ms'] = round(float(np.median([
        (est[j][0]-ref[i][0])*1000 for i, j in pairs])), 2) if pairs else None
    stats['offset_bias_ms'] = round(float(np.median([
        (est[j][2]-ref[i][2])*1000 for i, j in pairs])), 2) if pairs else None
    stats['registers'] = {}
    for tag, lo, hi in [('bass', 21, 48), ('middle', 48, 72), ('treble', 72, 109)]:
        tp = sum(lo <= ref[i][1] < hi for i in matched)
        nr = sum(lo <= p < hi for _, p, _ in ref)
        ne = sum(lo <= p < hi for _, p, _ in est)
        stats['registers'][tag] = [tp, ne-tp, nr-tp]
    stats['cents'] = round(result['tuning_cents'], 2)
    stats['pedal_intervals'] = len(result['pedals'])
    return stats


def run(folder, split='all', download=False):
    keys = tuple(k for keys in SPLITS.values() for k in keys) if split == 'all' else SPLITS[split]
    if download:
        folder.mkdir(exist_ok=True, parents=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda k: acquire(folder, k), keys))
    report = {'version': __version__, 'files': [], 'summary': {}}
    for key in keys:
        audio = folder / f'{key}.wav'
        csv_path = folder / f'{key}.csv'
        info = sf.info(audio)
        if abs(info.duration - PIECES[key][1]) > 5:
            raise ValueError(f'Wrong recording or sample rate: {key}, {info.duration:.2f}s')
        labels = reference(csv_path, info.duration)
        row = dict(id=key, split=next(s for s in SPLITS if key in SPLITS[s]),
                   title=PIECES[key][0], duration=round(info.duration, 3),
                   samplerate=info.samplerate, reference_notes=len(labels),
                   audio_sha256=sha256(audio.read_bytes()).hexdigest(),
                   labels_sha256=sha256(csv_path.read_bytes()).hexdigest(),
                   result=measure(audio, labels))
        report['files'].append(row)
        print('PIECE', json.dumps(row), flush=True)
    for name in SPLITS:
        rows = [r['result'] for r in report['files'] if r['split'] == name]
        if rows:
            report['summary'][name] = bench._aggregate(rows)
            print('SUMMARY', name, json.dumps(report['summary'][name]), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--split', choices=[*SPLITS, 'all'], default='all')
    parser.add_argument('--download', action='store_true', help='Download only the selected WAV/CSV pairs')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    report = run(args.folder, args.split, args.download)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf8')
