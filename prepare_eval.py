"""Prepare paired WAV/MIDI tests using only local files.

The three example labels are manually inferred proxies. The isolated-key MIDI
starts are first crossings of 5% of peak on the channel mean. Their ends are
right-censored at the crop, not observed releases. Use onset scores for these
groups. Mixed tests use known placement and fade times of fortissimo samples.
"""

import argparse
from pathlib import Path
import random
import re
import shutil
import sys

import numpy as np
import pretty_midi
import soundfile as sf


EXAMPLES = {
    "scale_c_major": (.35, .30, [(p,) for p in (60, 62, 64, 65, 67, 69, 71, 72)]),
    "chord_progression": (.9, .8, [(60, 64, 67), (55, 59, 67), (57, 60, 64)]),
    "four_chords": (1.3, 1., [(60, 64, 67), (55, 59, 62), (57, 60, 64), (53, 57, 60)]),
}
KEY = re.compile(r"(mf|ff)\.([A-G])([b#]?)(-?\d+)\.aiff?", re.IGNORECASE)


def _midi(path, events):
    # At 120 BPM this gives one tick per 44.1 kHz sample.
    data = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=22050)
    instrument = pretty_midi.Instrument(program=0)
    for pitch, start, end in events:
        instrument.notes.append(pretty_midi.Note(80, pitch, start, end))
    data.instruments.append(instrument)
    data.write(str(path))


def _examples(source, out):
    for name, (spacing, duration, stacks) in EXAMPLES.items():
        shutil.copyfile(source / f"{name}.wav", out / f"{name}.wav")
        _midi(out / f"{name}.mid", [
            (pitch, i * spacing, i * spacing + duration)
            for i, stack in enumerate(stacks) for pitch in stack
        ])


def _isolated(source, out):
    bank = {}
    counts = {"mf": 0, "ff": 0}
    for path in sorted(source.iterdir(), key=lambda p: p.name.lower()):
        local_name = path.name.removeprefix("Piano.")
        match = KEY.fullmatch(local_name)
        if not match or not path.is_file():
            continue
        level, letter, accidental, octave = match.groups()
        level = level.lower()
        pitch = pretty_midi.note_name_to_number(letter.upper() + accidental.lower() + octave)
        with sf.SoundFile(str(path)) as audio:
            rate = audio.samplerate
            data = audio.read(round(1.35 * rate), always_2d=True)
        mono = data.mean(axis=1)
        peak = np.max(np.abs(mono), initial=0.)
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError(f"Empty, silent or non-finite key: {path}")
        onset = int(np.argmax(np.abs(mono) >= .05 * peak))
        prefix = out / level / local_name
        sf.write(str(prefix.with_suffix(".wav")), data, rate, subtype="FLOAT")
        _midi(prefix.with_suffix(".mid"), [(pitch, onset / rate, len(data) / rate)])
        counts[level] += 1
        # Keep enough attack and decay for overlapping events in the mixed tests.
        if level == "ff" and len(mono) - onset >= .35 * rate:
            if pitch in bank:
                raise ValueError(f"Multiple ff recordings for MIDI pitch {pitch}")
            bank[pitch] = (rate, mono[onset:])
    return counts, bank


def _render(out, name, bank, rate, events):
    segments = []
    labels = []
    for pitch, start, duration in events:
        first = round(start * rate)
        segment = bank[pitch][1][:round(duration * rate)].copy()
        fade = min(len(segment), round(.020 * rate))
        segment[-fade:] *= np.linspace(1., 0., fade)
        segments.append((first, segment))
        labels.append((pitch, first / rate, (first + len(segment)) / rate))
    size = max(first + len(segment) for first, segment in segments) + round(.20 * rate)
    mix = np.zeros(size)
    for first, segment in segments:
        mix[first:first + len(segment)] += segment
    peak = np.max(np.abs(mix))
    if not peak:
        raise ValueError(f"Silent mixture: {name}")
    mix *= .9 / peak
    sf.write(str(out / f"{name}.wav"), mix, rate, subtype="FLOAT")
    _midi(out / f"{name}.mid", labels)


def _mixed(out, bank, seed):
    if len(bank) < 5:
        print("Skipping mixed tests: need 5 ff keys with >=350 ms after attack", file=sys.stderr)
        return 0
    rates = {rate for rate, _ in bank.values()}
    if len(rates) != 1:
        raise ValueError("Mixed tests require one common ff sample rate")
    rate = rates.pop()
    keys = sorted(bank)
    rng = random.Random(seed)
    start = .20
    for i in range(10):
        pitches = rng.sample(keys, 3 + i % 3)
        events = [(p, start, .65) for p in pitches]
        _render(out, f"stack_{i+1:02}", bank, rate, events)
    for i in range(6):
        pitch = rng.choice(keys)
        gap = rng.uniform(.28, .48)
        events = [(pitch, start, gap - .045), (pitch, start + gap, .55)]
        _render(out, f"repeat_{i+1:02}", bank, rate, events)
    for i in range(6):
        pitches = rng.sample(keys, 4)
        spacing = rng.uniform(.08, .11)
        events = [(p, start + j * spacing, rng.uniform(.45, .70)) for j, p in enumerate(pitches)]
        _render(out, f"overlap_{i+1:02}", bank, rate, events)
    return 22


def prepare(tones, examples, out, seed=2026):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Use an empty output directory to avoid stale pairs: {out}")
    for group in ("repo", "mf", "ff", "mixed"):
        (out / group).mkdir(parents=True, exist_ok=True)
    _examples(examples, out / "repo")
    counts, bank = _isolated(tones, out)
    if not sum(counts.values()):
        raise ValueError(f"No mf/ff key files such as mf.C4.aiff in {tones}")
    return dict(repo=len(EXAMPLES), **counts, mixed=_mixed(out / "mixed", bank, seed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tones", type=Path, required=True, help="Local mf.C4.aiff, ff.Db4.aiff, etc.")
    parser.add_argument("--examples", type=Path, required=True, help="Directory of repository WAV examples")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    try:
        counts = prepare(args.tones, args.examples, args.out, args.seed)
    except (OSError, ValueError, sf.LibsndfileError) as exc:
        parser.error(str(exc))
    print(f"seed={args.seed} " + " ".join(f"{k}={v}" for k, v in counts.items()))
    print("Repository labels are proxies. Isolated mf/ff ends are crop boundaries, not releases.")


if __name__ == "__main__":
    main()
