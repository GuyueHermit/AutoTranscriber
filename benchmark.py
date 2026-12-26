"""Offline piano transcription evaluation on same-stem audio/MIDI pairs.

    python benchmark.py ./pairs --seconds 30 --legacy-root ../v1 --json results.json

MIDI note ends are key releases, without pedal extension. All non-drum tracks
are included. Times are seconds, pitches are integer MIDI numbers. Scores are
micro-averaged over successful files per mode. Failures produce a nonzero exit.
"""

import argparse
from bisect import bisect_left, bisect_right
from contextlib import ExitStack
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pretty_midi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import soundfile as sf


ONSET = 0.050
OFFSET_MIN = 0.050
OFFSET_RATIO = 0.20
FRAME_HZ = 100
REPEAT_WINDOW = 0.5
EPS = 1e-9  # Include exact tolerance boundaries despite floating-point rounding.
METRICS = ("onset", "onset_offset", "frame")
LEGACY = ("v1-piano", "v1-default", "v1-perceptual")


def _events(notes):
    events = []
    for note in notes:
        start, end = float(note["start"]), float(note["end"])
        pitch = int(note["pitch"])
        if not (0 <= start < end < math.inf and pitch == note["pitch"] and 0 <= pitch <= 127):
            raise ValueError(f"Invalid note: {note!r}")
        events.append((start, pitch, end))
    return sorted(events)


def _matches(ref, est, *, offsets=False, pitch_distance=0):
    """Maximum one-to-one matching. Recompute for offsets to allow reassignment."""
    starts = [s for s, _, _ in est]
    rows, cols = [], []
    for i, (start, pitch, end) in enumerate(ref):
        lo = bisect_left(starts, start - ONSET - EPS)
        hi = bisect_right(starts, start + ONSET + EPS)
        tolerance = max(OFFSET_MIN, OFFSET_RATIO * (end - start))
        for j in range(lo, hi):
            if abs(est[j][1] - pitch) != pitch_distance:
                continue
            if offsets and abs(est[j][2] - end) > tolerance + EPS:
                continue
            rows.append(i)
            cols.append(j)
    if not rows:
        return {}
    graph = csr_matrix(([1] * len(rows), (rows, cols)), shape=(len(ref), len(est)))
    assignment = maximum_bipartite_matching(graph, perm_type="column")
    return {i: int(j) for i, j in enumerate(assignment) if j >= 0}


def _frames(events):
    """Count distinct active (pitch, time) cells on a 10 ms grid, start <= t < end."""
    until = {}
    count = 0
    for start, pitch, end in events:
        first = math.ceil(start * FRAME_HZ - EPS)
        stop = math.ceil(end * FRAME_HZ - EPS)
        previous = until.get(pitch, 0)
        count += max(0, stop - max(first, previous))
        until[pitch] = max(previous, stop)
    return count


def _metric(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))


def score(reference, estimated):
    """Score lists of pitch/start/end dicts. Undefined rates are zero."""
    ref, est = _events(reference), _events(estimated)
    matched = _matches(ref, est)
    matched_est = set(matched.values())
    missed = [n for i, n in enumerate(ref) if i not in matched]
    extra = [n for j, n in enumerate(est) if j not in matched_est]
    # Count only otherwise-unmatched onset pairs as octave substitutions.
    octaves = _matches(missed, extra, pitch_distance=12)
    previous = {}
    repeats = []
    for i, (start, pitch, _) in enumerate(ref):
        if 0 < start - previous.get(pitch, -math.inf) <= REPEAT_WINDOW + EPS:
            repeats.append(i)
        previous[pitch] = start

    both = len(_matches(ref, est, offsets=True))
    ref_frames, est_frames = _frames(ref), _frames(est)
    # Intersection by inclusion-exclusion avoids allocating a dense piano roll.
    common = ref_frames + est_frames - _frames(sorted(ref + est))
    return {
        "onset": _metric(len(matched), len(extra), len(missed)),
        "onset_offset": _metric(both, len(est) - both, len(ref) - both),
        "frame": _metric(common, est_frames - common, ref_frames - common),
        "diagnostics": {
            "repeated_notes": len(repeats),
            "missed_repeats": sum(i not in matched for i in repeats),
            "octave_substitutions": len(octaves),
        },
    }


def _aggregate(rows):
    totals = {"files": len(rows), "seconds": sum(r["seconds"] for r in rows)}
    for name in METRICS:
        totals[name] = _metric(*(sum(r[name][k] for r in rows) for k in ("tp", "fp", "fn")))
    totals["diagnostics"] = {
        key: sum(r["diagnostics"][key] for r in rows)
        for key in (rows[0]["diagnostics"] if rows else ())
    }
    return totals


def _pairs(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    midi = {p.with_suffix(""): p for p in files if p.suffix.lower() in (".mid", ".midi")}
    for audio in files:
        if audio.suffix.lower() in (".wav", ".flac"):
            reference = midi.get(audio.with_suffix(""))
            if reference is None:
                print(f"Skipping unpaired audio: {audio}", file=sys.stderr)
            else:
                yield audio, reference


def _reference(path):
    data = pretty_midi.PrettyMIDI(str(path))
    return [dict(pitch=n.pitch, start=n.start, end=n.end)
            for track in data.instruments if not track.is_drum for n in track.notes]


def _clip(notes, duration):
    if duration is None:
        return notes
    return [dict(n, end=min(n["end"], duration)) for n in notes if n["start"] < duration]


def _audio(path, seconds, scratch):
    if seconds is None:
        return path, None
    with sf.SoundFile(str(path)) as f:
        samples = f.read(min(len(f), round(seconds * f.samplerate)), dtype="float32")
        if not len(samples):
            raise ValueError("Empty audio crop")
        crop = Path(scratch) / "crop.wav"
        sf.write(str(crop), samples, f.samplerate, subtype="FLOAT")
        return crop, len(samples) / f.samplerate


# One process for the old checkout. Isolate its module imports and dependencies,
# keep its default CLI parameters, and call only its three direct DSP paths.
_WORKER = """
import json, sys, time
out, sys.stdout = sys.stdout, sys.stderr
import main
for line in sys.stdin:
    mode, path = json.loads(line)
    try:
        sys.argv = ['main.py', '-i', path]
        if mode != 'v1-default':
            sys.argv.append('--' + mode[3:])
        args = main.parse_args()
        start = time.perf_counter()
        if args.perceptual:
            notes = main.transcribe_file_perceptual(path, args)
        else:
            notes = main.transcribe_file(path, args, piano_mode=args.piano)
        elapsed = time.perf_counter() - start
        result = dict(seconds=elapsed, notes=[dict(pitch=int(n['pitch']),
                      start=float(n['start']), end=float(n['end'])) for n in notes])
    except Exception as exc:
        result = dict(error=f'{type(exc).__name__}: {exc}')
    print(json.dumps(result), file=out, flush=True)
"""


def _transcribe(mode, audio, worker):
    if mode in ("v2", "v2-static"):
        from piano import transcribe
        start = time.perf_counter()
        options = {"convolution": False} if mode == "v2-static" else {}
        notes = transcribe(str(audio), **options)["notes"]
        return notes, time.perf_counter() - start
    print(json.dumps([mode, str(audio)]), file=worker.stdin, flush=True)
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("Legacy worker stopped. Check its dependencies and stderr.")
    result = json.loads(line)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["notes"], result["seconds"]


def evaluate(root, seconds=None, legacy_root=None, legacy_python=sys.executable, ablate=False):
    root = Path(root).resolve()
    pairs = list(_pairs(root))
    if not pairs:
        raise ValueError(f"No paired WAV/FLAC and MIDI files in {root}")
    modes = ("v2",) + (("v2-static",) if ablate else ()) + (LEGACY if legacy_root else ())
    report = {
        "settings": dict(crop_seconds=seconds, onset_seconds=ONSET, offset_min_seconds=OFFSET_MIN,
                         offset_ratio=OFFSET_RATIO, frame_hz=FRAME_HZ, repeat_seconds=REPEAT_WINDOW),
        "files": [], "errors": [],
    }

    def failure(name, mode, exc):
        message = f"{type(exc).__name__}: {exc}"
        print(f"{name} [{mode}] {message}", file=sys.stderr)
        report["errors"].append(dict(file=name, mode=mode, message=message))

    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory())
        worker = None
        if legacy_root:
            worker = stack.enter_context(subprocess.Popen(
                [legacy_python, "-B", "-X", "utf8", "-c", _WORKER], cwd=legacy_root,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"))
        for audio, midi in pairs:
            name = audio.relative_to(root).as_posix()
            item = dict(audio=name, midi=midi.relative_to(root).as_posix(), results={})
            report["files"].append(item)
            try:
                path, limit = _audio(audio, seconds, scratch)
                ref = _clip(_reference(midi), limit)
                item["reference_notes"] = len(ref)
            except Exception as exc:
                failure(name, "input", exc)
                continue
            for mode in modes:
                try:
                    notes, elapsed = _transcribe(mode, path, worker)
                    result = score(ref, _clip(notes, limit))
                    result["seconds"] = elapsed
                    item["results"][mode] = result
                except Exception as exc:
                    failure(name, mode, exc)

    report["summary"] = {
        mode: _aggregate([f["results"][mode] for f in report["files"] if mode in f["results"]])
        for mode in modes
    }
    groups = sorted({Path(row["audio"]).parent.as_posix() for row in report["files"]})
    report["groups"] = {
        group: {mode: _aggregate([row["results"][mode] for row in report["files"]
                                  if Path(row["audio"]).parent.as_posix() == group
                                  and mode in row["results"]]) for mode in modes}
        for group in groups
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--seconds", type=float, help="Evaluate the first N seconds of each pair")
    parser.add_argument("--legacy-root", type=Path, help="Trusted v1 checkout with main.py")
    parser.add_argument("--legacy-python", default=sys.executable, help="Python with v1 dependencies")
    parser.add_argument("--ablate", action="store_true", help="Also run v2 with a static dictionary")
    parser.add_argument("--json", type=Path, help="Write per-file scores, errors and totals")
    args = parser.parse_args(argv)
    if args.seconds is not None and not 0 < args.seconds < math.inf:
        parser.error("--seconds must be finite and positive")
    if args.legacy_root and not (args.legacy_root / "main.py").is_file():
        parser.error("--legacy-root must contain the v1 main.py")
    try:
        report = evaluate(args.dataset, args.seconds, args.legacy_root, args.legacy_python, args.ablate)
        if args.json:
            args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("Mode           Files  Onset F1  On+Off F1  Frame F1    TP    FP    FN  Seconds")
    for mode, row in report["summary"].items():
        onset = row["onset"]
        print(f"{mode:14} {row['files']:5}  {onset['f1']:8.4f}  {row['onset_offset']['f1']:9.4f}"
              f"  {row['frame']['f1']:8.4f} {onset['tp']:5} {onset['fp']:5} {onset['fn']:5}"
              f" {row['seconds']:8.2f}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
