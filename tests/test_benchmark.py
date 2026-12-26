"""Synthetic data only. Run with python -m unittest discover -s tests."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pretty_midi
import soundfile as sf

import benchmark


def note(start=0, end=1, pitch=60):
    return dict(start=start, end=end, pitch=pitch)


class ScoreTests(unittest.TestCase):
    def test_empty_and_bad_notes(self):
        self.assertEqual(benchmark.score([], [])["onset"]["f1"], 0)
        self.assertEqual(benchmark.score([], [note()])["onset"]["fp"], 1)
        self.assertEqual(benchmark.score([note()], [])["frame"]["fn"], 100)
        for invalid in (note(end=0), note(pitch=60.5), note(end=float("nan"))):
            with self.assertRaises(ValueError):
                benchmark.score([invalid], [])

    def test_exact_pitch_and_inclusive_timing(self):
        ref = [note(1, 2), note(2, 2.1, 61)]
        edge = [note(1.05, 2.2), note(1.95, 2.15, 61)]
        self.assertEqual(benchmark.score(ref, edge)["onset_offset"]["tp"], 2)
        late = [note(1.05001, 2), note(2, 2.15001, 61)]
        result = benchmark.score(ref, late)
        self.assertEqual(result["onset"]["tp"], 1)
        self.assertEqual(result["onset_offset"]["tp"], 0)
        self.assertEqual(benchmark.score([note()], [note(pitch=61)])["onset"]["tp"], 0)

    def test_offsets_reassign_overlapping_candidates(self):
        ref = [note(0, 1), note(.04, .8)]
        # First reference accepts both, second can only accept the first estimate.
        est = [note(.01, .85), note(.02, 1.1)]
        self.assertEqual(benchmark.score(ref, est)["onset_offset"]["tp"], 2)

    def test_duplicates_are_extra_notes_but_share_frames(self):
        result = benchmark.score([note()], [note(), note()])
        self.assertEqual(result["onset"]["tp"], 1)
        self.assertEqual(result["onset"]["fp"], 1)
        self.assertAlmostEqual(result["onset"]["f1"], 2 / 3)
        self.assertEqual(result["frame"]["tp"], 100)
        self.assertEqual(result["frame"]["fp"], 0)

    def test_frame_samples_exclude_release(self):
        result = benchmark.score([note(.001, .03)], [note(.02, .04)])
        self.assertEqual(result["frame"]["tp"], 1)
        self.assertEqual(result["frame"]["f1"], .5)

    def test_repeats_and_octave_substitution(self):
        result = benchmark.score([note(.4, .7), note(0, .3), note(.95, 1)],
                                 [note(0, .3), note(.4, .7, 72), note(.4, .7, 48)])
        self.assertEqual(result["diagnostics"], {
            "repeated_notes": 1, "missed_repeats": 1, "octave_substitutions": 1})
        self.assertEqual(result["onset"]["fn"], 2)

    def test_micro_aggregation(self):
        a = benchmark.score([note()], [note()])
        b = benchmark.score([note(), note(), note()], [])
        total = benchmark._aggregate([dict(a, seconds=2), dict(b, seconds=1)])
        self.assertEqual(total["seconds"], 3)
        self.assertEqual(total["onset"]["f1"], .4)


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        nested = self.root / "nested folder"
        nested.mkdir()
        self.path = nested / "case.test.FLAC"
        sf.write(str(self.path), np.zeros((8000, 2)), 8000)
        data = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(0)
        piano.notes = [pretty_midi.Note(80, 60, 0, .75), pretty_midi.Note(80, 65, .5, .8)]
        drums = pretty_midi.Instrument(0, is_drum=True)
        drums.notes = [pretty_midi.Note(80, 64, 0, .25)]
        data.instruments.extend([piano, drums])
        data.write(str(self.path.with_suffix(".mid")))

    def test_crop_shared_with_legacy_worker_and_report(self):
        # Tiny stand-in for the v1 checkout. No v1 dependencies needed.
        (self.root / "main.py").write_text("""
import argparse
import soundfile as sf
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i')
    parser.add_argument('--piano', action='store_true')
    parser.add_argument('--perceptual', action='store_true')
    return parser.parse_args()
def transcribe_file(path, args, piano_mode):
    assert sf.info(path).frames == 4000
    return [dict(pitch=60 if piano_mode else 61, start=0, end=.5)]
def transcribe_file_perceptual(path, args):
    return []
""", encoding="utf-8")

        def transcribe(path):
            info = sf.info(path)
            self.assertEqual((info.frames, info.channels), (4000, 2))
            return {"notes": [note(end=.8), note(.5, 1, 67)]}

        output = self.root / "results.json"
        with patch.dict(sys.modules, piano=SimpleNamespace(transcribe=transcribe)), redirect_stdout(io.StringIO()):
            code = benchmark.main([str(self.root), "--legacy-root", str(self.root),
                                   "--seconds", ".5", "--json", str(output)])
        self.assertEqual(code, 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["files"][0]["reference_notes"], 1)
        summary = report["summary"]
        self.assertEqual(summary["v2"]["frame"]["f1"], 1)
        self.assertEqual(summary["v1-piano"]["onset_offset"]["tp"], 1)
        self.assertEqual(summary["v1-default"]["onset"]["fp"], 1)
        self.assertEqual(summary["v1-perceptual"]["onset"]["fp"], 0)
        self.assertEqual(summary["v1-perceptual"]["onset"]["fn"], 1)
        self.assertEqual(sf.info(str(self.path)).frames, 8000)

    def test_full_audio_and_failed_pair(self):
        def transcribe(path):
            self.assertEqual(Path(path), self.path.resolve())
            return {"notes": [note(end=.75), note(.5, .8, 65)]}

        (self.root / "bad.wav").write_bytes(b"")
        (self.root / "bad.mid").write_bytes(b"")
        output = self.root / "results.json"
        errors = io.StringIO()
        with patch.dict(sys.modules, piano=SimpleNamespace(transcribe=transcribe)), \
                redirect_stdout(io.StringIO()), redirect_stderr(errors):
            code = benchmark.main([str(self.root), "--json", str(output)])
        self.assertEqual(code, 1)
        self.assertIn("bad.wav", errors.getvalue())
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["summary"]["v2"]["files"], 1)
        self.assertEqual(report["summary"]["v2"]["onset"]["tp"], 2)
