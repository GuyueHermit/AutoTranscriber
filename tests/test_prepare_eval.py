"""Exercise the local evaluation builder with non-musical step signals."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pretty_midi
import soundfile as sf

import prepare_eval


def _notes(wav):
    midi = pretty_midi.PrettyMIDI(str(wav.with_suffix(".mid")))
    return sorted(midi.instruments[0].notes, key=lambda n: n.start)


class PrepareEvalTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.out = self.root / "out"
        for name in prepare_eval.EXAMPLES:
            sf.write(str(self.root / f"{name}.wav"), np.zeros(44100), 8000)
        # An earlier antiphase transient vanishes when the channels are averaged.
        x = np.zeros((61740, 2))
        x[100] = (.5, -.5)
        x[4410:] = (.25, .125)
        for key in ("mf.Db4", "ff.C3", "ff.C4", "ff.E4", "ff.F4", "ff.G5"):
            sf.write(str(self.root / f"{key}.aiff"), x, 44100)
        counts = prepare_eval.prepare(self.root, self.root, self.out)
        self.assertEqual(counts, dict(repo=3, mf=1, ff=5, mixed=22))

    def test_isolated_notes_and_repository_labels(self):
        wav = self.out / "mf/mf.Db4.wav"
        data, rate = sf.read(str(wav))
        source, _ = sf.read(str(self.root / "mf.Db4.aiff"))
        np.testing.assert_array_equal(data, source[:round(1.35 * rate)])
        note, = _notes(wav)
        self.assertEqual(note.pitch, 61)
        self.assertAlmostEqual(note.start, .1)
        self.assertAlmostEqual(note.end, 1.35)
        scale = _notes(self.out / "repo/scale_c_major.wav")
        self.assertEqual([n.pitch for n in scale], [60, 62, 64, 65, 67, 69, 71, 72])
        self.assertAlmostEqual(scale[-1].end, 2.75)

    def test_known_event_times_and_reproducibility(self):
        other = self.root / "second"
        prepare_eval.prepare(self.root, self.root, other)
        for wav in (self.out / "mixed").glob("*.wav"):
            notes = _notes(wav)
            second = other / "mixed" / wav.name
            self.assertEqual(wav.with_suffix(".mid").read_bytes(), second.with_suffix(".mid").read_bytes())
            wave, rate = sf.read(str(wav))
            np.testing.assert_array_equal(wave, sf.read(str(second))[0])
            self.assertLess(np.max(np.abs(wave)), 1)
            self.assertEqual(np.flatnonzero(wave)[0], round(notes[0].start * rate))
            self.assertEqual(np.flatnonzero(wave)[-1], round(max(n.end for n in notes) * rate) - 2)
            if wav.name.startswith("stack"):
                self.assertIn(len(notes), (3, 4, 5))
                self.assertEqual(len({n.start for n in notes}), 1)
            elif wav.name.startswith("repeat"):
                a, b = notes
                self.assertEqual(a.pitch, b.pitch)
                self.assertLess(a.end, b.start)
            else:
                self.assertEqual(len({n.start for n in notes}), 4)
                self.assertLess(notes[-1].start, min(n.end for n in notes))
