"""Black-box numerical checks using non-musical signals and isolated keys."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pretty_midi
import soundfile as sf

import main
from piano import transcribe
from piano.acoustics import RATE, _tail, templates
from piano.events import infer_pedal


def strike(pitch, length=.55):
    t = np.arange(round(length*RATE)) / RATE
    f = 440 * 2**((pitch-69)/12)
    return .2 * np.exp(-2*t) * sum(np.sin(h*2*np.pi*f*t) / h
                                     for h in range(1,5) if h*f < RATE/2)


def decode(y, **options):
    f = io.BytesIO()
    sf.write(f, y, RATE, format='WAV', subtype='FLOAT')
    f.seek(0)
    return transcribe(f, **options)


class TestAcoustics(unittest.TestCase):
    def test_adjoint_and_template_shapes(self):
        for w in templates(0):
            self.assertEqual(w.shape[1], 88)
            np.testing.assert_allclose(np.linalg.norm(w, axis=0), 1., atol=1.e-5)
        rng = np.random.default_rng(10)
        a, b = rng.normal(size=(2, 88, 72))
        self.assertAlmostEqual(np.sum(_tail(a) * b), np.sum(a * _tail(b, True)))

    def test_empty_noise_and_silence(self):
        for y in [np.zeros(1), np.zeros(RATE), np.ones(RATE),
                  np.random.default_rng(42).normal(0, 1e-4, RATE)]:
            r = decode(y)
            self.assertEqual(r['notes'], [])
            self.assertEqual(r['pedals'], [])
        with self.assertRaises(ValueError):
            decode(np.array([]))

    def test_full_keyboard(self):
        failures = []
        for key in range(21, 109):
            notes = decode(np.pad(strike(key), 4800))['notes']
            if not any(n['pitch'] == key and abs(n['start']-.2) <= .05 for n in notes):
                failures.append(key)
        self.assertEqual(failures, [])

    def test_restrike_and_silence(self):
        y = np.zeros(3 * RATE)
        for t in (.2, 2.):
            y[round(t*RATE):round((t+.25)*RATE)] = strike(69, .25)
        notes = decode(y)['notes']
        self.assertEqual([n['pitch'] for n in notes], [69, 69])
        self.assertLess(notes[0]['end'], .55)
        self.assertAlmostEqual(notes[1]['start'], 2., delta=.03)

    def test_polyphony_and_static_ablation(self):
        y = np.pad(sum(strike(k) for k in [60, 64, 67, 71]), 4800)
        for conv in [True, False]:
            r = decode(y, convolution=conv)
            self.assertEqual({n['pitch'] for n in r['notes']}, {60, 64, 67, 71})
            self.assertEqual(r['spectrum'].shape, r['reconstruction'].shape)
            self.assertEqual(r['activation'].shape, (88, len(r['times'])))
            self.assertLess(np.linalg.norm(r['spectrum']-r['reconstruction']),
                            np.linalg.norm(r['spectrum']))

    def test_pedal(self):
        self.assertEqual(infer_pedal([dict(start=0, end=1)]*5, 1.), [])
        held = [dict(start=i*.12, end=1.45) for i in range(7)]
        regions = infer_pedal(held, 1.5)
        self.assertEqual(len(regions), 1)
        self.assertLess(regions[0]['start'], regions[0]['end'])
        self.assertLessEqual(regions[0]['end'], 1.5)


class TestEndToEnd(unittest.TestCase):
    def test_files_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / '试音'
            src = base.with_suffix('.wav')
            sf.write(src, np.pad(strike(60), 4800), RATE)
            args = ['-i', str(src), '-o', str(base), '--html', '--meter', '3/4', '--tempo', '90']
            main.main(args)
            midi = pretty_midi.PrettyMIDI(str(base.with_suffix('.mid')))
            self.assertEqual([n.pitch for n in midi.instruments[0].notes], [60])
            xml = ET.parse(base.with_suffix('.musicxml'))
            self.assertEqual(xml.findtext('.//staves'), '2')
            metadata = json.loads(base.with_suffix('.json').read_text(encoding='utf8'))
            self.assertEqual(metadata['score']['meter'], '3/4')
            self.assertTrue(base.with_suffix('.html').is_file())
            with self.assertRaises(SystemExit):
                main.main(args)

    @unittest.skipUnless(all(importlib.util.find_spec(p) for p in ['pymupdf', 'verovio']),
                         'optional PDF backend')
    def test_pdf_has_visible_staff(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / 'render'
            src = base.with_suffix('.wav')
            sf.write(src, np.pad(strike(60), 4800), RATE)
            main.main(['-i', str(src), '-o', str(base), '--pdf'])
            with pymupdf.open(base.with_suffix('.pdf')) as pdf:
                self.assertGreaterEqual(len(pdf), 1)
                img = pdf[0].get_pixmap(colorspace=pymupdf.csGRAY)
                dark = np.frombuffer(img.samples, np.uint8).reshape(img.height, img.width) < 220
                self.assertGreaterEqual(np.count_nonzero(dark.sum(1) > 180), 8)


if __name__ == '__main__':
    unittest.main()
