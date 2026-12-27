"""Tests for original MusicNet label handling and transient detection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from piano.events import _pace, _rise
from evaluate_musicnet import PIECES, SPLITS, acquire, reference


class PerformanceTests(unittest.TestCase):
    def test_split_is_disjoint(self):
        ids = [key for group in SPLITS.values() for key in group]
        self.assertCountEqual(ids, list(PIECES))

    def test_non_corpus_download_is_rejected(self):
        with self.assertRaises(ValueError):
            acquire(Path('.'), -1)

    def test_label_clock_is_independent_of_audio_sample_rate(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / 'key.csv'
            f.write_text('start_time,end_time,instrument,note\n4410,22050,1,60\n')
            self.assertEqual(reference(f, 1.), [dict(start=.1, end=.5, pitch=60)])
            with self.assertRaises(ValueError):
                reference(f, 100.)
            f.write_text('start_time,end_time,instrument,note\n4410,22050,42,60\n')
            with self.assertRaises(ValueError):
                reference(f, 1.)


class ArticulationTests(unittest.TestCase):
    def test_sparse_attacks_do_not_enable_fast_passage_filter(self):
        flux = np.zeros(600, np.float32)
        flux[::75] = 1.
        self.assertEqual(float(_pace(flux).max()), 0.)
        flux[200:400:11] = 1.
        speed = _pace(flux)
        self.assertGreater(speed[300], .95)
        self.assertLess(speed[-1], .01)

    def test_only_positive_changes_contribute(self):
        x = np.zeros((2, 120), np.float32)
        x[0, 30:80] = 1.
        x[1] = .5
        y = _rise(x)
        self.assertGreater(y[0, 35], .95)
        self.assertFalse(y[0, 65:].any())
        self.assertFalse(y[1].any())
        self.assertFalse(_rise(x[:, :3]).any())
