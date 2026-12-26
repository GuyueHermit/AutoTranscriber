"""Controlled activation envelopes for the DSP sustain estimator."""
import unittest

import numpy as np

from piano.pedal import infer_pedal


def envelopes(keys=(44, 49, 53, 58, 61, 66), *, length=.12, release=1.4, step=.01):
    times = np.arange(0, 1.8, step)
    activation = np.zeros((88, len(times)), dtype=np.float32)
    notes = []
    for index, key in enumerate(keys):
        start = .1 + index * .14
        end = min(start + length, release)
        notes.append(dict(pitch=key, start=start, end=end))
        window = (times >= start) & (times < release)
        activation[key-21, window] = np.exp(-1.4 * (times[window] - start))
    return notes, dict(activation=activation, times=times, rms=activation.max(axis=0))


class TestPedal(unittest.TestCase):
    def test_legacy_timing_only(self):
        self.assertEqual(infer_pedal([dict(start=0, end=1)] * 5, 1.), [])
        held = [dict(start=i*.12, end=1.45) for i in range(7)]
        self.assertEqual(infer_pedal(held, 1.5), [dict(start=0., end=1.45)])

    def test_quiet_tails_beyond_notes(self):
        for step in (.005, .01, .02):
            notes, data = envelopes(keys=(45, 51, 54, 57), step=step)
            original = [n.copy() for n in notes]
            data['activation'] *= .0001
            data['rms'] *= .0001
            region, = infer_pedal(notes[::-1], 1.8, **data)
            self.assertAlmostEqual(region['start'], .1, delta=.02)
            self.assertAlmostEqual(region['end'], 1.4, delta=.04)
            self.assertEqual(notes, original)

    def test_sounding_offsets_and_flicker(self):
        notes, data = envelopes(length=2.)
        data['activation'][:, 60:62] = 0
        region, = infer_pedal(notes, 1.8, **data)
        self.assertAlmostEqual(region['end'], 1.4, delta=.03)
        self.assertLessEqual(infer_pedal(notes, 1.15, **data)[0]['end'], 1.15)

    def test_staccato_even_if_decoder_overestimates_durations(self):
        notes, data = envelopes(length=2.)
        for note in notes:
            data['activation'][note['pitch']-21, data['times'] > note['start'] + .15] = 0
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])

    def test_manual_hold_and_sustained_background(self):
        notes, data = envelopes(length=2.)
        for note in notes[:4]:
            note['start'] = .1
            data['activation'][note['pitch']-21] = data['activation'][notes[0]['pitch']-21]
        # Only the initial chord comes off together under the moving line.
        for note in notes[4:]:
            note['end'] = note['start'] + .17
            data['activation'][note['pitch']-21, data['times'] >= note['end']] = 0
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])
        notes, data = envelopes(length=2.)
        data['activation'][data['activation'] > 0] = 1
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])
        data['activation'][:] = np.random.default_rng(3).uniform(.1, .3, data['activation'].shape)
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])

    def test_shared_noise_threshold_is_not_a_damper_release(self):
        notes, data = envelopes(length=2.)
        t = data['times']
        for note in notes:
            start = note['start']
            data['activation'][note['pitch']-21] = np.where(
                t >= start, .075 ** ((t-start) / (1.4-start)), 0.)
        data['rms'] = data['activation'].max(axis=0)
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])

    def test_repeat_does_not_multiply_votes(self):
        notes, data = envelopes(keys=(48, 50) * 4)
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])
        self.assertEqual(infer_pedal(notes, 1.8), [])
        notes, data = envelopes(keys=(41, 47, 51, 53, 53, 58))
        region, = infer_pedal(notes, 1.8, **data)
        self.assertAlmostEqual(region['end'], 1.4, delta=.03)

    def test_restriking_a_group_does_not_demonstrate_damping(self):
        notes, data = envelopes(length=2.)
        repeats = [dict(n, start=1.) for n in notes]
        for n in repeats:
            data['activation'][n['pitch']-21, 100:140] = 1.
        self.assertEqual(infer_pedal(notes + repeats, 1.8, **data), [])

    def test_undamped_treble(self):
        notes, data = envelopes(keys=(91, 94, 96, 100, 105, 108))
        self.assertEqual(infer_pedal(notes, 1.8, **data), [])

    def test_rms_silence_cuts_tails_and_separates_regions(self):
        notes, data = envelopes(length=2.)
        data['rms'][data['times'] >= 1.] = 0
        for field in ('activation', 'rms'):
            data[field] = np.concatenate([data[field]] * 2, axis=-1)
        data['times'] = np.arange(len(data['rms'])) * .01
        notes += [dict(n, start=n['start']+1.8, end=n['end']+1.8) for n in notes]
        first, second = infer_pedal(notes, 3.6, **data)
        self.assertAlmostEqual(first['end'], 1., delta=.02)
        self.assertAlmostEqual(second['start'], 1.9, delta=.02)
        self.assertAlmostEqual(second['end'], 2.8, delta=.02)
        data['rms'][:] = 0
        self.assertEqual(infer_pedal(notes, 3.6, **data), [])

    def test_frame_alignment(self):
        notes, data = envelopes()
        for field in data:
            with self.subTest(field=field), self.assertRaises(ValueError):
                infer_pedal(notes, 1.8, **dict(data, **{field: data[field][..., :-1]}))


if __name__ == '__main__':
    unittest.main()
