import json
from pathlib import Path
from random import Random
import tempfile
import unittest
import xml.etree.ElementTree as ET

from piano.notation import write_musicxml


def note(pitch, start, duration=.45, velocity=75):
    return dict(pitch=pitch, start=start, end=start+duration, velocity=velocity,
                confidence=.9)


class NotationTests(unittest.TestCase):
    def score(self, notes, pedals=(), **options):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.musicxml"
            info = write_musicxml(notes, pedals, path, **options)
            xml = ET.parse(path)
        json.dumps(info, allow_nan=False)
        self.assertEqual(xml.getroot().tag, "score-partwise")
        self.assertEqual(len(xml.findall("./part/measure")), info["measures"])
        self.assertEqual(xml.findtext(".//staves"), "2")
        divisions = int(xml.findtext(".//divisions"))
        num, den = map(int, info["meter"].split("/"))
        attacks = []
        for measure in xml.findall("./part/measure"):
            staffs = set()
            cursor = 0
            for elem in measure:
                if elem.tag == "backup":
                    self.assertEqual(int(elem.findtext("duration")), cursor)
                    cursor = 0
                if elem.tag != "note":
                    continue
                staffs.add(elem.findtext("staff"))
                duration = int(elem.findtext("duration"))
                self.assertGreater(duration, 0)
                if elem.find("chord") is None:
                    cursor += duration
                if elem.find("pitch") is not None and elem.find("tie[@type='stop']") is None:
                    p = elem.find("pitch")
                    attacks.append((int(p.findtext("octave"))+1)*12
                                   + "C D EF G A B".index(p.findtext("step"))
                                   + int(p.findtext("alter", "0")))
            self.assertEqual(staffs, {"1", "2"})
            if measure.get("implicit") != "yes":
                self.assertEqual(cursor, num * divisions * 4 // den)
        self.assertCountEqual(attacks, [n["pitch"] for n in notes])
        self.assertEqual(len(xml.findall(".//tie[@type='start']")),
                         len(xml.findall(".//tie[@type='stop']")))
        return xml, info

    def test_empty_and_short(self):
        xml, info = self.score([])
        self.assertEqual((info["tempo"], info["meter"]), (120., "4/4"))
        self.assertEqual(len(xml.findall(".//rest[@measure='yes']")), 2)
        self.score([note(60, 2.)])
        self.score([note(60, .03, .001), note(60, .04, .02)])

    def test_pulse_meter_and_local_timing(self):
        for count in (3, 4):
            times = [0.]
            for i in range(23):
                times.append(times[-1] + .6 + .002 * (i-11))
            notes = [note(63, t, .55, 116 if i % count == 0 else 56)
                     for i, t in enumerate(times)]
            _, info = self.score(notes)
            self.assertAlmostEqual(info["tempo"], 100., delta=2.)
            self.assertEqual(info["meter"], f"{count}/4")
            self.assertEqual(len(info["beat_times"]), len(times))
            self.assertLess(max(abs(x-y) for x, y in zip(info["beat_times"], times)), .04)
            self.assertEqual(len(info["downbeats"]), 24 // count)

    def test_chords_voices_ties_pedals(self):
        ns = [note(40, 0, 3), note(64, 0), note(67, .015), note(74, 0, 2.8),
              note(69, .5), note(65, 1.5)]
        xml, info = self.score(ns, [dict(start=.25, end=2.5)],
                               tempo=120, meter="3/4", title="A & B <练习>")
        self.assertEqual(xml.findtext("work/work-title"), "A & B <练习>")
        self.assertEqual(info["measures"], 2)
        self.assertGreaterEqual(info["voices"][0], 2)
        self.assertIsNotNone(xml.find(".//note/chord"))
        self.assertIsNotNone(xml.find(".//notations/tied"))
        self.assertEqual([p.get("type") for p in xml.findall(".//pedal")], ["start", "stop"])
        self.assertEqual(xml.findtext(".//note[staff='2']/pitch/step"), "E")

    def test_flat_key_and_triplet_subdivision(self):
        ns = [note(p, i / 6, .16) for i, p in enumerate([65, 69, 72, 70, 69, 65] * 2)]
        xml, info = self.score(ns, tempo=120, meter="4/4")
        self.assertEqual(info["key"], "F major")
        self.assertIsNotNone(xml.find(".//pitch[step='B'][alter='-1']"))
        self.assertEqual(len(xml.findall(".//tuplet[@type='start']")), 4)
        self.assertEqual(len(xml.findall(".//tuplet[@type='stop']")), 4)

    def test_unaligned_durations_and_repeated_keys(self):
        rng = Random(42)
        for meter in ("6/8", "4/4", "2/2", "3/4", None):
            ns = [note(rng.randint(35, 86), rng.random()*4, rng.random()+.01)
                  for _ in range(42)]
            self.score(ns, tempo=110, meter=meter)

    def test_invalid_options(self):
        for opts in [dict(tempo=0), dict(tempo=float("nan")), dict(meter="3/0"),
                     dict(meter="not a meter")]:
            with self.assertRaises(ValueError):
                self.score([], **opts)


if __name__ == "__main__":
    unittest.main()
