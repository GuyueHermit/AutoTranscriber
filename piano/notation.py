"""Performance timing and two-staff MusicXML for solo piano.

All tempo values use quarter notes per minute. Seconds in the input and beat
metadata are relative to the recording. Only engraving trims leading silence.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


Q = 24  # divisions per quarter, including 32nds and eighth-note triplets
_TYPES = {96: "whole", 48: "half", 24: "quarter", 12: "eighth",
          6: "16th", 3: "32nd"}
_LENGTHS = sorted({*_TYPES, 72, 36, 18, 9}, reverse=True)


def _attacks(notes):
    """Group slightly rolled chords, without merging repeated keys."""
    groups = []
    for n in sorted(notes, key=lambda x: x["start"]):
        if (not groups or n["start"] - groups[-1][0]["start"] > .038
                or any(m["pitch"] == n["pitch"] for m in groups[-1])):
            groups.append([])
        groups[-1].append(n)
    for g in groups:
        g.sort(key=lambda n: n["pitch"])
    times = np.asarray([np.median([n["start"] for n in g]) for g in groups])
    weights = np.asarray([
        (.2 + max(n.get("velocity", 72) for n in g) / 100)
        * (1 + .3 * min(len(g) - 1, 4) + .4 * (g[0]["pitch"] < 53))
        * (.6 + .4 * max(n.get("confidence", 1.) for n in g))
        for g in groups])
    return groups, times, weights


def _tempo(times, weights):
    # Vote with local pairs, so drift between phrases doesn't erase the pulse.
    if len(times) < 3:
        return 120.
    bpm = np.arange(45., 201., .25)
    scores = np.zeros_like(bpm)
    for lag in range(1, min(7, len(times))):
        step = max(1, len(times) // 500)
        delta = (times[lag:] - times[:-lag])[::step]
        w = np.sqrt(weights[lag:] * weights[:-lag])[::step] / lag
        beats = delta[:, None] * bpm / 60
        tol = .055 + .025 * np.minimum(beats, 5)
        def fit(divisor):
            err = beats - np.maximum(np.rint(beats * divisor), 1) / divisor
            return np.exp(-.5 * (err / tol) ** 2)
        support = np.maximum.reduce([fit(1), .65 * fit(2), .46 * fit(3), .38 * fit(4)])
        scores += (support * np.exp(-.16 * (beats - 1).clip(min=0)) * w[:, None]).sum(0)
    scores *= np.exp(-.55 * np.log(bpm / 110.) ** 2)
    return float(bpm[np.argmax(scores)])


def _clock(times, weights, end, tempo, fixed):
    """Follow nearby attacks with a damped phase and period correction."""
    base = period = 60 / tempo
    sample = times[:16]
    distance = (sample[:, None] - sample) / period
    phases = np.exp(-30 * (distance - np.rint(distance)) ** 2) @ weights[:16]
    center = sample[0] if phases[0] >= .9 * phases.max() else sample[phases.argmax()]
    first = center - round((center - times[0]) / period) * period
    if abs(first - times[0]) < .2 * period:
        first = times[0]
    elif first > times[0]:
        first -= period
    beats = [float(first)]
    while beats[-1] < end + base:
        predicted = beats[-1] + period
        if not fixed:
            lo, hi = np.searchsorted(times, [predicted - .2 * period, predicted + .2 * period])
            if hi > lo:
                offsets = times[lo:hi] - predicted
                best = np.argmax(weights[lo:hi] * np.exp(-28 * (offsets / period) ** 2))
                error = float(offsets[best])
                predicted += .72 * error
                period = min(1.3 * base, max(.75 * base, period + .18 * error))
        beats.append(predicted)
    return beats


def _meter(positions, weights, override):
    """Compare accent patterns with a prior for four beats and a downbeat start."""
    phase = int(round(positions[0] * 2))
    if override:
        try:
            num, den = map(int, override.split("/"))
        except (ValueError, AttributeError):
            raise ValueError("meter must be a time signature such as 3/4") from None
        if den not in (2, 4, 8) or not 1 <= num <= 32:
            raise ValueError("unsupported meter")
        choices = [(num, den, 0.)]
    else:
        if positions[-1] - positions[0] < 5.5:
            return 4, 4, phase
        choices = [(4, 4, .09), (3, 4, 0.), (2, 4, -.07), (6, 8, -.05)]
    best = (-float("inf"), 4, 4, 0)
    bins = np.rint(positions * 2).astype(int)
    accents = weights * np.exp(-5 * (positions * 2 - bins) ** 2)
    for num, den, prior in choices:
        length = num * 8 // den
        if positions[-1] - positions[0] < length - .5:
            if override:
                return num, den, phase
            continue
        hist = np.bincount(bins % length, weights=accents, minlength=length)
        hist /= max(1e-6, hist.mean())
        for start in range(length):
            pattern = np.roll(hist, -start)
            strength = pattern[0] - pattern.mean()
            if den == 8 and num % 3 == 0 and num >= 6:
                strength = .8 * strength + .95 * (pattern[3::3].mean() - 1)
            # Discourage half-beat shifts and false pickups on sparse material.
            strength += prior + (.14 if start == phase % length else 0)
            if strength > best[0]:
                best = (strength, num, den, start)
    return best[1:]


def _hands(groups):
    """Find a smooth path through the possible left/right splits of each attack."""
    costs, previous, links = [0.], [(None, None)], []
    for chord in groups:
        keys = [n["pitch"] for n in chord]
        candidates, row, parents = [], [], []
        for i in range(len(keys) + 1):
            left, right = keys[:i], keys[i:]
            centers = tuple((h[0] + h[-1]) / 2 if h else None for h in (left, right))
            loss = sum(max(0, p - 58) for p in left) + sum(max(0, 59 - p) for p in right)
            for hand in (left, right):
                if hand:
                    loss += 3 * max(0, hand[-1] - hand[0] - 12) + 12 * max(0, len(hand) - 5)
            if left and right:
                loss += max(0, 8 - (right[0] - left[-1]))
            transitions = [
                c + sum(2.5 if (a is None) != (b is None)
                        else .25 * min(20, abs(a - b)) if a is not None else 0
                        for a, b in zip(old, centers))
                for c, old in zip(costs, previous)]
            parent = min(range(len(transitions)), key=transitions.__getitem__)
            parents.append(parent)
            row.append(transitions[parent] + loss)
            candidates.append(centers)
        costs, previous = row, candidates
        links.append(parents)
    split = min(range(len(costs)), key=costs.__getitem__)
    result = []
    for row in reversed(links):
        result.append(split)
        split = row[split]
    return result[::-1]


_LETTERS = "CDEFGAB"
_NATURAL = (0, 2, 4, 5, 7, 9, 11)


def _key(notes):
    # Duration-weighted correlation with the Krumhansl-Schmuckler profiles.
    profiles = {"major": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                "minor": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}
    hist = np.zeros(12)
    for n in notes:
        hist[n["pitch"] % 12] += min(2., n["end"] - n["start"]) ** .5 * n.get("confidence", 1.)
    if np.count_nonzero(hist) < 3:
        return 0, "major"
    hist -= hist.mean()
    hist /= max(1.e-9, np.linalg.norm(hist))
    ranks = []
    for mode, profile in profiles.items():
        template = np.asarray(profile) - np.mean(profile)
        template /= np.linalg.norm(template)
        for fifths in range(-6, 7):
            tonic = (7 * fifths - 3 * (mode == "minor")) % 12
            ranks.append((hist @ np.roll(template, tonic) - .018 * abs(fifths), fifths, mode))
    return max(ranks)[1:]


def _spelling(midi, fifths, mode):
    signs = "FCGDAEB" if fifths >= 0 else "BEADGCF"
    leading = mode == "minor" and midi % 12 == (7 * fifths - 4) % 12
    options = []
    for letter, natural in zip(_LETTERS, _NATURAL):
        alter = (midi - natural + 6) % 12 - 6
        if abs(alter) > 1:
            continue
        signature = (1 if fifths >= 0 else -1) if letter in signs[:abs(fifths)] else 0
        loss = 3 * abs(alter - signature) + abs(alter)
        if leading and alter > signature:
            loss -= 2
        elif alter and (alter < 0) != (fifths < 0):
            loss += 1
        options.append((loss, letter, alter, (midi - alter) // 12 - 1))
    return min(options)[1:]


@dataclass
class _Event:
    start: int
    end: int
    notes: list


def _quantize(groups, positions, ticks, hands, binary_only):
    """Select binary or ternary subdivisions by evidence in each quarter."""
    fractions = defaultdict(list)
    for t in positions:
        fractions[int(t)].append(t % 1)
    triples = set()
    if not binary_only:
        for beat, f in fractions.items():
            if (beat + .05 >= positions[0]
                    and all(any(abs(x - target) < .05 for x in f) for target in (1/3, 2/3))
                    and all(abs(x * 3 - round(x * 3)) < .22 for x in f)):
                triples.add(beat * Q)

    def snap(t, fine=False):
        step = 8 if int(t) * Q in triples else 3 if fine else 6
        return round(t * Q / step) * step

    staffs = [[], []]
    prev = {}
    for i, (group, position, split) in enumerate(zip(groups, positions, hands)):
        dense = ((i and position - positions[i-1] < .21)
                 or (i+1 < len(groups) and positions[i+1] - position < .21))
        start = snap(position, dense)
        for j, n in enumerate(group):
            pitch = n["pitch"]
            finish = max(start + (8 if start // Q * Q in triples else 3 if dense else 6),
                         snap(ticks(n["end"])))
            if pitch in prev and prev[pitch].start < start:
                prev[pitch].end = min(prev[pitch].end, start)
            event = _Event(start, finish, [n])
            prev[pitch] = event
            staffs[int(j < split)].append(event)

    result = []
    for staff in staffs:
        by_time = defaultdict(list)
        for event in staff:
            by_time[event.start].append(event)
        starts = sorted(by_time)
        voices = []
        for i, start in enumerate(starts):
            upcoming = starts[i+1] if i+1 < len(starts) else None
            chords = []
            for event in sorted(by_time[start], key=lambda e: e.end):
                if (upcoming and abs(upcoming - event.end) <= 6
                        and event.end - start >= .55 * (upcoming - start)):
                    event.end = upcoming
                chord = next((c for c in chords if abs(c.end - event.end) <= 3
                              and all(n["pitch"] != event.notes[0]["pitch"] for n in c.notes)), None)
                if chord:
                    chord.notes.extend(event.notes)
                else:
                    chords.append(event)
            for chord in sorted(chords, key=lambda c: -c.notes[0]["pitch"]):
                voice = next((v for v in voices if v[-1].end <= start), None)
                # Piano resonances can outlast the played keys. Keep the usual
                # four voices per staff where possible without losing attacks.
                if voice is None and len(voices) >= 4:
                    pitches = {n["pitch"] for n in chord.notes}
                    together = [v[-1] for v in voices if v[-1].start == start
                                and all(n["pitch"] not in pitches for n in v[-1].notes)]
                    if together:
                        closest = min(together, key=lambda c: abs(c.end - chord.end))
                        closest.notes.extend(chord.notes)
                        continue
                    ringing = [v for v in voices if v[-1].start < start]
                    if ringing:
                        voice = min(ringing, key=lambda v: v[-1].end)
                        voice[-1].end = start
                if voice is None:
                    voice = []
                    voices.append(voice)
                voice.append(chord)
        result.append(voices or [[]])
    return result, triples


def _segments(start, stop, origin, triples, pulse):
    while start < stop:
        beat = start // Q * Q
        if beat in triples:
            length = 8
            yield start, length, True
        else:
            remain = stop - start
            if beat + Q in triples or beat + 2 * Q in triples or beat + 3 * Q in triples:
                remain = min(remain, min(x for x in range(beat+Q, beat+4*Q, Q) if x in triples) - start)
            # Keep off-beat subdivisions on their side of the beat.
            within = (start - origin) % pulse
            if within:
                remain = min(remain, pulse - within)
            length = next(d for d in _LENGTHS if d <= remain)
            yield start, length, False
        start += length


def _add(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)
    if value is not None:
        child.text = str(value)
    return child


def _voice(measure, events, a, b, origin, staff, voice, key, triples, pulse, multiple):
    if not events:
        n = _add(measure, "note")
        _add(n, "rest", measure="yes")
        _add(n, "duration", b-a)
        _add(n, "voice", voice)
        _add(n, "staff", staff)
        return
    cursor = a
    for event in events + [_Event(b, b, [])]:
        stop = min(event.end, b)
        for end, notes in ((max(cursor, event.start), []), (stop, event.notes)):
            for t, d, triple in _segments(cursor, end, origin, triples, pulse):
                for i, data in enumerate(notes or [None]):
                    n = _add(measure, "note")
                    ties = []
                    if data:
                        n.set("dynamics", str(round(data.get("velocity", 72) * 100 / 90)))
                        if i:
                            _add(n, "chord")
                        pitch = _add(n, "pitch")
                        step, alt, octave = _spelling(data["pitch"], *key)
                        _add(pitch, "step", step)
                        if alt:
                            _add(pitch, "alter", alt)
                        _add(pitch, "octave", octave)
                        if t > event.start:
                            ties.append("stop")
                        if t+d < event.end:
                            ties.append("start")
                    else:
                        _add(n, "rest")
                    _add(n, "duration", d)
                    for tie in ties:
                        _add(n, "tie", type=tie)
                    _add(n, "voice", voice)
                    _add(n, "type", "eighth" if triple else _TYPES[d if d in _TYPES else d*2//3])
                    if not triple and d not in _TYPES:
                        _add(n, "dot")
                    if triple:
                        mod = _add(n, "time-modification")
                        _add(mod, "actual-notes", 3)
                        _add(mod, "normal-notes", 2)
                    if multiple and notes and d < 96:
                        _add(n, "stem", "up" if voice % 2 else "down")
                    _add(n, "staff", staff)
                    bracket = triple and not i and t % Q in (0, 16)
                    if ties or bracket:
                        marks = _add(n, "notations")
                        for tie in ties:
                            _add(marks, "tied", type=tie)
                        if bracket:
                            _add(marks, "tuplet", type="start" if t % Q == 0 else "stop")
            cursor = end


def _header(title, key, num, den, tempo):
    root = ET.Element("score-partwise", version="4.0")
    _add(_add(root, "work"), "work-title", title)
    _add(root, "movement-title", title)
    piano = _add(_add(root, "part-list"), "score-part", id="P1")
    _add(piano, "part-name", "Piano")
    _add(_add(piano, "score-instrument", id="P1-I1"), "instrument-name", "Acoustic Grand Piano")
    midi = _add(piano, "midi-instrument", id="P1-I1")
    _add(midi, "midi-channel", 1)
    _add(midi, "midi-program", 1)
    part = _add(root, "part", id="P1")
    first = _add(part, "measure", number="1")
    attrs = _add(first, "attributes")
    _add(attrs, "divisions", Q)
    signature = _add(attrs, "key")
    _add(signature, "fifths", key[0])
    _add(signature, "mode", key[1])
    time = _add(attrs, "time")
    _add(time, "beats", num)
    _add(time, "beat-type", den)
    _add(attrs, "staves", 2)
    _add(attrs, "part-symbol", "brace")
    for staff, sign, line in (("1", "G", 2), ("2", "F", 4)):
        clef = _add(attrs, "clef", number=staff)
        _add(clef, "sign", sign)
        _add(clef, "line", line)
    direction = _add(first, "direction", placement="above")
    mark = _add(_add(direction, "direction-type"), "metronome")
    _add(mark, "beat-unit", "quarter")
    _add(mark, "per-minute", f"{tempo:g}")
    _add(direction, "staff", 1)
    _add(direction, "sound", tempo=f"{tempo:g}")
    return root, part, first


def write_musicxml(notes, pedals, path, *, tempo=None, meter=None, title="Piano"):
    """Write a MusicXML 4.0 grand staff and return JSON-compatible timing data."""
    if tempo is not None and (not isfinite(tempo) or not 1 <= tempo <= 1000):
        raise ValueError("tempo must be between 1 and 1000 BPM")
    for n in notes:
        if not (0 <= n["pitch"] <= 127 and 0 <= n["start"] < n["end"] < float("inf")):
            raise ValueError("invalid note pitch or times")
    groups, times, weights = _attacks(notes)
    fixed = tempo is not None
    tempo = float(tempo) if fixed else _tempo(times, weights)
    end = max((n["end"] for n in notes), default=0.)
    beats = _clock(times, weights, end, tempo, fixed) if groups else [0., 60 / tempo]
    beat_indices = np.arange(len(beats))
    beat_array = np.asarray(beats)
    def position(seconds):
        return np.interp(seconds, beat_array, beat_indices)
    positions = position(times)
    num, den, phase = _meter(positions if groups else np.array([0.]), weights, meter)
    bar = num * 4 * Q // den
    compound = den == 8 and num % 3 == 0 and num >= 6
    staffs, triples = _quantize(groups, positions, position, _hands(groups), den == 8 or phase % 2)
    events = [event for voices in staffs for v in voices for event in v]
    a = min((e.start for e in events), default=0)
    last = max((e.end for e in events), default=bar)
    origin = a - (a - phase * Q // 2) % bar
    pickup = a > origin
    count = ceil((last - origin) / bar)
    key = _key(notes)
    root, part, first = _header(title, key, num, den, tempo)
    marks = defaultdict(list)
    for pedal in pedals:
        start, stop = (round(position(pedal[k]) * 4) * 6 for k in ("start", "end"))
        start, stop = max(a, start), min(origin + count * bar, stop)
        if start < stop:
            for t, kind in ((start, "start"), (stop, "stop")):
                marks[min(count-1, (t-origin)//bar)].append((t, kind))
    downbeats = []
    indices = [[0] * len(voices) for voices in staffs]
    for i in range(count):
        base = origin + i * bar
        b = base + bar
        m = first if i == 0 else _add(part, "measure")
        m.set("number", str(i + 1 - int(pickup)))
        if not i and pickup:
            m.set("implicit", "yes")
        elif base / Q <= len(beats)-1:
            downbeats.append(float(np.interp(base/Q, beat_indices, beat_array)))
        for t, kind in sorted(marks[i], key=lambda item: (item[0], item[1] == "start")):
            direction = _add(m, "direction", placement="below")
            _add(_add(direction, "direction-type"), "pedal", type=kind, line="yes")
            _add(direction, "offset", t-a, sound="yes")
            _add(direction, "staff", 2)
            _add(direction, "sound", **{"damper-pedal": "yes" if kind == "start" else "no"})
        used = False
        for s, voices in enumerate(staffs):
            lines = []
            for j, v in enumerate(voices):
                p = indices[s][j]
                while p < len(v) and v[p].end <= a:
                    p += 1
                indices[s][j] = p
                q = p
                while q < len(v) and v[q].start < b:
                    q += 1
                if q > p or j == 0:
                    lines.append((j, v[p:q]))
            for j, line in lines:
                if used:
                    _add(_add(m, "backup"), "duration", b-a)
                voice = j + 1 + (max(4, len(staffs[0])) if s else 0)
                _voice(m, line, a, b, base, s+1, voice, key, triples,
                       36 if compound else Q, len(lines) > 1)
                used = True
        a = b
    _add(_add(m, "barline", location="right"), "bar-style", "light-heavy")
    ET.indent(root, space="  ")
    Path(path).write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        b'"http://www.musicxml.org/dtds/partwise.dtd">\n' + ET.tostring(root, encoding="utf-8"))
    tonic = (7 * key[0] - 3 * (key[1] == "minor")) % 12
    step, alt, _ = _spelling(tonic, *key)
    return {"tempo": tempo, "meter": f"{num}/{den}", "measures": count,
            "key": step + {1: "#", -1: "b", 0: ""}[alt] + " " + key[1],
            "fifths": key[0], "voices": [len(v) for v in staffs],
            "beat_times": [t for t in beats if groups and 0 <= t <= end + 1e-6],
            "downbeats": downbeats}
