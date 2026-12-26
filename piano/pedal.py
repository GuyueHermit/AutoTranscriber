"""Conservative CC64 suggestions from overlapping piano string decays."""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import uniform_filter1d

from .acoustics import HOP, RATE


class _Tail(NamedTuple):
    start: float
    stop: float
    decay_release: bool
    extended: bool


def _measure(activation, times, rms):
    """Return a pitch envelope reader. All thresholds are relative to the input."""
    activation = np.asarray(activation)
    if activation.ndim != 2 or activation.shape[0] != 88:
        raise ValueError('activation must have shape (88, frames)')
    frames = activation.shape[1]
    t = np.arange(frames) * (HOP / RATE) if times is None else np.asarray(times)
    if t.shape != (frames,) or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError('times must be increasing and match activation')
    dt = np.median(np.diff(t)) if frames > 1 else HOP / RATE
    # Reject broadband energy and observe silence with the short RMS window.
    # A low string's long analysis window can extend well into a rest.
    floor = np.maximum(.006 * activation.max(initial=0), 4 * np.median(activation, axis=0))
    if rms is not None:
        rms = np.asarray(rms)
        if rms.shape != (frames,):
            raise ValueError('rms must match activation')
        floor[rms <= .004 * rms.max(initial=0)] = np.inf

    def measure(key, start, end, limit):
        a, attack, b = np.searchsorted(t, [start, min(start + .15, end), limit])
        if attack <= a or a >= b:
            return None
        curve = uniform_filter1d(activation[key, a:b], max(1, round(.03 / dt)),
                                 output=np.float64, mode='nearest')
        peak = int(np.argmax(curve[:attack-a]))
        level = curve[peak]
        if level <= floor[a+peak]:
            return None
        # Follow the first continuous decay only. Tolerate brief dropouts due
        # to competing partials, but never reconnect across a sustained gap.
        audible = curve[peak:] > np.maximum(.075 * level, floor[a+peak:b])
        edges = np.flatnonzero(np.diff(np.r_[True, audible, True]))
        gaps = edges[::2][(edges[1::2] - edges[::2]) * dt >= .035]
        stop = min(limit, t[-1] + dt)
        if len(gaps):
            stop = float(t[a + peak + gaps[0]])
        # The middle of the tail must be quieter than the hammer attack. A
        # slow fade into the noise floor alone cannot locate a pedal release.
        lo, hi = np.searchsorted(t, start + (stop-start) * np.array([.55, .85]))
        decaying = hi > lo and np.median(curve[lo-a:hi-a]) < .82 * level
        if len(gaps):
            lo, hi = np.searchsorted(t, [stop - .12, stop - .04])
            lo = max(lo, a)
            decaying &= hi > lo and np.median(curve[lo-a:hi-a]) > .11 * level
        return _Tail(start, stop, decaying, stop - end >= .18)

    return measure


def infer_pedal(notes, duration, *, activation=None, times=None, rms=None):
    """Estimate pedal intervals without changing key events.

    The observable is a group of older strings still ringing through later
    attacks. Finger legato and room reverb can sound similar. Without frame
    data require several distinct attacks and a coordinated release.
    """
    if not notes or duration <= 0:
        return []
    measure = _measure(activation, times, rms) if activation is not None else None
    tails = []
    following = {}
    for i, note in enumerate(sorted(notes, key=lambda n: n['start'], reverse=True)):
        start = max(0., float(note['start']))
        # Pitchless events are supported by the legacy timing-only API.
        key = note['pitch'] - 21 if 'pitch' in note else -1-i
        if (key < 0 and measure is not None) or key >= 68:
            # The top octave and a half usually have no dampers.
            continue
        limit = following.get(key, duration)
        end = min(float(note['end']), limit)
        if start >= end:
            continue
        tail = measure(key, start, end, limit) if measure else _Tail(start, end, True, False)
        if tail and tail.stop - start >= .08:
            if key in following and tail.stop == limit:
                # A restrike bounds the old sound but does not prove damping.
                tail = tail._replace(decay_release=False)
            tails.append(tail)
        following[key] = start

    active = []
    regions = []
    for new in reversed(tails):
        now = new.start + .08
        active = [p for p in active if p.stop >= now]
        active.append(new)
        older = [p for p in active if p.decay_release and now - p.start >= .27]
        if len(older) < 2 or new.start - older[0].start < .36:
            continue
        # A block chord with scattered onset estimates counts as one attack.
        groups = [active[0].start]
        for p in active[1:]:
            if p.start - groups[-1] >= .08:
                groups.append(p.start)
        if len(groups) < 3:
            continue
        extra = [p for p in older if p.extended]
        if len(extra) >= 2:
            # Two independent decays continue beyond estimated note-offs.
            voters, required = extra, 2
        elif len(active) >= 5 and len(groups) >= 4 and len(older) >= 3:
            # Decoded offsets often already include sustain. Require a denser
            # build-up and at least three approximately simultaneous releases.
            voters, required = older, 3
        else:
            continue
        release = float(np.median([p.stop for p in voters]))
        together = [p for p in voters if abs(p.stop - release) <= .12]
        if len(together) < required or together[-1].start - together[0].start < .08:
            continue
        start = together[0].start
        if regions and new.start < regions[-1]['end']:
            regions[-1]['end'] = max(regions[-1]['end'], release)
        else:
            if regions:
                start = max(start, regions[-1]['end'])
            if release - start >= .30:
                regions.append(dict(start=start, end=release))
    return regions
