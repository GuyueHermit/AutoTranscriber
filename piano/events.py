"""Pitch-specific attack, release and optional sustain inference."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d, binary_closing
from scipy.signal import find_peaks

from .acoustics import FREQUENCIES, KEYS, HOP, RATE, partials

DT = HOP / RATE


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def evidence(spec, act, cents):
    """Test solutions against measured partials, including weak bass fundamentals."""
    freq = partials(cents)
    index = np.rint(48 * np.log2(freq[:8] / FREQUENCIES[0])).astype(int)
    pad = np.vstack([maximum_filter1d(spec, 3, axis=0), np.zeros_like(spec[:1])])
    value = pad[np.minimum(index, len(spec))]
    strength = np.max(value, axis=0)
    supported = np.sum(value > .135 * strength, axis=0)
    signal = (value[0] > .29 * strength) | (
        (supported >= 3) & (value[0] + value[1] > .19 * strength))
    # Higher partials left after a fixed dictionary fit can masquerade as notes.
    # Keep evidence of a separate attack or a substantial independent component.
    quality = act.copy()
    for step in (12, 19, 24, 28, 31, 34, 36):
        lower = act[:-step]
        ratio = .68 if step == 12 else .48
        small = act[step:] < lower * ratio
        quality[step:] = np.where(small, np.minimum(quality[step:], act[step:] * .18),
                                  quality[step:])
    return quality * signal


def extract(spec, act, rms, novelty, cents, duration, sensitivity=1.):
    if not act.max():
        return []
    # RMS measured in short windows excludes truly silent intervals even when
    # bass analysis windows span a preceding or following chord.
    global_rms = rms.max()
    floor = min(np.quantile(rms, .1) * 1.8, .035 * global_rms)
    sounding = rms > max(.003 * global_rms, floor)
    # A near-flat spectrum is broadband noise, even after peak normalization.
    # Normalize each band by its effective noise bandwidth first.
    from .acoustics import WINDOWS
    whitened = spec * np.sqrt(WINDOWS[:, None].astype(np.float32)) + 1e-10
    flatness = np.exp(np.mean(np.log(whitened), axis=0)) / whitened.mean(axis=0)
    sounding &= flatness < .72
    energy = maximum_filter1d(act.max(axis=0), 11)
    local = maximum_filter1d(energy, 81)
    gate = np.maximum(.009 * act.max(), .033 * local + .108 * energy) / sensitivity
    curves = uniform_filter1d(evidence(spec, act, cents), 3, axis=1)
    anchors, _ = find_peaks(np.r_[0, novelty, 0], distance=5,
                            height=.045 * maximum_filter1d(np.r_[0, novelty, 0], 85))
    anchors = anchors - 1
    anchors = anchors[novelty[anchors] > .012 * novelty.max()]
    events = []
    for k, curve in enumerate(curves):
        if curve.max() < gate.min():
            continue
        candidate = (curve >= gate) & sounding
        active = binary_closing(candidate, structure=np.ones(4), border_value=1) & sounding
        # Keep only closed runs that have independent raw support.
        rise = np.maximum(0, curve - np.pad(curve, (4, 0))[:len(curve)])
        peaks, _ = find_peaks(rise, distance=7, height=np.maximum(gate, curve*.36))
        for first, stop in runs(active):
            if stop - first < 4 or candidate[first:stop].sum() < 3:
                continue
            cuts = [first]
            for p in peaks[(peaks >= first+7) & (peaks < stop-3)]:
                if p-cuts[-1] < 7 or curve[p] < .42 * curve[cuts[-1]:p].max():
                    continue
                # A valley or an additional acoustic impulse is required to restrike.
                prev = curve[cuts[-1]:p]
                if (prev[-5:].min() < .41*prev.max() or
                        (rise[p] > .52*curve[p] and np.any(abs(anchors-p) <= 3))):
                    cuts.append(int(p))
            for begin, end in zip(cuts, cuts[1:] + [stop]):
                level = curve[begin:end].max()
                if level < gate[begin:end].min() * 1.38:
                    continue
                nearby = anchors[(anchors >= begin-4) &
                                 (anchors <= min(end-2, begin + (10 if k < 28 else 5)))]
                start = begin
                if len(nearby):
                    start = int(nearby[np.argmax(novelty[nearby] / (3+abs(nearby-begin)))])
                start = max(start, first-3, 0)
                if events and events[-1]['pitch'] == k+21:
                    # A new onset can shorten but never extend a previous note.
                    if start*DT - events[-1]['start'] < .055:
                        continue
                    events[-1]['end'] = min(events[-1]['end'], start*DT)
                if end-start < 3:
                    continue
                confidence = level / (level + gate[begin:end].mean())
                events.append(dict(pitch=int(KEYS[k]), start=round(start*DT, 5),
                                   end=round(min(end*DT, duration), 6),
                                   velocity=int(np.clip(20+95*np.sqrt(level/act.max()), 1, 127)),
                                   confidence=round(float(confidence), 4)))
    return resolve(events, spec, cents, novelty, rms)


def resolve(events, spec, cents, novelty, rms):
    """Check for independent attacks and corroborating partials in context.

    The onset dictionary cannot represent every timbre. A group of simultaneous
    residual peaks at integer multiples of an active bass often comes from one
    string. An independent later attack is not subject to the same veto.
    """
    if not events:
        return []
    freq = partials(cents)
    pos = np.rint(48*np.log2(freq/27.5)).astype(int)
    accepted = []
    impulses = maximum_filter1d(novelty, 9)
    local = maximum_filter1d(novelty, 131)
    for note in sorted(events, key=lambda n: n['start']):
        k = note['pitch']-21
        a, b = (int(round(note[f]/DT)) for f in ('start','end'))
        span = b-a
        if span < 5 and len(rms) > 6:
            continue
        start = min(len(rms)-1, a + min(span//3, 6))
        stop = min(len(rms), a+max(span, 8), a+20)
        mag = np.mean(spec[:, start:stop], axis=1)
        peak = mag.max()
        band = np.r_[maximum_filter1d(mag, 3), 0.]
        partial = band[np.minimum(pos[:, k], len(mag))]
        f = partial[0]
        strength = max(partial)
        if strength < .085 * peak or strength == 0:
            continue
        # Require a resolved local maximum or a coherent missing fundamental
        # with odd partials. An octave below a chord often has only even ones.
        prominent = np.sum(partial > .115 * strength)
        odd = np.sum(partial[2::2] > .14 * strength)
        if f < .035*peak and (k > 20 or partial[1] < .12*strength or odd < 3):
            continue
        if f < .024*peak and partial[1] > .8*peak:
            continue
        if (f < .085*peak or f < .16*strength) and not (prominent >= 4 and odd >= 2):
            continue
        near = band[max(0, pos[0, k]-4):pos[0, k]+5].max()
        if f < .5 * near and odd < 2:
            continue
        if k < 26 and f > .5*strength and f < .9*near and odd < 2:
            continue
        if k < 26 and span < 9 and f < .12*peak:
            continue
        # Reject late fluctuations in the decay if no new local energy arrived.
        if a >= 6:
            before = spec[max(0, k*4-1):k*4+2, max(0,a-10):a-3].max()
            background = np.median(novelty[max(0, a-22):a-3])
            if impulses[a] < max(2.7*background, .11*local[a]) and before > .42*f:
                continue
            if before > .9*f and rms[a] < rms[max(a-10,0):a].max()*1.2:
                continue
        # Compare only notes with nearby attacks, using measured harmonics
        # rather than removing all octaves or adjacent semitones.
        reject = False
        for other in reversed(accepted):
            if note['start'] - other['start'] > .12:
                break
            lower = other['pitch']-21
            if lower >= k:
                continue
            h = np.argmin(abs(pos[:, lower]-pos[0,k]))
            if h == 0 or abs(pos[h,lower]-pos[0,k]) > 2:
                if lower < 23 and abs(freq[0,k]/freq[0,lower] - round(
                        freq[0,k]/freq[0,lower])) < .22 and 12 < freq[0,k]/freq[0,lower] < 21:
                    reject = True
                    break
                continue
            base = band[np.minimum(pos[:,lower],len(mag))]
            independent = (base[0] > .60*f and f > .92*base[0] and
                           partial[1] > .22*f and partial[2] > .13*f)
            if h == 1 and independent:
                continue
            if h > 1 and f > .86*base.max() and partial[1] > .32*f and base[0] > .65*f:
                continue
            if f <= 1.03 * base.max():
                reject = True
                break
        if not reject:
            accepted.append(note)
    return accepted


def infer_pedal(notes, duration):
    """Infer likely CC64 regions from several overlapping, decaying cohorts.

    Without sensors key-up and damped string release are not identifiable.
    Treat this as a conservative suggestion, never extend a key to fill a gap.
    """
    size = int(np.ceil(duration / DT)) + 1
    held = np.zeros(size, int)
    late = np.zeros(size, int)
    attacks = np.zeros(size, int)
    for note in notes:
        a, b = [int(round(note[key]/DT)) for key in ('start','end')]
        held[a:b] += 1
        late[a+38:b] += 1
        attacks[a:a+22] += 1
    likely = (held >= 5) & (late >= 2) & (attacks > 0)
    regions = []
    for i, j in runs(binary_closing(likely, structure=np.ones(24))):
        if j-i < 8:
            continue
        a = max(0, i-16)
        b = j
        while b < min(size, j+110) and held[b] >= 3:
            b += 1
        if b-a < 25:
            continue
        if regions and a*DT <= regions[-1]['end']+.06:
            regions[-1]['end'] = min(duration, b*DT)
        else:
            regions.append(dict(start=a*DT, end=min(duration, b*DT)))
    return regions
