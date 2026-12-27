"""Pitch-specific attack, release and optional sustain inference."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d, binary_closing
from scipy.signal import find_peaks

from .pedal import infer_pedal
from .acoustics import FREQUENCIES, KEYS, HOP, RATE, WINDOWS, partials, solve

DT = HOP / RATE


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def evidence(spec, act, cents):
    """Test solutions against measured partials, including weak bass fundamentals."""
    index = _positions(cents)[:8]
    pad = np.vstack([maximum_filter1d(spec, 3, axis=0), np.zeros_like(spec[:1])])
    value = pad[np.minimum(index, len(spec))]
    strength = np.max(value, axis=0)
    supported = np.sum(value > .135 * strength, axis=0)
    signal = (value[0] > .20 * strength) | (
        (supported >= 3) & (value[0] + value[1] > .14 * strength))
    # Higher partials left after a fixed dictionary fit can masquerade as notes.
    # Keep evidence of a separate attack or a substantial independent component.
    quality = act.copy()
    for step in (12, 19, 24, 28, 31, 34, 36):
        lower = act[:-step]
        ratio = .68 if step == 12 else .48
        # A subharmonic fit without a supported fundamental should not
        # get to suppress the true pitch one or more octaves above it.
        lower_supported = signal[:-step] & (value[0, :-step] > .07*strength[:-step])
        small = (act[step:] < lower * ratio) & lower_supported
        quality[step:] = np.where(small, np.minimum(quality[step:], act[step:] * .18),
                                  quality[step:])
    return quality * signal


def _recover(events, spec, act, anchors, novelty, cents, gate, sounding, rms):
    """Look for quiet new attacks under the decay of an earlier chord.

    Use positive spectral growth only during a continuous passage. Near a
    strong bass attack the selective test is unreliable (many upper partials).
    Boolean lookup tables keep the cost linear in recording length.
    """
    pos = _positions(cents)
    blocked = np.zeros_like(act, dtype=bool)
    recent = np.zeros_like(act, dtype=bool)
    bass_attack = np.zeros_like(sounding)
    scale = act.max()

    def register(note):
        a, b = (round(note[key]/DT) for key in ('start', 'end'))
        k = note['pitch']-21
        blocked[k, max(0, a-19):max(a+20, b)] = True
        recent[k, max(0, a-16):a+17] = True
        if k < 23:
            bass_attack[max(0, a-11):a+12] = True

    for note in events:
        register(note)
    for a in anchors:
        if (a < 12 or a+7 >= len(novelty) or bass_attack[a] or
                not sounding[a-10:a+5].all() or
                rms[a-10:a-5].mean() < .095*rms[a:a+5].mean()):
            continue
        if (novelty[a] < 3 * np.median(novelty[a-10:a-2]) or
                novelty[a] < .36 * novelty[max(0,a-55):a+55].max()):
            continue
        after = spec[:, a+2:a+12].mean(axis=1)
        before = spec[:, a-10:a-3].mean(axis=1)
        new = np.maximum(0, after - before)
        peak = new.max()
        if not peak or min(peak, before.max()) < .18 * after.max():
            continue
        pad = np.r_[maximum_filter1d(new, 3), 0.]
        f, h2, h3, h4 = pad[np.minimum(pos[:4], len(new))]
        level = act[:, a:a+11].max(axis=1)
        # Seek a distinct fundamental in the treble, or three consecutive
        # growing partials for a weak-fundamental bass.
        bright = ((KEYS >= 57) & (level > .34*gate[a]) &
                  (f > .105*peak) & (f > .55 * after[pos[0]]) &
                  (f > .99*maximum_filter1d(new, 5)[pos[0]]) &
                  (f > .64*maximum_filter1d(new, 9)[pos[0]]))
        bass = ((h2 > .13*peak) & (h3 > .12*peak) & (h4 > .07*peak) &
                (f > .025*peak) & (KEYS < 64) & (KEYS >= 41) & (level > .65*gate[a]))
        for k in np.flatnonzero((bright | bass) & ~blocked[:, a]):
            if f[k] < .24*peak and h2[k] < .20*peak and level[k] < .60*gate[a]:
                continue
            if np.any(abs(pos[1:, recent[:, a]] - pos[0, k]) <= 2):
                continue
            curve = act[k, a:a+200]
            keep = (curve > max(.24*level[k], .22*gate[a])) & sounding[a:a+200]
            if keep[:12].sum() < 6:
                continue
            gaps = np.flatnonzero(~_close(keep))
            gaps = gaps[gaps > np.argmax(curve[:10])]
            stop = int(a) + (int(gaps[0]) if len(gaps) else len(curve))
            if stop-a < 7:
                continue
            note = dict(pitch=int(KEYS[k]), start=round(int(a)*DT, 5), end=round(stop*DT, 5),
                        confidence=round(float(level[k]/(level[k]+gate[a])), 4),
                        velocity=int(20+95*np.sqrt(level[k]/scale)))
            register(note)
            events.append(note)


def _join_decay(events, spec, cents):
    """A new chord can change the fit without striking an existing key.

    Merge adjacent pieces only if the measured partials are all fading.
    A growing weaker partial is sufficient to preserve a soft restrike.
    """
    pos = _positions(cents)
    previous = {}
    kept = []
    for note in sorted(events, key=lambda n: (n['start'], n['pitch'])):
        pitch = note['pitch']
        old = previous.get(pitch)
        a = round(note['start']/DT)
        if old and note['start'] <= old['end']+.04 and a >= 9 and a+3 < spec.shape[1]:
            bins = pos[:5, pitch-21]
            bins = bins[bins < len(spec)]
            index = np.clip(bins[:, None] + np.arange(-1, 2), 0, len(spec)-1)
            band = spec[index, a-9:a+8].max(axis=1)
            before = band[:, :7].mean(axis=1)
            after = band[:, 11:].mean(axis=1)
            if (np.linalg.norm(after) <= np.linalg.norm(before) and
                    np.all(after <= 1.1*before + .04*before.max())):
                old['end'] = max(old['end'], note['end'])
                continue
        kept.append(note)
        previous[pitch] = note
    return kept


def _releases(events, act, sounding, duration):
    """Track each note's own decay below the attack threshold, up to a restrike."""
    next_onset = {}
    floor = .004*act.max()
    for note in reversed(events):
        k = note['pitch'] - 21
        a = round(note['start']/DT)
        b = round(note['end']/DT)
        limit = next_onset.get(k, len(sounding))
        next_onset[k] = a
        b = min(b, limit)
        end = min(limit, b+100)
        if a < b < end:
            threshold = max(.16 * act[k, a:b].max(), floor)
            keep = (act[k, b:end] > threshold) & sounding[b:end]
            # Stop at three consecutive quiet frames. Padding also prevents
            # extension beyond the last supported frame.
            gaps = np.convolve(np.r_[~keep, True, True, True], np.ones(3), 'valid')
            b += int(np.flatnonzero(gaps >= 3)[0])
        note['end'] = round(min(b*DT, duration), 6)
    return events


def _positions(cents):
    # Flattened tuning can put A0 below the measured grid. Never wrap around
    # and read energy from the top of the spectrum.
    return np.maximum(0, np.rint(48*np.log2(partials(cents)/FREQUENCIES[0])).astype(int))


def _close(candidate):
    # Zero padding preserves true boundary runs without filling an unrelated
    # short gap at the beginning/end of a recording.
    return binary_closing(np.pad(candidate, 4), structure=np.ones(4))[4:-4]


def _pace(novelty):
    """Estimate local attack density, counting block chords as one strike."""
    # Require a transient above its neighbors. Smooth the count to avoid
    # switching modes around the ends of a run or a short pause.
    background = uniform_filter1d(novelty, 41)
    peak = maximum_filter1d(novelty, 101)
    anchors, _ = find_peaks(novelty, distance=7,
                            height=np.maximum(1.55*background, .15*peak))
    hits = np.zeros_like(novelty, dtype=np.float32)
    hits[anchors] = 1.
    count = uniform_filter1d(hits, 151, mode='constant') * 151
    # Isolated chords and room reflections should not enable the dense
    # decoder. Require sustained activity above four attacks per second.
    return uniform_filter1d(np.clip((count-6)/2, 0., 1.), 31)


def _rise(x, lag=13):
    """Positive change of the smoothed envelope, without circular wrap."""
    smooth = uniform_filter1d(x, 5, axis=1)
    out = np.zeros_like(x)
    out[:, lag:] = np.maximum(smooth[:, lag:] - smooth[:, :-lag], 0.)
    return out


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
    whitened = spec * np.sqrt(WINDOWS[:, None].astype(np.float32)) + 1e-10
    flatness = np.exp(np.mean(np.log(whitened), axis=0)) / whitened.mean(axis=0)
    sounding &= flatness < .72
    # In a rapid passage, a held string can be louder than the next
    # hammer strike. Accentuate positive growth without changing the
    # physical activation used for reconstruction and pedal estimation.
    pace = _pace(novelty)
    growth = _rise(act)
    if pace.max() > .45:
        # A rise in the fit can be caused by a neighboring key stopping.
        # Cross-check it against a second fit of the actual spectral change.
        delta = solve(_rise(spec), cents, convolution=False)[0]
        joint = .5 * (growth + delta)
        del delta
    else:
        joint = growth
    act = act + 1.45 * joint * pace
    energy = maximum_filter1d(act.max(axis=0), 11)
    local = maximum_filter1d(energy, 81)
    gate = np.maximum(.008 * act.max(), .027 * local + .087 * energy) / sensitivity
    # Raising growth alone also amplifies spurious peaks in reverberant
    # passages. Raise the activity floor gradually with the same envelope.
    gate /= 1 - .16 * pace
    curves = uniform_filter1d(evidence(spec, act, cents), 3, axis=1)
    anchors, _ = find_peaks(np.r_[0, novelty, 0], distance=5,
                            height=.045 * maximum_filter1d(np.r_[0, novelty, 0], 85))
    anchors = anchors - 1
    anchors = anchors[novelty[anchors] > .012 * novelty.max()]
    scale = act.max()
    events = []
    for k, curve in enumerate(curves):
        if curve.max() < gate.min():
            continue
        candidate = (curve >= gate) & sounding
        active = _close(candidate) & sounding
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
                nearby = anchors[(anchors >= begin-7) &
                                 (anchors <= min(end-2, begin + (11 if k < 36 else 5)))]
                start = begin
                if len(nearby):
                    start = int(nearby[np.argmax(novelty[nearby] / (3+abs(nearby-begin)))])
                start = max(start, first-7, 0)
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
                                   velocity=int(np.clip(20+95*np.sqrt(level/scale), 1, 127)),
                                   confidence=round(float(confidence), 4)))
    notes = resolve(events, spec, cents, novelty, rms, pace, joint)
    _recover(notes, spec, act, anchors, novelty, cents, gate, sounding, rms)
    return _releases(_join_decay(notes, spec, cents), act, sounding, duration)


def resolve(events, spec, cents, novelty, rms, pace, growth):
    """Check for independent attacks and corroborating partials in context.

    The onset dictionary cannot represent every timbre. A group of simultaneous
    residual peaks at integer multiples of an active bass often comes from one
    string. An independent later attack is not subject to the same veto.
    """
    if not events:
        return []
    freq = partials(cents)
    pos = _positions(cents)
    accepted = []
    strongest = maximum_filter1d(growth.max(axis=0), 17)
    impulses = maximum_filter1d(novelty, 9)
    local = maximum_filter1d(novelty, 131)
    for note in sorted(events, key=lambda n: n['start']):
        k = note['pitch']-21
        a, b = (int(round(note[f]/DT)) for f in ('start','end'))
        span = b-a
        if span < 5 and len(rms) > 6:
            continue
        # Shorten the comparison window when subsequent notes are
        # close enough to contaminate the previous note's partials.
        fast = pace[a] > .45
        start = min(len(rms)-1, a + min(span//3, 3 if fast else 6))
        stop = min(len(rms), a+max(span, 8), a+(11 if fast else 20))
        mag = np.mean(spec[:, start:stop], axis=1)
        if fast and a >= 9:
            # Attenuate the preceding chord, preserving common partials.
            mag = np.maximum(0, mag - 0.75 * spec[:, a-9:a-2].mean(axis=1))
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
        # Bass strings can have a barely audible fundamental. Require
        # consecutive partials, in particular the third, to resolve an octave.
        bass = (k < 37 and f > .017*peak and partial[1] > .25*strength and
                partial[2] > .23*strength and partial[3] > .13*strength)
        if k >= 24 and f > .16 * strength:
            center = pos[0,k]
            if f < max(mag[center-2], mag[center+2]) and f < .94*mag[center-4:center+5].max():
                continue
        if k < 26 and f < .04*peak and partial[1] > .40*peak and partial[3] > .6*peak:
            continue
        if not bass and f < .035*peak and (k > 20 or partial[1] < .12*strength or odd < 3):
            continue
        if not bass and f < .024*peak and partial[1] > .8*peak:
            continue
        if not bass and (f < .085*peak or f < .16*strength) and not (prominent >= 4 and odd >= 2):
            continue
        near = band[max(0, pos[0, k]-4):pos[0, k]+5].max()
        if not bass and f < .5 * near and odd < 2:
            continue
        # In the undamped treble the hammer can excite many short, broad
        # low-frequency resonances. Test their persistence after the impact.
        if k < 73 and mag[300:].max() > mag[:295].max():
            late = spec[:, a+12:min(a+24, len(rms))]
            if late.size and late[max(0, pos[0,k]-1):pos[0,k]+2].mean(axis=1).max() < .40*peak:
                continue
        if k < 26 and f > .5*strength and f < .9*near and odd < 2:
            continue
        if k >= 29 and f < .095 * strength:
            continue
        if k < 26 and span < 9 and f < .12*peak:
            continue
        # Reject late fluctuations in the decay if no new local energy arrived.
        fresh = fast and growth[k, a:a+9].max() > 0.25 * strongest[a]
        if a >= 6 and not fresh:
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
            if note['start'] - other['start'] > (.06 if fast else .12):
                break
            lower = other['pitch']-21
            if lower == k-1 and note['start'] - other['start'] < .05:
                if mag[pos[0,k]] < .72 * mag[pos[0,lower]]:
                    reject = True
                    break
            if lower >= k:
                continue
            h = np.argmin(abs(pos[:, lower]-pos[0,k]))
            if h == 0 or abs(pos[h,lower]-pos[0,k]) > 2:
                ratio = freq[0,k]/freq[0,lower]
                if (lower < 23 and 12 < ratio < 25 and
                        f < 1.03 * band[pos[:8,lower]].max() and
                        (abs(ratio - round(ratio)) < .45 or partial[1] < .12*f)):
                    reject = True
                    break
                continue
            base = band[np.minimum(pos[:,lower],len(mag))]
            independent = (base[0] > .60*f and f > .92*base[0] and
                           partial[1] > .22*f and partial[2] > .13*f)
            series = (partial[1] > .32*f and partial[2] > .15*f and partial[3] > .10*f)
            if h == 1 and (independent or (.48*f < base[0] <= f and series)):
                continue
            if (h > 1 and f > .86*base.max() and partial[1] > .32*f and
                    (base[0] > .65*f or (h <= 3 and base[0] > .45*f and series))):
                continue
            # Compare high-order coincidences against the lower four
            # partials only, except on deep bass with a strong upper spectrum.
            support = base[:4] if h >= 4 and lower >= 23 else base
            if f <= 1.03 * support.max():
                reject = True
                break
        if not reject:
            accepted.append(note)
    return accepted
