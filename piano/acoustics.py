"""Offline multiresolution piano analysis. No fitted weights or checkpoints."""
from math import gcd

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
import soundfile as sf

RATE = 24000
HOP = 240
KEYS = np.arange(21, 109)
BINS = 4  # bins per semitone
FREQUENCIES = 27.5 * 2.0 ** (np.arange(405) / (12 * BINS))
WINDOWS = np.select([FREQUENCIES < 86, FREQUENCIES < 172, FREQUENCIES < 344,
                     FREQUENCIES < 688, FREQUENCIES < 1376],
                    [16384, 8192, 4096, 2048, 1024], 512)


def load(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected nonempty, finite audio")
    # Prefer the most energetic channel if the mono sum nearly cancels.
    y = audio.mean(axis=1)
    power = np.mean(audio ** 2, axis=0)
    if np.mean(y ** 2) < power.max() * .05:
        y = audio[:, power.argmax()].copy()
    y -= np.mean(y, dtype=np.float64)
    if rate != RATE:
        common = gcd(rate, RATE)
        y = resample_poly(y, RATE // common, rate // common)
    peak = np.max(np.abs(y))
    if peak < 1.e-6:
        return np.zeros_like(y)
    return y / peak


def analyze(y):
    """Sample overlapping Hann spectra at the same instants on a log frequency axis."""
    offsets = np.arange(0, len(y), HOP)
    spec = np.empty((len(FREQUENCIES), len(offsets)), np.float32)
    # A separate short-window observation provides accurate onset anchors.
    rms = np.empty(len(offsets), np.float32)
    transient = np.empty((len(offsets), 129), np.float32)
    for size in np.unique(WINDOWS):
        idx = np.flatnonzero(WINDOWS == size)
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(y, size // 2), size)[::HOP][:len(offsets)]
        hann = np.hanning(size).astype(np.float32)
        bins = FREQUENCIES[idx] * (2 * size / RATE)
        lo = bins.astype(int)
        frac = (bins - lo).astype(np.float32)
        for i in range(0, len(offsets), 96):
            s = slice(i, i + 96)
            block = windows[s]
            mag = np.abs(rfft(block * hann, n=2 * size)) * (4 / size)
            spec[idx, s] = (mag[:, lo] * (1 - frac) + mag[:, lo + 1] * frac).T
            if size == 512:
                rms[s] = np.sqrt(np.mean(block ** 2, axis=1))
                transient[s] = mag[:, :516:4]
    novelty = np.maximum(0, np.diff(np.sqrt(transient), axis=0,
                                    prepend=np.zeros_like(transient[:1]))).sum(axis=1)
    return spec, rms, novelty, offsets / RATE


def tuning(spec):
    """Circular mean of sub-bin peak detuning, weighted toward midrange fundamentals."""
    band = spec[80:268, ::3]
    # Hammer noise below an isolated treble note is a poor tuning reference.
    if band.max() < .55 * spec[268:].max():
        return 0.
    mid = band[1:-1]
    rows, cols = np.nonzero((mid > band[:-2]) & (mid >= band[2:]) &
                            (mid > max(1.e-8, spec.max() * .035)))
    if not len(rows):
        return 0.
    left, center, right = (band[rows + k, cols] for k in range(3))
    sub = .5 * (right-left) / (2*center-left-right + 1.e-12)
    phase = (rows + 1 + sub) * 2 * np.pi / BINS
    vector = np.sum(center * np.exp(1j * phase)) / center.sum()
    return float(np.angle(vector) * 50 / np.pi) if abs(vector) > .22 else 0.


def partials(cents):
    # Stiff-string dispersion, normalized to the measured first partial.
    # Gradual treble stretch. Limit it to roughly one spectral bin to
    # accommodate both stretched acoustic and equal-tempered digital pianos.
    stretch = .28 * np.clip((KEYS - 84) / 24, 0., 1.)
    f1 = 440. * 2 ** ((KEYS - 69 + cents / 100 + stretch) / 12)
    b = .00012 + .00020 * 2 ** ((KEYS - 65) / 9) + .00012 * 2 ** ((35 - KEYS) / 9)
    h = np.arange(1, 13)[:, None]
    return f1 * h * np.sqrt((1 + b * h ** 2) / (1 + b))


def templates(cents):
    """Columns for piano hammer attacks and darker tails with faster upper-partial decay."""
    freq = partials(cents)
    result = []
    for decay in (0., 1.):
        atom = np.zeros((len(FREQUENCIES), len(KEYS)))
        for h, center in enumerate(freq, 1):
            width = np.hypot(.68 * RATE / WINDOWS[:, None], center * (.007 + .00055*h))
            profile = np.exp(-.5 * ((FREQUENCIES[:, None] - center) / width) ** 2)
            # A low key can radiate substantially more energy above the fundamental.
            bass = np.clip((60 - KEYS) / 30, 0., 1.)
            w = (1 / h ** (.99 - .57*bass)) * np.exp(-.12 * (h-1) * decay)
            if h == 1:
                w *= 1 - .72 * bass
            atom += profile * w
        result.append((atom / np.linalg.norm(atom, axis=0)).astype(np.float32))
    return result


def _tail(x, adjoint=False):
    # A causal, finite decaying kernel and its transpose, without wrap-around.
    out = np.zeros_like(x)
    for delay, wt in ((1, .26), (2, .16), (3, .09), (4, .05)):
        if adjoint:
            out[:, :-delay] += wt * x[:, delay:]
        else:
            out[:, delay:] += wt * x[:, :-delay]
    return out


def solve(spec, cents, iterations=24, convolution=True):
    """Nonnegative FISTA with L1 activity and squared first differences.

    The attack and delayed paths have unit combined temporal gain. The bound uses
    ||k||_1 and the path-graph Laplacian bound 4. Overlap guards avoid
    independently restarting temporal optimization at visible chunk edges.
    """
    attack, tail = templates(cents)
    # Keep an immediate path for soft attacks and rapid changes of voicing.
    # Scale the delayed path, its adjoint and the diagnostic fit together.
    if convolution:
        tail *= .5
        attack *= .72
        cross = attack.T @ tail
        delayed_gram = tail.T @ tail
    gram = attack.T @ attack
    norm = np.sqrt(np.linalg.eigvalsh(gram)[-1])
    if convolution:
        norm += .56 * np.sqrt(np.linalg.eigvalsh(delayed_gram)[-1])
    smooth = .05
    lip = float(norm**2 + 4*smooth)
    act = np.zeros((88, spec.shape[1]), np.float32)
    fit = np.zeros_like(spec)
    peak = spec.max()
    if peak == 0:
        return act, fit
    for i in range(0, spec.shape[1], 1200):
        start = max(0, i-32)
        block = spec[:, start:i+1232]
        linear = attack.T @ block
        if convolution:
            linear += _tail(tail.T @ block, True)
        lam = .044 * block.max(axis=0) + .0017 * peak
        x = z = np.zeros_like(linear)
        for step in range(iterations):
            grad = gram @ z
            if convolution:
                delayed = _tail(z)
                grad += cross @ delayed
                grad += _tail(cross.T @ z + delayed_gram @ delayed, True)
            diff = smooth * np.diff(z, axis=1)
            grad[:, :-1] -= diff
            grad[:, 1:] += diff
            new = np.maximum(0., z - (grad - linear + lam) / lip)
            z = new + (step / (step + 3.)) * (new - x)
            x = new
        a = slice(i-start, i-start+1200)
        act[:, i:i+1200] = x[:, a]
        fit[:, i:i+1200] = attack @ x[:, a]
        if convolution:
            fit[:, i:i+1200] += tail @ _tail(x)[:, a]
    return act, fit


def solve_passages(spec, rms, cents, convolution=True):
    """Crossfade two nonnegative fits using only the local acoustic context.

    At an attack after silence use the static fit. Once energy has persisted
    continuously for 350 ms, give more weight to the decaying templates.
    Crossfade the reconstructed spectra with exactly the same weights.
    """
    if not convolution or not rms.max():
        return solve(spec, cents, convolution=False)
    quietest = minimum_filter1d(rms, 35, origin=17, mode='constant')
    held = quietest > .018 * maximum_filter1d(rms, 75)
    weights = uniform_filter1d(held.astype(np.float32), 11)
    act, fit = solve(spec, cents, convolution=False)
    if weights.any():
        dynamic, delayed = solve(spec, cents)
        for out, other in ((act, dynamic), (fit, delayed)):
            out *= 1 - weights
            other *= weights
            out += other
    return act, fit
