"""AutoTranscriber 2.2 — offline solo piano transcription."""
from .acoustics import RATE, FREQUENCIES, analyze, load, solve, solve_passages, tuning
from .events import extract, infer_pedal

__version__ = '2.2.0'


def transcribe(audio_path, *, sensitivity=1., cents=None, pedal=True, convolution=True):
    """Decode a WAV/FLAC or another libsndfile input to notes and diagnostics."""
    if not .25 <= sensitivity <= 3.:
        raise ValueError('sensitivity must be between 0.25 and 3')
    if cents is not None and not -100 <= cents <= 100:
        raise ValueError('tuning offset must be between -100 and 100 cents')
    y = load(audio_path)
    duration = len(y) / RATE
    spec, rms, novelty, times = analyze(y)
    if cents is None:
        cents = tuning(spec)
    act, fit = solve_passages(spec, rms, cents, convolution=convolution)
    notes = extract(spec, act, rms, novelty, cents, duration, sensitivity)
    pedals = infer_pedal(notes, duration, activation=act, times=times, rms=rms) if pedal else []
    return dict(notes=notes, pedals=pedals,
                duration=duration, tuning_cents=cents, times=times,
                frequencies=FREQUENCIES, spectrum=spec, reconstruction=fit, activation=act)
