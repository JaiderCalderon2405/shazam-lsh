"""Carga de audio, generador de canciones sintéticas y degradaciones de consulta."""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

SR = 11025  # frecuencia de muestreo de trabajo (Hz)


def load_wav(path):
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    assert sr == SR, f"{path}: se esperaba {SR} Hz (ver README para convertir)"
    return y


def load_real_songs(folder):
    return {p.stem: load_wav(p) for p in sorted(Path(folder).glob("*.wav"))}


# --------------------------------------------------------------------------
# Canciones sintéticas (distractores reproducibles con semilla)
# --------------------------------------------------------------------------
_MAJOR = [0, 2, 4, 5, 7, 9, 11]
_MINOR = [0, 2, 3, 5, 7, 8, 10]


def _midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _tone(freq, dur, harm, sr=SR):
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(harm)
            if freq * (k + 1) < sr / 2)
    att, rel = min(0.02, dur / 4), min(0.15, dur / 2)
    env = np.ones(n)
    na, nr = int(att * sr), int(rel * sr)
    env[:na] = np.linspace(0, 1, na)
    env[n - nr:] *= np.linspace(1, 0, nr)
    env *= np.exp(-1.5 * t / max(dur, 1e-3))
    return y * env


def synth_song(seed, duration=40.0, sr=SR):
    """Canción sintética: acordes + melodía + bajo + batería, todo aleatorio por semilla."""
    rng = np.random.default_rng(seed)
    n = int(duration * sr)
    out = np.zeros(n + sr)
    bpm = rng.uniform(70, 150)
    beat = 60.0 / bpm
    root = int(rng.integers(45, 58))
    scale = _MAJOR if rng.random() < 0.5 else _MINOR
    prog = rng.choice(7, size=4, replace=True)
    h_lead = rng.uniform(0.1, 1, 8) / np.arange(1, 9) ** rng.uniform(0.5, 2)
    h_pad = rng.uniform(0.1, 1, 5) / np.arange(1, 6) ** 1.5
    nbeats = int(duration / beat)

    def put(sig, t0, gain):
        i = int(t0 * sr)
        j = min(len(out), i + len(sig))
        out[i:j] += gain * sig[: j - i]

    def note(degree, octave):
        return root + 12 * octave + scale[degree % 7] + 12 * (degree // 7)

    for b in range(nbeats):
        t0 = b * beat
        chord = prog[(b // 4) % 4]
        if b % 4 == 0:  # acorde (pad) por compás
            for d in (0, 2, 4):
                put(_tone(_midi_hz(note(chord + d, 0)), 4 * beat, h_pad), t0, 0.12)
        put(_tone(_midi_hz(note(chord, -1)), beat * 0.9, [1, 0.5]), t0, 0.3)  # bajo
        for sub in range(2):  # melodía en corcheas con silencios
            if rng.random() < 0.7:
                deg = chord + int(rng.choice([0, 2, 4, 1, 3, 5, 7]))
                put(_tone(_midi_hz(note(deg, 1)), beat / 2, h_lead), t0 + sub * beat / 2, 0.25)
        # batería
        if b % 2 == 0:
            m = int(0.15 * sr)
            tt = np.arange(m) / sr
            kick = np.sin(2 * np.pi * (50 + 70 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 20)
            put(kick, t0, 0.6)
        else:
            m = int(0.12 * sr)
            put(rng.standard_normal(m) * np.exp(-np.arange(m) / sr * 30), t0, 0.15)
        for sub in range(2):
            m = int(0.03 * sr)
            put(np.diff(rng.standard_normal(m + 1)) * np.exp(-np.arange(m) / sr * 100),
                t0 + sub * beat / 2, 0.05)
    y = out[:n]
    return (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)


# --------------------------------------------------------------------------
# Degradaciones para simular la grabación con un celular
# --------------------------------------------------------------------------
def add_noise(y, snr_db, rng, noise=None):
    """Mezcla ruido (blanco por defecto, o la señal `noise` dada) a la SNR pedida."""
    if snr_db is None:
        return y
    if noise is None:
        noise = rng.standard_normal(len(y))
    else:
        noise = np.resize(noise, len(y))
    p_sig = np.mean(y ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    k = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    return (y + k * noise).astype(np.float32)


def phone_mic(y, rng, sr=SR):
    """Banda telefónica 300–3400 Hz + reverberación corta + ganancia aleatoria."""
    sos = butter(4, [300, 3400], btype="band", fs=sr, output="sos")
    z = sosfilt(sos, y)
    m = int(0.25 * sr)
    ir = rng.standard_normal(m) * np.exp(-np.arange(m) / sr * 25)
    ir[0] = 1.0
    z = fftconvolve(z, ir * 0.3)[: len(y)]
    z *= rng.uniform(0.2, 1.0) / (np.abs(z).max() + 1e-9)
    return z.astype(np.float32)
