"""Huellas acústicas estilo Shazam (Wang, 2003): constelación de picos -> pares hash."""
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft

from .audio import SR

N_FFT = 1024          # ventana STFT (~93 ms)
HOP = 256             # salto (~23 ms por frame)
FRAMES_PER_SEC = SR / HOP
NEIGH = (15, 15)      # vecindario (freq, tiempo) para máximo local
PEAKS_PER_SEC = 30    # densidad máxima de picos
FAN_OUT = 5           # pares por ancla
DT_MIN, DT_MAX = 1, 32   # zona objetivo en frames
DF_MAX = 96              # |f2 - f1| máximo en bins
F_Q = 4               # cuantización de frecuencia (bins)
DT_Q = 4              # cuantización de Δt (frames)


def spectrogram(y):
    _, _, Z = stft(y, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    return 20 * np.log10(np.abs(Z) + 1e-6)  # (freq, tiempo) en dB


def find_peaks(S):
    """Máximos locales 2D; se conservan los PEAKS_PER_SEC más fuertes por segundo."""
    local = (S == maximum_filter(S, size=NEIGH)) & (S > S.max() - 70)
    local[:3, :] = False  # descartar DC / muy graves
    f, t = np.nonzero(local)
    amp = S[f, t]
    keep = []
    sec = (t // FRAMES_PER_SEC).astype(int)
    for s in np.unique(sec):
        idx = np.nonzero(sec == s)[0]
        keep.extend(idx[np.argsort(-amp[idx])[:PEAKS_PER_SEC]])
    keep = np.array(sorted(keep, key=lambda i: (t[i], f[i])), dtype=int)
    if len(keep) == 0:
        return np.zeros((0, 2), dtype=int)
    return np.stack([t[keep], f[keep]], axis=1)  # (tiempo, frecuencia)


def pack(f1, f2, dt):
    """hash de 24 bits = f1(9) | f2(9) | dt(6) tras cuantizar frecuencias."""
    return ((f1 // F_Q).astype(np.int64) << 15) | ((f2 // F_Q).astype(np.int64) << 6) | (dt // DT_Q)


def fingerprints(y):
    """Devuelve (hashes, t_ancla) como arreglos int64 alineados."""
    P = find_peaks(spectrogram(y))
    H, T = [], []
    for i in range(len(P)):
        t1, f1 = P[i]
        cnt = 0
        for j in range(i + 1, len(P)):
            t2, f2 = P[j]
            dt = t2 - t1
            if dt > DT_MAX:
                break
            if dt < DT_MIN or abs(f2 - f1) > DF_MAX:
                continue
            H.append(pack(np.int64(f1), np.int64(f2), dt))
            T.append(t1)
            cnt += 1
            if cnt == FAN_OUT:
                break
    return np.array(H, dtype=np.int64), np.array(T, dtype=np.int64)
