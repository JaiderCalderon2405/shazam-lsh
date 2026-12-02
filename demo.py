"""Demo: reconoce un clip de audio contra la base indexada.

    python demo.py                       # toma un clip aleatorio, le agrega ruido y lo reconoce
    python demo.py --clip grabacion.wav  # reconoce un archivo propio (se convierte a 11 025 Hz mono)
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

from src.audio import SR, add_noise, phone_mic

ROOT = Path(__file__).parent


def load_any(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip")
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.0)
    a = ap.parse_args()
    from experiments.run_experiments import all_names, build_songs, cache_path, get_index
    cache = cache_path(all_names())
    if cache.exists():
        idx = pickle.load(open(cache, "rb"))
    else:  # construye y guarda el índice (canciones reales + sintéticas, ~1 min)
        print("Construyendo el índice por primera vez...")
        songs = build_songs()
        idx = get_index(songs, sorted(songs))
    if a.clip:
        y = load_any(a.clip)
        print(f"Consulta: {a.clip}")
    else:
        from src.audio import load_wav
        rng = np.random.default_rng(a.seed)
        reales = sorted((ROOT / "data" / "real").glob("*.wav"))
        p = reales[rng.integers(len(reales))]
        full = load_wav(p)
        st = int(rng.integers(0, len(full) - 5 * SR))
        y = add_noise(phone_mic(full[st:st + 5 * SR], rng), a.snr, rng)
        print(f"Verdad: {p.stem} @ {st / SR:.1f}s  (celular + ruido {a.snr} dB)")
    m = idx.query(y, tau=a.tau)
    print(f"Resultado: {m.song or 'DESCONOCIDA'}  Jaccard={m.score:.3f}  "
          f"posición≈{m.offset_sec if m.offset_sec is None else round(m.offset_sec, 1)}s  candidatos={m.n_candidates}/{len(idx.win_song)}  "
          f"{m.seconds * 1000:.1f} ms")
    for s, (sc, off) in m.ranking:
        print(f"   {sc:.3f}  {s}  @{off:.0f}s")


if __name__ == "__main__":
    main()
