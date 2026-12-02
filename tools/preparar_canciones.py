"""Convierte sus canciones (mp3, m4a, flac, wav...) al formato de la base: WAV mono 11 025 Hz.

    python tools/preparar_canciones.py RUTA/A/MIS_CANCIONES            # reemplaza data/real
    python tools/preparar_canciones.py RUTA/A/MIS_CANCIONES --agregar  # conserva las actuales
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.audio import SR  # noqa: E402

EXT = {".mp3", ".m4a", ".aac", ".flac", ".wav", ".ogg", ".opus", ".wma"}


def slug(name):
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60] or "cancion"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--agregar", action="store_true", help="no borrar las canciones actuales")
    a = ap.parse_args()
    src = Path(a.carpeta)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXT)
    if not files:
        raise SystemExit(f"No encontré audio en {src}")
    dst = ROOT / "data" / "real"
    dst.mkdir(parents=True, exist_ok=True)
    if not a.agregar:
        for old in dst.glob("*.wav"):
            old.unlink()
    for f in files:
        try:
            y, _ = librosa.load(f, sr=SR, mono=True)
        except Exception as e:  # formato no soportado sin ffmpeg, archivo dañado, etc.
            print(f"  ✗ {f.name}: {e}")
            continue
        out = dst / f"{slug(f.stem)}.wav"
        sf.write(out, y, SR)
        print(f"  ✓ {f.name} -> {out.name} ({len(y) / SR:.0f} s)")
    for old in (ROOT / "results").glob("index_*.pkl"):  # forzar re-indexado
        old.unlink()
    print(f"Listo: {len(list(dst.glob('*.wav')))} canciones en data/real")


if __name__ == "__main__":
    main()
