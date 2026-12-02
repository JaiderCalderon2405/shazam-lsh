# Shazam-LSH: reconocimiento de música con MinHash + LSH

Proyecto final, Lógica y Representación III (UdeA). Temática: **búsqueda aproximada de vecinos cercanos (ANN)**.

Dado un clip corto con ruido (por ejemplo, de 5 s grabado con un celular), el sistema identifica la canción y en qué parte de ella está:

1. **Huellas** (`src/fingerprint.py`): se calcula el espectrograma (STFT de 1024 muestras con salto de 256 a 11 025 Hz), se toman los picos locales (la "constelación") y se forman pares de picos con el hash `(f1, f2, Δt)` de 24 bits ([Wang, 2003]).
2. **Ventanas** (`src/index.py`): cada canción se parte en ventanas de 5 s con salto de 1 s. Cada ventana es un *conjunto* de hashes.
3. **MinHash** (`src/minhash_lsh.py`): firma de k = 256 funciones `(a·x+b) mod (2^31−1)`. Se cumple P[sig_i(A) = sig_i(B)] = J(A, B).
4. **LSH por bandas**: b = 128 bandas de r = 2 filas. Una ventana es candidata si coincide en al menos una banda, con probabilidad 1−(1−s^r)^b.
5. **Re-ranking**: se calcula el Jaccard exacto solo para los candidatos. La consulta se rechaza como "desconocida" si el mejor valor es menor que τ.

## Reproducir

```bash
pip install -r requirements.txt
# 1) Copie sus canciones (mp3/m4a/wav) a mis_canciones/ y conviértalas:
python tools/preparar_canciones.py mis_canciones
python -m pytest -q                       # 6 pruebas unitarias
python demo.py                            # clip aleatorio con efecto de celular + ruido
python demo.py --clip mi_grabacion.wav    # su propia grabación
python -m experiments.run_experiments     # ~1 h (un solo núcleo); genera results/ y figures/
```

## Datos

- `data/real/`: 5 canciones del grupo (Arcángel, Aventura, J Álvarez, Romeo Santos y una más), convertidas a WAV mono de 11 025 Hz con `tools/preparar_canciones.py`. **No se suben al repositorio** (derechos de autor; ver `.gitignore`).
- 287 canciones sintéticas generadas con semilla (`src/audio.py::synth_song`) como distractores reproducibles.
- 40 canciones sintéticas fuera de la base (semillas ≥ 10 000) para medir el rechazo.

## Estructura

```
src/            audio.py  fingerprint.py  minhash_lsh.py  index.py
experiments/    run_experiments.py   (E1 exactitud, E2 curva S, E3 duración, E4 rechazo, E5 escalabilidad)
tests/          test_core.py
results/        CSV + resumen.json
figures/        f1..f4 .png
```

## Referencias

- Wang, A. (2003). *An Industrial-Strength Audio Search Algorithm*. ISMIR.
- Broder, A. (1997). *On the resemblance and containment of documents*.
- Leskovec, Rajaraman y Ullman. *Mining of Massive Datasets*, cap. 3.
- McFee et al. *librosa* (procesamiento de audio).
