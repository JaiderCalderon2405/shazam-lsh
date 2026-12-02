"""Pruebas unitarias: python -m pytest -q"""
import numpy as np
import pytest

from src.audio import SR, add_noise, synth_song
from src.fingerprint import fingerprints
from src.index import SongIndex
from src.minhash_lsh import LSHIndex, MinHasher, jaccard, lsh_prob


def test_jaccard_caso_manual():
    # A={1,2,3,4}, B={3,4,5}: |A∩B|=2, |A∪B|=5 -> 0.4
    assert jaccard([1, 2, 3, 4], [3, 4, 5]) == pytest.approx(0.4)


def test_lsh_prob_caso_manual():
    # s=0.2, r=2, b=128: 1-(1-0.04)^128 = 0.9946
    assert lsh_prob(0.2, 128, 2) == pytest.approx(1 - 0.96 ** 128)
    assert lsh_prob(0.2, 128, 2) == pytest.approx(0.99457, abs=1e-4)


def test_minhash_estimador_insesgado():
    rng = np.random.default_rng(0)
    U = rng.choice(10**6, 3000, replace=False)
    A, B = U[:2000], U[1000:]          # J = 1000/3000 = 1/3
    mh = MinHasher(1024, seed=1)
    est = (mh.signature(A) == mh.signature(B)).mean()
    # desviación estándar sqrt(J(1-J)/k) ~ 0.0147 -> tolerancia de 4 sigmas
    assert abs(est - 1 / 3) < 0.06


def test_lsh_recupera_identico_y_no_disjunto():
    mh = MinHasher(64, seed=0)
    L = LSHIndex(16, 4)
    L.insert("a", mh.signature(np.arange(100)))
    assert "a" in L.query(mh.signature(np.arange(100)))
    assert "a" not in L.query(mh.signature(np.arange(10**6, 10**6 + 100)))


def test_huellas_invariantes_a_volumen():
    y = synth_song(1, duration=10)
    h1, _ = fingerprints(y)
    h2, _ = fingerprints(0.3 * y)
    assert jaccard(h1, h2) > 0.95


def test_reconoce_clip_con_ruido():
    idx = SongIndex()
    songs = {f"s{i}": synth_song(i, duration=20) for i in range(6)}
    for n, y in songs.items():
        idx.add_song(n, y)
    idx.finalize()
    rng = np.random.default_rng(3)
    y = songs["s4"][7 * SR: 12 * SR]
    m = idx.query(add_noise(y, 10, rng))
    assert m.song == "s4"
    assert abs(m.offset_sec - 7) <= 1.0
