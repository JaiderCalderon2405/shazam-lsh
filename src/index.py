"""Índice de canciones: ventanas de huellas -> firmas MinHash -> LSH."""
import time
from dataclasses import dataclass, field

import numpy as np

from .fingerprint import FRAMES_PER_SEC, fingerprints
from .minhash_lsh import LSHIndex, MinHasher, jaccard

WIN_SEC = 5.0   # longitud de ventana indexada
HOP_SEC = 1.0   # salto entre ventanas


def window_sets(hashes, times, win_sec=WIN_SEC, hop_sec=HOP_SEC):
    """Agrupa los hashes por ventana temporal (según el tiempo del ancla)."""
    W, Hp = int(win_sec * FRAMES_PER_SEC), int(hop_sec * FRAMES_PER_SEC)
    if len(times) == 0:
        return []
    last = max(int(times.max()) - W + 1, 0)
    out = []
    for s in range(0, last + 1, Hp):
        m = (times >= s) & (times < s + W)
        out.append((s / FRAMES_PER_SEC, np.unique(hashes[m])))
    return out


@dataclass
class Match:
    song: str | None
    score: float
    offset_sec: float | None
    n_candidates: int
    seconds: float
    ranking: list = field(default_factory=list)


class SongIndex:
    def __init__(self, num_perm=256, b=128, r=2, seed=0):
        assert b * r <= num_perm
        self.mh = MinHasher(num_perm, seed)
        self.b, self.r = b, r
        self.lsh = LSHIndex(b, r)
        self.win_song, self.win_start, self.win_sets, self.sigs = [], [], [], []

    # ---------------- construcción ----------------
    def add_song(self, name, y):
        H, T = fingerprints(y)
        for start, hs in window_sets(H, T):
            if len(hs) == 0:
                continue
            wid = len(self.win_song)
            sig = self.mh.signature(hs)
            self.win_song.append(name)
            self.win_start.append(start)
            self.win_sets.append(hs)
            self.sigs.append(sig)
            self.lsh.insert(wid, sig[: self.b * self.r])

    def finalize(self):
        self.sig_mat = np.vstack(self.sigs)
        self.win_song_arr = np.array(self.win_song)

    def rebuild_lsh(self, b, r):
        """Re-indexa con otros (b, r) sin recalcular huellas ni firmas."""
        self.b, self.r = b, r
        self.lsh = LSHIndex(b, r)
        for wid, sig in enumerate(self.sigs):
            self.lsh.insert(wid, sig[: b * r])

    def memory_bytes(self):
        sig = self.sig_mat.nbytes
        lsh = self.lsh.n_entries() * 8 + sum(len(t) for t in self.lsh.tables) * 16
        raw = sum(s.nbytes for s in self.win_sets)
        return {"firmas": sig, "tablas_lsh": lsh, "conjuntos_crudos": raw}

    # ---------------- consulta ----------------
    @staticmethod
    def query_sets(y):
        H, T = fingerprints(y)
        subs = [hs for _, hs in window_sets(H, T, hop_sec=2.5)] or [np.unique(H)]
        return [s for s in subs if len(s)] or [np.unique(H)]

    def query(self, y, method="lsh", tau=0.0, sets=None):
        t0 = time.perf_counter()
        sets = sets if sets is not None else self.query_sets(y)
        best = {}  # canción -> (score, offset)
        n_cand = 0
        for qs in sets:
            if method == "brute":  # referencia: Jaccard exacto contra todas las ventanas
                cand = range(len(self.win_sets))
                scores = np.array([jaccard(qs, self.win_sets[w]) for w in cand])
                cand = np.arange(len(self.win_sets))
            else:
                sig = self.mh.signature(qs)
                cand = np.fromiter(self.lsh.query(sig[: self.b * self.r]), dtype=int)
                if len(cand) == 0:
                    continue
                # re-ranking de los candidatos con Jaccard exacto (pocos candidatos -> barato)
                scores = np.array([jaccard(qs, self.win_sets[w]) for w in cand])
            n_cand += len(cand)
            for w, sc in zip(cand, scores):
                s = self.win_song[w]
                if sc > best.get(s, (-1, None))[0]:
                    best[s] = (float(sc), self.win_start[w])
        ranking = sorted(best.items(), key=lambda kv: -kv[1][0])
        dt = time.perf_counter() - t0
        if not ranking or ranking[0][1][0] < tau:
            return Match(None, ranking[0][1][0] if ranking else 0.0, None, n_cand, dt, ranking[:5])
        song, (sc, off) = ranking[0]
        return Match(song, sc, off, n_cand, dt, ranking[:5])
