"""MinHash + LSH por bandas, implementados desde cero con NumPy."""
from collections import defaultdict

import numpy as np

PRIME = (1 << 31) - 1  # primo de Mersenne para hashing universal


class MinHasher:
    """h_i(x) = (a_i * x + b_i) mod p ;  sig_i(A) = min_{x in A} h_i(x)."""

    def __init__(self, num_perm=128, seed=0):
        rng = np.random.default_rng(seed)
        self.k = num_perm
        self.a = rng.integers(1, PRIME, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, PRIME, size=num_perm, dtype=np.int64)

    def signature(self, items):
        x = np.unique(np.asarray(items, dtype=np.int64)) % PRIME
        if len(x) == 0:
            return np.full(self.k, PRIME, dtype=np.int64)
        # (k, n) en bloques para acotar memoria
        sig = np.full(self.k, PRIME, dtype=np.int64)
        for s in range(0, len(x), 4096):
            blk = x[s:s + 4096]
            h = (self.a[:, None] * blk[None, :] + self.b[:, None]) % PRIME
            sig = np.minimum(sig, h.min(axis=1))
        return sig


def jaccard(a, b):
    a, b = np.unique(a), np.unique(b)
    if len(a) == 0 and len(b) == 0:
        return 1.0
    inter = len(np.intersect1d(a, b, assume_unique=True))
    return inter / (len(a) + len(b) - inter)


def lsh_prob(s, b, r):
    """P[candidato] = 1 - (1 - s^r)^b."""
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b


class LSHIndex:
    """b bandas de r filas; dos firmas son candidatas si coinciden en alguna banda."""

    def __init__(self, b, r):
        self.b, self.r = b, r
        self.tables = [defaultdict(list) for _ in range(b)]

    def _keys(self, sig):
        # clave = bytes de la banda (determinista entre procesos, a diferencia de hash())
        return [sig[i * self.r:(i + 1) * self.r].tobytes() for i in range(self.b)]

    def insert(self, key, sig):
        for t, k in zip(self.tables, self._keys(sig)):
            t[k].append(key)

    def query(self, sig):
        out = set()
        for t, k in zip(self.tables, self._keys(sig)):
            out.update(t.get(k, ()))
        return out

    def n_entries(self):
        return sum(len(v) for t in self.tables for v in t.values())
