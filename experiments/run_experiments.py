"""Experimentos del informe. Uso:  python -m experiments.run_experiments
Genera results/*.csv y figures/*.png. Todo es determinista (semillas fijas)."""
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audio import SR, add_noise, load_real_songs, phone_mic, synth_song
from src.index import SongIndex
from src.minhash_lsh import LSHIndex, jaccard, lsh_prob

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

N_SYNTH = 287             # canciones sintéticas de relleno (base = reales + sintéticas)
N_UNKNOWN = 40            # canciones fuera de la base (para rechazo)
K, B, R = 256, 128, 2     # configuración elegida
CONFIGS = [(128, 2), (64, 2), (85, 3), (64, 4)]
CLIP = 5.0
N_Q = 200                 # consultas por condición
C_LSH, C_BRUTE, C_GRIS = "#2a6fdb", "#e0663a", "#888888"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})


def build_songs():
    songs = load_real_songs(ROOT / "data" / "real")
    for i in range(N_SYNTH):
        songs[f"synth_{i:03d}"] = synth_song(i, duration=float(30 + (i % 4) * 10))
    return songs


def cache_path(names):
    """El nombre del caché depende de la lista de canciones: si cambian, se re-indexa."""
    import hashlib
    h = hashlib.md5("|".join(sorted(names)).encode()).hexdigest()[:8]
    return RES / f"index_{len(names)}_{h}.pkl"


def all_names():
    real = [p.stem for p in (ROOT / "data" / "real").glob("*.wav")]
    return sorted(real + [f"synth_{i:03d}" for i in range(N_SYNTH)])


def get_index(songs, names):
    cache = cache_path(names)
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    t0 = time.perf_counter()
    idx = SongIndex(K, B, R)
    for n in names:
        idx.add_song(n, songs[n])
    idx.finalize()
    idx.build_seconds = time.perf_counter() - t0
    pickle.dump(idx, open(cache, "wb"))
    return idx


def degrade(y, cond, rng, songs, names):
    if cond == "limpio":
        return y
    if cond.startswith("ruido"):
        return add_noise(y, float(cond.split("_")[1]), rng)
    if cond == "celular":  # micrófono de celular + ruido ambiente 10 dB
        return add_noise(phone_mic(y, rng), 10, rng)
    if cond == "conversacion":  # otra canción de fondo a 5 dB (interferencia)
        other = songs[names[rng.integers(len(names))]]
        st = rng.integers(0, len(other) - len(y))
        return add_noise(y, 5, rng, noise=other[st:st + len(y)])
    raise ValueError(cond)


def sample_clip(y, dur, rng):
    n = int(dur * SR)
    st = int(rng.integers(0, len(y) - n))
    return y[st:st + n], st / SR


def make_queries(songs, names, cond, dur, n, seed):
    rng = np.random.default_rng(seed)
    real = [s for s in names if not s.startswith("synth")]
    synth = [s for s in names if s.startswith("synth")]
    n_real = min(len(real) * 5, n // 2)  # hasta 5 clips por canción real, máx. la mitad
    pick = [real[i % len(real)] for i in range(n_real)]
    n_synth = n - len(pick)  # si la base es pequeña, se permite repetir canciones sintéticas
    pick += list(rng.choice(synth, size=n_synth, replace=n_synth > len(synth)))
    out = []
    for s in pick:
        clip, t = sample_clip(songs[s], dur, rng)
        out.append((s, t, degrade(clip, cond, rng, songs, names)))
    return out


def main():
    summary = {}
    songs = build_songs()
    names = sorted(songs)
    idx = get_index(songs, names)
    mem = idx.memory_bytes()
    summary["base"] = {"canciones": len(names), "reales": sum(not n.startswith("synth") for n in names), "ventanas": len(idx.win_song),
                       "minutos_audio": round(sum(len(songs[n]) for n in names) / SR / 60, 1),
                       "build_s": round(idx.build_seconds, 1), "memoria_bytes": mem,
                       "hashes_por_ventana": float(np.mean([len(s) for s in idx.win_sets]))}
    print(summary["base"])

    # ---------------- E1: exactitud vs condición + E2: curva S ----------------
    conds = ["limpio", "ruido_20", "ruido_10", "ruido_5", "ruido_0", "celular", "conversacion"]
    rows, pairs = [], []
    lshs = {}
    for b, r in CONFIGS:
        L = LSHIndex(b, r)
        for w, sig in enumerate(idx.sigs):
            L.insert(w, sig[: b * r])
        lshs[(b, r)] = L
    rng_pairs = np.random.default_rng(7)
    for ci, cond in enumerate(conds):
        Q = make_queries(songs, names, cond, CLIP, N_Q, seed=100 + ci)
        for qi, (song, t, y) in enumerate(Q):
            sets = idx.query_sets(y)
            mb = idx.query(y, "brute", sets=sets)
            rows.append(dict(cond=cond, metodo="fuerza_bruta", real=not song.startswith("synth"),
                             ok=mb.song == song, score=mb.score, cand=mb.n_candidates,
                             ms=mb.seconds * 1000,
                             off_err=abs(mb.offset_sec - t) if mb.song == song else np.nan))
            for (b, r), L in lshs.items():
                idx.b, idx.r, idx.lsh = b, r, L
                m = idx.query(y, "lsh", sets=sets)
                rows.append(dict(cond=cond, metodo=f"LSH b={b},r={r}",
                                 real=not song.startswith("synth"), ok=m.song == song,
                                 score=m.score, cand=m.n_candidates, ms=m.seconds * 1000,
                                 off_err=abs(m.offset_sec - t) if m.song == song else np.nan))
            # pares (J exacto, ¿candidato?) para la curva S, sobre la 1a subconsulta
            qs = sets[0]
            J = np.array([jaccard(qs, ws) for ws in idx.win_sets])
            sig = idx.mh.signature(qs)
            sel = np.nonzero(J > 0.03)[0]
            sel = np.concatenate([sel, rng_pairs.choice(len(J), 40, replace=False)])
            for (b, r), L in lshs.items():
                cand = L.query(sig[: b * r])
                for w in sel:
                    pairs.append((b, r, J[w], w in cand))
        print("cond", cond, "ok")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "e1_exactitud.csv", index=False)
    pr = pd.DataFrame(pairs, columns=["b", "r", "J", "cand"])
    pr.to_csv(RES / "e2_pares_curva_s.csv", index=False)

    acc = df.pivot_table(index="cond", columns="metodo", values="ok", aggfunc="mean").loc[conds]
    acc.to_csv(RES / "e1_tabla_exactitud.csv")
    summary["e1_exactitud"] = acc.round(3).to_dict()
    summary["e1_exactitud_reales"] = (df[df.real].pivot_table(index="cond", columns="metodo",
                                      values="ok", aggfunc="mean").loc[conds].round(3).to_dict())
    agg = df.groupby("metodo").agg(ms=("ms", "mean"), cand=("cand", "mean"),
                                   off_err=("off_err", "median"))
    agg["frac_cand"] = agg["cand"] / len(idx.win_song)
    summary["e1_costos"] = agg.round(4).to_dict()
    print(acc.round(3))
    print(agg)

    # Figura 1: exactitud por condición
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    meths = ["fuerza_bruta"] + [f"LSH b={b},r={r}" for b, r in CONFIGS]
    cols = [C_BRUTE, C_LSH, "#7aa6ec", "#b5cdf5", "#dde8fb"]
    x = np.arange(len(conds))
    w = 0.16
    for i, (m, c) in enumerate(zip(meths, cols)):
        ax.bar(x + (i - 2) * w, acc[m].values * 100, w, color=c, label=m.replace("_", " "))
    ax.set_xticks(x, ["limpio", "20 dB", "10 dB", "5 dB", "0 dB", "celular", "otra canción"])
    ax.set_ylabel("exactitud top-1 (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=5, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "f1_exactitud.png")
    plt.close(fig)

    # Figura 2: curva S teórica vs empírica
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    s = np.linspace(0, 0.6, 200)
    bins = np.array([0, .02, .05, .08, .11, .14, .18, .22, .27, .33, .4, .5, .7])
    curve_rows = []
    for (b, r), c in zip(CONFIGS, cols[1:]):
        ax.plot(s, lsh_prob(s, b, r), color=c, lw=1.4, label=f"b={b}, r={r}")
        sub = pr[(pr.b == b) & (pr.r == r)]
        g = sub.groupby(pd.cut(sub.J, bins), observed=True).agg(J=("J", "mean"), p=("cand", "mean"),
                                                                n=("cand", "size"))
        g = g[g.n >= 15]
        ax.scatter(g.J, g.p, color=c, s=14, edgecolor="k", lw=0.4, zorder=3)
        for _, rr in g.iterrows():
            curve_rows.append(dict(b=b, r=r, J=rr.J, p_emp=rr.p, p_teo=float(lsh_prob(rr.J, b, r)),
                                   n=int(rr.n)))
    cr = pd.DataFrame(curve_rows)
    cr.to_csv(RES / "e2_curva_s.csv", index=False)
    summary["e2_max_abs_dif"] = float((cr.p_emp - cr.p_teo).abs().max())
    summary["e2_mean_abs_dif"] = float((cr.p_emp - cr.p_teo).abs().mean())
    ax.set_xlabel("similitud de Jaccard s")
    ax.set_ylabel("P[candidato]")
    ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("línea: 1-(1-s^r)^b   punto: medido", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "f2_curva_s.png")
    plt.close(fig)

    # ---------------- E3: duración del clip ----------------
    idx.b, idx.r, idx.lsh = B, R, lshs[(B, R)]
    e3 = []
    for dur in [2.0, 3.0, 5.0, 10.0]:
        for cond in ["ruido_10", "ruido_0", "celular"]:
            Q = make_queries(songs, names, cond, dur, 100, seed=int(dur * 10) + len(cond))
            ok = np.mean([idx.query(y).song == s for s, _, y in Q])
            e3.append(dict(dur=dur, cond=cond, acc=ok))
    e3 = pd.DataFrame(e3)
    e3.to_csv(RES / "e3_duracion.csv", index=False)
    summary["e3"] = e3.pivot(index="dur", columns="cond", values="acc").round(3).to_dict()
    print(e3)

    # ---------------- E4: rechazo de canciones desconocidas ----------------
    rng = np.random.default_rng(55)
    sc_in, sc_out = [], []
    for cond in ["ruido_10", "celular"]:
        for s, _, y in make_queries(songs, names, cond, CLIP, 100, seed=900 + len(cond)):
            sc_in.append(idx.query(y).score)
        for i in range(N_UNKNOWN):
            y = synth_song(10_000 + i, duration=20.0)
            clip, _ = sample_clip(y, CLIP, rng)
            sc_out.append(idx.query(degrade(clip, cond, rng, songs, names)).score)
    sc_in, sc_out = np.array(sc_in), np.array(sc_out)
    taus = np.linspace(0, 0.3, 61)
    tpr = [(sc_in >= t).mean() for t in taus]
    fpr = [(sc_out >= t).mean() for t in taus]
    best = int(np.argmax(np.array(tpr) - np.array(fpr)))
    summary["e4"] = {"tau": float(taus[best]), "tpr": float(tpr[best]), "fpr": float(fpr[best]),
                     "score_out_max": float(sc_out.max()), "score_in_mediana": float(np.median(sc_in))}
    pd.DataFrame({"tau": taus, "tpr": tpr, "fpr": fpr}).to_csv(RES / "e4_rechazo.csv", index=False)
    print(summary["e4"])

    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    hb = np.linspace(0, max(sc_in.max(), 0.5), 40)
    ax.hist(sc_out, hb, color=C_GRIS, alpha=.8, label="fuera de la base")
    ax.hist(sc_in, hb, color=C_LSH, alpha=.7, label="en la base")
    ax.axvline(taus[best], color="k", ls="--", lw=1)
    ax.text(taus[best] + .005, ax.get_ylim()[1] * .85, f"τ={taus[best]:.3f}", fontsize=7)
    ax.set_xlabel("mejor Jaccard de la consulta")
    ax.set_ylabel("consultas")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "f3_rechazo.png")
    plt.close(fig)

    # ---------------- E5: escalabilidad ----------------
    e5 = []
    real = [n for n in names if not n.startswith("synth")]
    synth = [n for n in names if n.startswith("synth")]
    sizes = sorted({n for n in (50, 100, 200) if n > len(real)} | {len(names)})
    for n_songs in sizes:
        sub = real + synth[: n_songs - len(real)]
        ix = get_index(songs, sub) if n_songs != len(names) else idx
        if n_songs == len(names):
            ix.b, ix.r, ix.lsh = B, R, lshs[(B, R)]
        Q = make_queries(songs, sub, "ruido_10", CLIP, 80, seed=n_songs)
        tl, tb, cl = [], [], []
        for s, _, y in Q:
            sets = ix.query_sets(y)
            ml = ix.query(y, "lsh", sets=sets)
            mb = ix.query(y, "brute", sets=sets)
            tl.append(ml.seconds)
            tb.append(mb.seconds)
            cl.append(ml.n_candidates / len(sets))
        mm = ix.memory_bytes()
        e5.append(dict(canciones=n_songs, ventanas=len(ix.win_song), ms_lsh=1000 * np.mean(tl),
                       ms_brute=1000 * np.mean(tb), cand=np.mean(cl),
                       mem_firmas_MB=mm["firmas"] / 1e6, mem_lsh_MB=mm["tablas_lsh"] / 1e6,
                       mem_crudo_MB=mm["conjuntos_crudos"] / 1e6))
    e5 = pd.DataFrame(e5)
    e5["speedup"] = e5.ms_brute / e5.ms_lsh
    e5.to_csv(RES / "e5_escalabilidad.csv", index=False)
    summary["e5"] = e5.round(3).to_dict(orient="records")
    print(e5)

    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    ax.plot(e5.ventanas, e5.ms_brute, "o-", color=C_BRUTE, label="fuerza bruta")
    ax.plot(e5.ventanas, e5.ms_lsh, "o-", color=C_LSH, label="LSH b=128, r=2")
    ax.set_xlabel("ventanas indexadas")
    ax.set_ylabel("ms por consulta")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "f4_escalabilidad.png")
    plt.close(fig)

    json.dump(summary, open(RES / "resumen.json", "w"), indent=2, default=float)
    print("listo")


if __name__ == "__main__":
    main()
