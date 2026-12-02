"""Figura compuesta del informe a partir de results/*.csv:  python -m experiments.figura_informe"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from src.minhash_lsh import lsh_prob
R = Path(__file__).resolve().parents[1] / "results"; F = R.parent / "figures"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
C = {(128, 2): "#1f5fcf", (64, 2): "#5f93e6", (85, 3): "#9dbcf0", (64, 4): "#c9daf7"}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.15), dpi=200)
cr = pd.read_csv(R / "e2_curva_s.csv"); s = np.linspace(0, .6, 200)
for (b, r), c in C.items():
    ax[0].plot(s, lsh_prob(s, b, r), color=c, lw=1.3, label=f"{b}×{r}")
    g = cr[(cr.b == b) & (cr.r == r)]
    ax[0].scatter(g.J, g.p_emp, color=c, s=11, edgecolor="k", lw=.4, zorder=3)
ax[0].set(xlabel="Jaccard s", ylabel="P[candidato]", title="(a) curva S: teoría vs. medido")
ax[0].legend(title="b×r", fontsize=6, title_fontsize=6, frameon=False)
e5 = pd.read_csv(R / "e5_escalabilidad.csv")
ax[1].plot(e5.ventanas, e5.ms_brute, "o-", color="#e0663a", ms=3, label="fuerza bruta")
ax[1].plot(e5.ventanas, e5.ms_lsh, "o-", color="#1f5fcf", ms=3, label="LSH 128×2")
for x, y, k in zip(e5.ventanas, e5.ms_lsh, e5.speedup):
    ax[1].annotate(f"{k:.0f}×", (x, y), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6)
ax[1].set(xlabel="ventanas indexadas", ylabel="ms por consulta", title="(b) escalabilidad")
ax[1].legend(fontsize=6, frameon=False)
import json
e4 = json.load(open(R / "resumen.json"))["e4"]; d = pd.read_csv(R / "e4_rechazo.csv")
ax[2].plot(d.fpr, d.tpr, color="#1f5fcf", lw=1.3)
ax[2].scatter([e4["fpr"]], [e4["tpr"]], color="k", s=12, zorder=3)
ax[2].annotate(f"τ={e4['tau']:.3f}", (e4["fpr"], e4["tpr"]), xytext=(8, -10), textcoords="offset points", fontsize=6)
ax[2].plot([0, 1], [0, 1], ls=":", color="#999", lw=.8)
ax[2].set(xlabel="FPR (desconocidas aceptadas)", ylabel="TPR (en base aceptadas)", title="(c) rechazo (ROC)")
fig.tight_layout(); fig.savefig(F / "fig_informe.png"); print("ok")
