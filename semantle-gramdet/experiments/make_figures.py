import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


COL = {"random": "#257de0", "clustered": "#f47230", "D_euclid": "#00b894", "D_sigma": "#f2a600"}
MRK = {"random": "o", "clustered": "s", "D_euclid": "^", "D_sigma": "D"}
LAB = {"random": "random", "clustered": "clustered", "D_euclid": r"max det$(GG^T)$",
       "D_sigma": r"max det$(G\Sigma G^T)$"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
                     "grid.linewidth": 0.6, "lines.linewidth": 1.6})


df = pd.read_csv(os.path.join(RES, "E1b_nonadaptive.csv"))
settings = list(df.setting.unique())
fig, axes = plt.subplots(1, len(settings), figsize=(7.0, 2.2), sharey=False)
for ax, st in zip(axes, settings):
    sub = df[df.setting == st]
    for _, row in sub.iterrows():
        d = row.design
        y = [row[f"meanC{k}"] for k in range(1, 6)]
        ax.plot(range(1, 6), y, color=COL[d], marker=MRK[d], markersize=4, label=LAB[d])
    ax.set_yscale("log")
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("number of probes k")
    ax.set_title(st.replace("d=", r"$\delta$ = "))
axes[0].set_ylabel(r"mean $|C_k|$ (log)")
axes[-1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_nonadaptive.pdf"))
fig.savefig(os.path.join(FIG, "fig_nonadaptive.png"), dpi=200)


lo = pd.read_csv(os.path.join(RES, "E5_linear_only.csv"))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))

LS = {"random": "-", "clustered": ":", "D_euclid": "--", "D_sigma": "-."}
for d, sub in lo.groupby("design"):
    for ax, col in ((axes[0], "cond"), (axes[1], "median_rank")):
        ax.plot(sub.k, sub[col], color="black", ls=LS[d], lw=1.1, marker=MRK[d], markersize=3.2,
                markerfacecolor="white", markeredgewidth=0.8, label=LAB[d])
axes[0].set_yscale("log"); axes[0].set_ylabel(r"$\kappa(G)$ (log)")
axes[1].set_yscale("log"); axes[1].set_ylabel(r"median rank of $t$ under $\hat t$ (log)")
for ax in axes:
    ax.set_xlabel("number of guesses k")
axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_linear_only.pdf"))
fig.savefig(os.path.join(FIG, "fig_linear_only.png"), dpi=200)
print("figures written")
