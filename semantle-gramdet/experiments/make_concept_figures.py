import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, GREY, INK = "#000000", "#000000", "#000000", "#999999", "#000000"
BLUE_F, ORANGE_F, AQUA_F = "#ffffff", "#ffffff", "#e6e6e6"
HATCH = {0: "////", 1: "\\\\"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "mathtext.fontset": "dejavuserif", "hatch.linewidth": 0.4, "hatch.color": "#777777"})


def arrow(ax, p, q, color, lw=1.6, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, zorder=z))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=250, bbox_inches="tight")


def fig_bands():
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), color=GREY, lw=0.8)
    t = np.array([np.cos(1.0), np.sin(1.0)])
    gs = [(np.array([1.0, 0.0]), BLUE, r"$g_1$"), (np.array([np.cos(2.3), np.sin(2.3)]), ORANGE, r"$g_2$")]

    w = 0.07
    for idx, (g, c, lab) in enumerate(gs):
        s = g @ t
        n = np.array([-g[1], g[0]])
        L = 1.6
        p0 = s * g
        poly = [p0 - w * g - L * n, p0 + w * g - L * n, p0 + w * g + L * n, p0 - w * g + L * n]
        ax.add_patch(Polygon(poly, closed=True, facecolor="white", edgecolor="#555555", hatch=HATCH[idx], lw=0.6, alpha=0.9, zorder=1))
        arrow(ax, (0, 0), tuple(0.95 * g), c)
        ax.text(*(1.08 * g), lab, color=c, ha="center", va="center", fontsize=9)
    rng = np.random.default_rng(3)
    ang = rng.uniform(0, 2 * np.pi, 60)
    W = np.c_[np.cos(ang), np.sin(ang)]
    feas = np.all([np.abs(W @ g - g @ t) <= w for g, _, _ in gs], axis=0)
    ax.scatter(W[~feas, 0], W[~feas, 1], s=7, color=GREY, zorder=4, label="other words")
    ax.scatter(*t, s=42, facecolor="black", edgecolor="white", lw=0.8, zorder=5, label=r"target $t$")
    ax.annotate(r"$t$", t, xytext=(8, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.text(-1.55, -1.25, r"band $i$: $|g_i\cdot x - s_i|\leq\varepsilon$", fontsize=7.5, color=INK)
    ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(-0.02, 1.02))
    save(fig, "fig_concept_bands")


def fig_volume():
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    for ax, c, title in [(axes[0], 0.0, r"$\cos\theta = 0$:  $\det(GG^T)=1$"),
                         (axes[1], 0.8, r"$\cos\theta = 0.8$:  $\det(GG^T)=0.36$")]:
        g1 = np.array([1.0, 0.0]); g2 = np.array([c, np.sqrt(1 - c * c)])
        ax.add_patch(Polygon([(0, 0), g1, g1 + g2, g2], closed=True, facecolor=AQUA_F, edgecolor=AQUA, lw=0.8))
        arrow(ax, (0, 0), tuple(g1), BLUE); arrow(ax, (0, 0), tuple(g2), ORANGE)
        ax.text(*(g1 * 0.5 + np.array([0, -0.15])), r"$g_1$", color=BLUE, ha="center", fontsize=9)
        ax.text(*(g2 * 0.55 + np.array([-0.14, 0.02])), r"$g_2$", color=ORANGE, ha="center", fontsize=9)
        ax.text(*((g1 + g2) / 2), "area\n" + (r"$=1$" if c == 0 else r"$=0.6$"), ha="center", va="center", fontsize=7, color=INK)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(-0.25, 2.0); ax.set_ylim(-0.3, 1.15); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_concept_volume")


def fig_residual():
    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    g1 = np.array([1.0, 0.0])
    arrow(ax, (0, 0), (1.9, 0), BLUE)
    ax.text(1.95, -0.12, r"span$(g_1)$", color=BLUE, fontsize=8)
    for ang, c, lab in [(np.deg2rad(75), AQUA, "a"), (np.deg2rad(25), ORANGE, "b")]:
        g = np.array([np.cos(ang), np.sin(ang)])
        p = (g @ g1) * g1
        arrow(ax, (0, 0), tuple(g), c)
        ax.plot([g[0], p[0]], [g[1], p[1]], ls="--", color=c, lw=0.9)
        ax.plot([p[0], p[0] + 0.05, p[0] + 0.05], [0.05, 0.05, 0], color=c, lw=0.6)
        ax.text(*(g * 1.1), rf"$g_{lab}$", color=c, fontsize=9, ha="center")
        if lab == "a":
            ax.text(0.0, g[1] / 2, rf"$\|r_a\|={np.sin(ang):.2f}$", color=c, fontsize=7.5, ha="right")
        else:
            ax.text(p[0] + 0.07, g[1] / 2, rf"$\|r_b\|={np.sin(ang):.2f}$", color=c, fontsize=7.5)
    ax.text(0.0, -0.3, r"$\det$ grows by $\|r\|^2$: choose $g_a$ (0.93) over $g_b$ (0.18)", fontsize=7.5, color=INK)
    ax.set_xlim(-0.55, 2.4); ax.set_ylim(-0.38, 1.15); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fig_concept_residual")


if __name__ == "__main__":
    fig_bands(); fig_volume(); fig_residual()
    print("concept figures written")
