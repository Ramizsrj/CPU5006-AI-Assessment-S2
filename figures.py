"""Step 5: draw the three figures in the paper."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

METHODS = ["random", "twin", "date", "forward"]
LABEL = {"random": "Random", "twin": "Copies\nblocked", "date": "Days\nblocked", "forward": "Forward"}
COLOUR = {"LR": "#2a78d6", "RF": "#c2571a"}
NAME = {"LR": "Logistic regression", "RF": "Random forest"}
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Liberation Sans", "Arial", "DejaVu Sans") if f in FONTS)
plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.edgecolor": "#999999",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def design():
    """Figure 1: which bookings each method may train on."""
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    ax.set_xlim(0, 100); ax.set_ylim(-0.1, 4.75); ax.axis("off")
    text = {"random": ("Random", "any row"),
            "twin": ("Copies blocked", "copies share a fold"),
            "date": ("Days blocked", "whole days share a fold"),
            "forward": ("Forward", "past arrivals only")}
    ax.text(47, 4.45, "Arrivals before the window", ha="center", color=MUTED)
    ax.text(84, 4.45, "Test window", ha="center", color=MUTED)
    rng = np.random.default_rng(3)
    for i, m in enumerate(METHODS):
        y = 3.2 - i
        ax.text(0, y + .5, text[m][0], fontweight="bold", va="center")
        ax.text(0, y + .2, text[m][1], fontsize=7.5, color=MUTED, va="center")
        ax.add_patch(plt.Rectangle((29, y + .1), 38, .6, color="#a9c8ee"))
        cells = 30; w = 28 / cells
        if m in ("random", "twin"): test = rng.permutation(cells) < 6
        elif m == "date": test = np.isin(np.arange(cells) // 3, [2, 6])
        else: test = np.ones(cells, bool)
        for c in range(cells):
            ax.add_patch(plt.Rectangle((70 + c * w, y + .1), w * .86, .6,
                                       color="#c2571a" if test[c] else "#a9c8ee"))
    for x, c, t in [(29, "#a9c8ee", "may be drawn for training"), (57, "#c2571a", "scored in this fold")]:
        ax.add_patch(plt.Rectangle((x, -.08), 1.8, .2, color=c)); ax.text(x + 2.6, .02, t, fontsize=7.5, va="center")
    fig.savefig("figures/figure1_design.png", bbox_inches="tight"); plt.close(fig)


def steps():
    """Figure 2: AUC falls as each source of help is taken away."""
    m = pd.read_csv("results/metrics_main.csv"); t = pd.read_csv("results/ladder_main.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, mod in zip(axes, ["LR", "RF"]):
        p = m[m.model == mod].pivot(index="window", columns="method", values="auc")[METHODS]
        for _, row in p.iterrows():
            ax.plot(range(4), row, color="#bdbdbd", lw=1, zorder=1)
        lv = t[(t.model == mod) & (t.kind == "level")].set_index("what").loc[METHODS]
        lo, hi = zip(*[json.loads(c) for c in lv.ci95])
        ax.errorbar(range(4), lv.value, [lv.value - lo, hi - lv.value], color=COLOUR[mod], lw=2,
                    marker="o", ms=6, capsize=3, zorder=3)
        for i, v in enumerate(lv.value):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(7, 7), textcoords="offset points", fontsize=8.5,
                        bbox=dict(fc="white", ec="none", pad=.6, alpha=.85), zorder=4)
        ax.set_xticks(range(4), [LABEL[k] for k in METHODS]); ax.set_xlim(-.3, 3.6)
        ax.set_title(NAME[mod], fontsize=10, loc="left"); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("ROC-AUC on the same test bookings")
    axes[1].plot([], [], color="#bdbdbd", label="one window"); axes[1].plot([], [], color=INK, marker="o", lw=2, label="mean, 95% interval")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig("figures/figure2_steps.png"); plt.close(fig)


def calibration():
    """Figure 3: are the probabilities right?"""
    d = pd.read_pickle("results/scores_main.pkl"); d = d[d.repeat == 0]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.0), sharey=True)
    for ax, meth, title in zip(axes, ["random", "forward"], ["Random testing", "Forward testing"]):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
        ax.text(.80, .72, "perfect", color=MUTED, fontsize=8, rotation=42, ha="center", va="center")
        for mod in ["LR", "RF"]:
            g = d[(d.model == mod) & (d.method == meth)]
            b = np.minimum((g.score * 10).astype(int), 9)
            q = g.groupby(b).agg(s=("score", "mean"), y=("y", "mean"), n=("y", "size")); q = q[q.n >= 100]
            ax.plot(q.s, q.y, color=COLOUR[mod], marker="o" if mod == "RF" else "s", ms=5, lw=2, label=NAME[mod])
        ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Predicted probability of cancellation")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.04); ax.grid(color=GRID); ax.set_axisbelow(True)
    axes[0].set_ylabel("Share actually cancelled"); axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig("figures/figure3_calibration.png"); plt.close(fig)


if __name__ == "__main__":
    design(); steps(); calibration()
