"""
Redraw research/figures/v5a_r1_cv/per_class_metrics.png (review item D6).

Reads ONLY research/tables/v5a_r1_cv/cv_pooled_per_seed.csv (pooled
out-of-fold metrics per arm and seed, DS1). Writes ONLY the figure.

Design: one dot per seed (5 per arm and class), a horizontal bar at the
seed mean, and a thin vertical line spanning min-max over seeds. All plotted
values are observed values in [0, 1]; no symmetric ±SD bars that could
imply impossible negative values. Legend sits above the panels.

    python -m ai_engine.evaluation.plot_v5a_r1_cv_per_class
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


BASE = Path(__file__).resolve().parents[2]
SRC = BASE / "research" / "tables" / "v5a_r1_cv" / "cv_pooled_per_seed.csv"
OUT = BASE / "research" / "figures" / "v5a_r1_cv" / "per_class_metrics.png"

ARMS = ["baseline", "patnorm"]
LABEL = {"baseline": "Baseline RR (V5a-R1)", "patnorm": "Patient-normalised RR"}
COLOR = {"baseline": "#2a78d6", "patnorm": "#eb6834"}   # validated pair
CLASSES = ["N", "S", "V", "F"]
METRICS = [("se", "Sensitivity"), ("ppv", "Positive predictivity"),
           ("f1", "F1")]

INK, INK_2, GRID, SURFACE = "#1f1f1e", "#5c5b57", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "legend.frameon": False,
})


def main():

    df = pd.read_csv(SRC)
    assert set(df["arm"]) == set(ARMS) and len(df) == 10

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True)
    offset = {"baseline": -0.17, "patnorm": 0.17}
    jitter = np.linspace(-0.05, 0.05, 5)

    for ax, (key, title) in zip(axes, METRICS):
        for arm in ARMS:
            s = df[df["arm"] == arm].sort_values("seed")
            for ci, c in enumerate(CLASSES):
                v = s[f"{c}_{key}"].to_numpy()
                x = ci + offset[arm]
                ax.plot([x, x], [v.min(), v.max()], color=COLOR[arm],
                        linewidth=1.2, alpha=0.6, zorder=1)
                ax.plot(x + jitter, v, "o", color=COLOR[arm], markersize=4.5,
                        alpha=0.75, markeredgecolor=SURFACE,
                        markeredgewidth=0.8, zorder=2)
                ax.plot([x - 0.11, x + 0.11], [v.mean()] * 2,
                        color=COLOR[arm], linewidth=2.6, zorder=3,
                        solid_capstyle="round")
        ax.set_xticks(range(4), CLASSES)
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Pooled out-of-fold value (DS1)")

    handles = [Line2D([], [], color=COLOR[a], marker="o", markersize=6,
                      linewidth=2.6, label=LABEL[a]) for a in ARMS]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.03,
             "Dots: the 5 seeds (folds fixed). Bar: mean over seeds. "
             "Vertical line: min–max over seeds. Seed variability only; "
             "patient-level uncertainty is not shown.",
             ha="center", color=INK_2, fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
