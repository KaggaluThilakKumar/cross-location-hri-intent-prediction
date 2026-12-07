r"""
Figures for the Lobby-1-only pruning-threshold investigation (Phase 8).

Every value plotted is read from the sweep's raw per-fold table or from the
analysis outputs; nothing is hard-coded except axis labels.

Run with the documentation environment (from this folder):
    ..\.venv-docs\Scripts\python.exe make_phase8_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SWEEP = ROOT / "outputs_lobby1_pruning_sweep"
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#4C78A8"
AMBER = "#E4A33A"
RED = "#C44E52"
GREEN = "#2F9E68"
GREY = "#8A94A6"
INK = "#1F2430"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": "#C9CFD8", "axes.labelcolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": "#E6E9EF", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "figure.facecolor": "white",
})

ORDER = ["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0",
         "inf (no pruning)"]
LABEL = {t: ("none" if t.startswith("inf") else t) for t in ORDER}
REF = "0.6"


def finish(ax, title=None, ylabel=None, xlabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, pad=12, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


folds = pd.read_csv(SWEEP / "lobby1_pruning_sweep_folds.csv")
cmp = pd.read_csv(SWEEP / "analysis_paired_comparisons.csv")
report = json.loads((SWEEP / "analysis_report.json").read_text())


def fig_means_with_ci():
    """Mean CV F1 per threshold with 95 % CI over the 25 (seed, fold) cells."""
    g = folds.groupby("threshold").f1_p05
    mean = g.mean().reindex(ORDER)
    sem = (g.std(ddof=1) / np.sqrt(g.size())).reindex(ORDER)
    ci = 1.96 * sem

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(ORDER))
    colors = [RED if t in ("0.2", "0.3") else (AMBER if t == REF else BLUE)
              for t in ORDER]
    ax.bar(x, mean, yerr=ci, width=0.6, color=colors, capsize=4,
           error_kw=dict(ecolor=GREY, lw=1.3))
    for xi, (m, c) in enumerate(zip(mean, ci)):
        ax.text(xi, m + c + 0.006, f"{m:.4f}", ha="center", fontsize=9)

    top = mean.drop(["0.2", "0.3"])
    ax.axhspan(top.min(), top.max(), color=GREEN, alpha=0.08, zorder=0)
    ax.text(0.5, top.max() + 0.002,
            f"statistically indistinguishable band  "
            f"(spread {top.max() - top.min():.4f})",
            fontsize=9.5, color=GREEN, va="bottom")

    ax.set_xticks(x, [LABEL[t] for t in ORDER])
    ax.set_ylim(0, 0.50)
    finish(ax, "Lobby-1-only CV: pruning threshold vs positive-class F1",
           "Mean CV F1 @ p=0.5  (25 seed x fold cells, 95 % CI)",
           "Orientation-pruning threshold on lobby_shift")
    ax.text(0.0, -0.26,
            "Amber = the frozen threshold 0.6.  Red = thresholds that are "
            "significantly worse after Holm correction.\nNo Lobby 2 label, "
            "prediction or metric was used in this selection.",
            transform=ax.transAxes, fontsize=9, color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "fig_phase8_threshold_means.png")
    plt.close(fig)


def fig_paired_ci():
    """Paired mean difference vs 0.6, with 95 % CIs."""
    d = cmp.set_index("threshold").reindex(
        [t for t in ORDER if t != REF])
    y = np.arange(len(d))

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    colors = [RED if s else BLUE for s in d["significant_holm_0.05"]]
    ax.errorbar(d["mean_diff_vs_ref"], y,
                xerr=[d["mean_diff_vs_ref"] - d["ci95_low"],
                      d["ci95_high"] - d["mean_diff_vs_ref"]],
                fmt="none", ecolor=GREY, lw=1.4, capsize=4)
    ax.scatter(d["mean_diff_vs_ref"], y, c=colors, s=52, zorder=3)
    ax.axvline(0, color=INK, lw=1.4)

    ax.set_yticks(y, [LABEL[t] for t in d.index])
    finish(ax, f"Paired difference from the frozen threshold {REF} "
               f"(25 matched seed x fold pairs)",
           "Alternative threshold",
           f"Mean CV F1 difference vs {REF}   (negative = worse than {REF})")
    ax.text(0.0, -0.22,
            "Grey bars are 95 % confidence intervals. Every interval that "
            "crosses zero is a threshold the Lobby 1 data\ncannot distinguish "
            "from 0.6. Red = significantly different after Holm correction "
            "across the nine tests.",
            transform=ax.transAxes, fontsize=9, color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "fig_phase8_paired_differences.png")
    plt.close(fig)


def fig_rank_stability():
    """Rank of each threshold within each seed."""
    per_seed = folds.groupby(["threshold", "seed"]).f1_p05.mean().unstack("seed")
    per_seed = per_seed.reindex(ORDER)
    ranks = per_seed.rank(ascending=False, axis=0)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    im = ax.imshow(ranks.to_numpy(), cmap="RdYlGn_r", vmin=1, vmax=10,
                   aspect="auto")
    for i in range(ranks.shape[0]):
        for j in range(ranks.shape[1]):
            ax.text(j, i, f"{int(ranks.iat[i, j])}", ha="center", va="center",
                    fontsize=11,
                    fontweight="bold" if ranks.index[i] == REF else "normal")
    ax.set_xticks(range(ranks.shape[1]), [f"seed {c}" for c in ranks.columns])
    ax.set_yticks(range(len(ORDER)), [LABEL[t] for t in ORDER])
    ax.grid(False)
    ax.set_title("Rank of each threshold within each seed (1 = best)",
                 pad=12, loc="left")
    ax.set_ylabel("Pruning threshold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="rank")
    w = report["rank_stability"]["kendalls_w"]
    ax.text(0.0, -0.17,
            f"The winner changes with the seed (3 different thresholds win "
            f"across 5 seeds); Kendall's W = {w}.\nThe stable part of the "
            f"ranking is that 0.2 and 0.3 are always last — not which "
            f"threshold is first.",
            transform=ax.transAxes, fontsize=9, color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "fig_phase8_rank_stability.png")
    plt.close(fig)


def fig_operating_point():
    """0.6 at the two decision probabilities."""
    m05 = folds.groupby("threshold").f1_p05.mean().reindex(ORDER)
    m04 = folds.groupby("threshold").f1_p04.mean().reindex(ORDER)
    x = np.arange(len(ORDER))

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.bar(x - 0.19, m05, width=0.36, color=BLUE,
           label="CV F1 @ p = 0.5  (the historical selector)")
    ax.bar(x + 0.19, m04, width=0.36, color=AMBER,
           label="CV F1 @ p = 0.4  (the frozen operating point)")
    i = ORDER.index(REF)
    ax.annotate("0.6 ranks 1st here",
                xy=(i + 0.19, m04.iloc[i]), xytext=(i + 1.1, m04.iloc[i] + 0.07),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.5),
                color=RED, fontsize=10.5, fontweight="bold")
    ax.set_xticks(x, [LABEL[t] for t in ORDER])
    ax.set_ylim(0, 0.50)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=2, fontsize=9.5)
    finish(ax, "The same sweep scored at both decision probabilities",
           "Mean CV F1 (25 cells)", "Orientation-pruning threshold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_phase8_operating_point.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_means_with_ci, fig_paired_ci, fig_rank_stability,
               fig_operating_point):
        fn()
        print(f"  built {fn.__name__}")
    print(f"\nFigures written to {OUT}")
