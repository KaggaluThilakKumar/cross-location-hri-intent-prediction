r"""
Figures for the IEEE paper, sized for the IEEEtran page.

These are generated separately from the presentation figures because the
geometry is different: an IEEEtran column is 3.5 in wide and the body text is
10 pt, so a figure drawn for a slide becomes illegible when scaled down. Here
the canvas is the real target size and the type is set at 7-8 pt, which lands
close to the caption size once placed.

Each figure is written twice: PDF for LaTeX (vector) and PNG at 400 dpi for
the Word version.

Run with the documentation environment (from this folder):
    ..\.venv-docs\Scripts\python.exe make_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL = 3.45          # IEEEtran single column, inches
WIDE = 7.16         # full text width across both columns

NAVY = "#2B4A6F"
BLUE = "#4C78A8"
TEAL = "#2A9D8F"
AMBER = "#E4A33A"
GREY = "#8A94A6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.1,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.color": "#D8DCE3",
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.facecolor": "white",
})


def finish(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name):
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 400})):
        fig.savefig(OUT / (name + ext), **kw)
    plt.close(fig)
    print(f"  {name}.pdf / .png")


# ---------------------------------------------------------------------------
# Fig. 1 - PR and ROC on the held-out deployment (double column)
# ---------------------------------------------------------------------------
def fig_curves():
    preds = pd.read_csv(ROOT / "outputs" / "lobby2_test_predictions.csv")
    y = preds.future_interaction.to_numpy().astype(int)
    p = preds.y_prob.to_numpy(float)

    pr, rc, _ = precision_recall_curve(y, p)
    pr_auc = auc(rc, pr)
    fpr, tpr, _ = roc_curve(y, p)
    roc = roc_auc_score(y, p)
    base = y.mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDE, 2.35))

    a1.plot(rc, pr, color=BLUE)
    a1.axhline(base, color=GREY, ls=":", lw=0.9)
    # Left-aligned: the curve runs along the bottom-right, where a
    # right-aligned label would sit on top of it.
    a1.text(0.02, base + 0.03, f"chance = {base:.4f}", color=GREY,
            fontsize=6.5, ha="left")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1)
    a1.set_xlabel("Recall"); a1.set_ylabel("Precision")
    a1.set_title(f"(a)  Precision-recall, AUC = {pr_auc:.4f}", loc="left")
    finish(a1)

    a2.plot(fpr, tpr, color=TEAL)
    a2.plot([0, 1], [0, 1], color=GREY, ls=":", lw=0.9)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1)
    a2.set_xlabel("False positive rate"); a2.set_ylabel("True positive rate")
    a2.set_title(f"(b)  ROC, AUC = {roc:.4f}", loc="left")
    finish(a2)

    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_curves")


# ---------------------------------------------------------------------------
# Fig. 2 - paired differences from the frozen cut-off (single column)
# ---------------------------------------------------------------------------
def fig_audit():
    cmp = pd.read_csv(ROOT / "outputs_lobby1_pruning_sweep"
                      / "analysis_paired_comparisons.csv")
    order = ["0.2", "0.3", "0.4", "0.5", "0.7", "0.8", "0.9", "1.0",
             "inf (no pruning)"]
    cmp = cmp.set_index("threshold").reindex(order).dropna(subset=["mean_diff_vs_ref"])
    labels = ["none" if i.startswith("inf") else i for i in cmp.index]
    y = np.arange(len(cmp))

    fig, ax = plt.subplots(figsize=(COL, 2.5))
    sig = cmp["significant_holm_0.05"].to_numpy()
    colors = [AMBER if s else BLUE for s in sig]
    ax.errorbar(cmp["mean_diff_vs_ref"], y,
                xerr=[cmp["mean_diff_vs_ref"] - cmp["ci95_low"],
                      cmp["ci95_high"] - cmp["mean_diff_vs_ref"]],
                fmt="none", ecolor=GREY, lw=0.8, capsize=2)
    ax.scatter(cmp["mean_diff_vs_ref"], y, c=colors, s=16, zorder=3)
    ax.axvline(0, color=NAVY, lw=0.9)

    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("Mean CV F1 difference from the frozen 0.6 cut-off")
    ax.set_ylabel("Alternative cut-off")
    finish(ax)
    fig.tight_layout()
    save(fig, "fig_audit")


# ---------------------------------------------------------------------------
# Fig. 1 - the pipeline (single column)
# ---------------------------------------------------------------------------
def fig_pipeline():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(COL, 2.75))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, sub, face, edge):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.18",
            facecolor=face, edgecolor=edge, linewidth=0.8))
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=7.2, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h * 0.24, sub, ha="center", va="center",
                fontsize=6.2, color="#55606E")

    def arrow(x0, y0, x1, y1, color=GREY):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.8,
                                     color=color, shrinkA=0, shrinkB=0))

    # source branch
    box(0.2, 7.7, 4.3, 1.5, "Lobby 1  (source)", "240 sessions", "#EDF2F8", BLUE)
    box(0.2, 5.6, 4.3, 1.5, "Preprocess", "5 Hz, per-track imputation", "#FFFFFF", GREY)
    box(0.2, 3.5, 4.3, 1.5, "Features", "384 - 33 = 351 base", "#FFFFFF", GREY)
    box(0.2, 1.4, 4.3, 1.5, "0.5 s windows", "mean, std, delta = 1053", "#FFFFFF", GREY)
    for y in (7.7, 5.6, 3.5):
        arrow(2.35, y, 2.35, y - 0.6)

    # train + freeze
    box(5.5, 1.4, 4.3, 1.5, "XGBoost", "trained on Lobby 1", "#EDF2F8", BLUE)
    arrow(4.5, 2.15, 5.5, 2.15)
    box(5.5, 3.5, 4.3, 1.5, "Freeze", "all settings fixed", "#E9EEF5", NAVY)
    arrow(7.65, 2.9, 7.65, 3.5)

    # target branch
    box(5.5, 5.6, 4.3, 1.5, "Score once", "55,042 windows", "#EAF5F3", TEAL)
    arrow(7.65, 5.0, 7.65, 5.6)
    box(5.5, 7.7, 4.3, 1.5, "Lobby 2  (target)", "498 sessions, held out", "#EAF5F3", TEAL)
    arrow(7.65, 7.7, 7.65, 7.1)

    ax.text(5.0, 0.55,
            "Lobby 2 labels are used only to score predictions.",
            ha="center", fontsize=6.3, style="italic", color="#55606E")

    fig.tight_layout(pad=0.1)
    save(fig, "fig_pipeline")


if __name__ == "__main__":
    print("Writing paper figures:")
    fig_pipeline()
    fig_curves()
    fig_audit()
    print(f"\n-> {OUT}")
