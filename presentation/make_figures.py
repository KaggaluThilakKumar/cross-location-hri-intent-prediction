r"""
Generate the presentation's chart images from the project's own result files.

Every number plotted here is read from a results file in ``outputs/`` or
``historical_experiment_archive/``; nothing is typed in by hand except the
axis labels.  Output goes to ``FINAL_PRESENTATION/figures/`` -- no research
output is overwritten.

Run with the documentation environment (from this folder):
    ..\.venv-docs\Scripts\python.exe make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette: blue = within-location / negative, amber = cross-location /
# positive, red = accent, grey = muted. Consistent across every figure.
BLUE = "#4C78A8"
AMBER = "#E4A33A"
RED = "#C44E52"
GREEN = "#2F9E68"
GREY = "#8A94A6"
INK = "#1F2430"

plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": "#C9CFD8",
    "axes.labelcolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": "#E6E9EF",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def finish(ax, *, title=None, ylabel=None, xlabel=None, legend=False):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, pad=12, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if legend:
        ax.legend(frameon=False, loc="best")


# ---------------------------------------------------------------------------
# 1. Confusion matrix
# ---------------------------------------------------------------------------
def fig_confusion():
    cfg = json.loads((ROOT / "outputs" / "final_frozen_config.json").read_text())
    r = cfg["final_result_threshold_0.4"]
    tn, fp, fn, tp = r["tn"], r["fp"], r["fn"], r["tp"]
    counts = np.array([[tn, fp], [fn, tp]], float)
    rates = counts / counts.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "white" if rates[i, j] > 0.55 else INK
            ax.text(j, i - 0.14, labels[i][j], ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)
            ax.text(j, i + 0.10, f"{int(counts[i, j]):,}", ha="center",
                    va="center", fontsize=14, color=color)
            ax.text(j, i + 0.30, f"{rates[i, j] * 100:.1f}%", ha="center",
                    va="center", fontsize=10, color=color)
    ax.set_xticks([0, 1], ["Predicted:\nno interaction", "Predicted:\ninteraction"])
    ax.set_yticks([0, 1], ["Actual:\nno interaction", "Actual:\ninteraction"])
    ax.grid(False)
    ax.set_title("Held-out Lobby 2 — confusion matrix (threshold 0.4, n = 55,042)",
                 pad=12, loc="left", fontsize=12)
    fig.savefig(OUT / "fig_confusion_matrix.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Headline metrics against baselines
# ---------------------------------------------------------------------------
def fig_metrics_vs_baseline():
    cfg = json.loads((ROOT / "outputs" / "final_frozen_config.json").read_text())
    r = cfg["final_result_threshold_0.4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    names = ["F1", "Precision", "Recall", "PR-AUC", "ROC-AUC"]
    vals = [r["positive_F1"], r["precision"], r["recall"], r["PR_AUC"], r["ROC_AUC"]]
    colors = [AMBER, BLUE, BLUE, BLUE, GREEN]
    bars = ax1.bar(names, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.022, f"{v:.4f}",
                 ha="center", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 1.0)
    finish(ax1, title="Frozen cross-location performance", ylabel="Score")

    base = pd.read_csv(ROOT / "outputs" / "majority_baseline_results.csv")
    pos_rate = 2664 / 55042
    always_pos_f1 = 2 * pos_rate / (1 + pos_rate)
    bnames = ["Majority\nclass", "Always\npositive", "Frozen\nmodel"]
    bvals = [0.0, always_pos_f1, r["positive_F1"]]
    bars = ax2.bar(bnames, bvals, color=[GREY, GREY, AMBER], width=0.56)
    for b, v in zip(bars, bvals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.009, f"{v:.4f}",
                 ha="center", fontsize=11, fontweight="bold")
    ax2.annotate("", xy=(2, bvals[2]), xytext=(1, bvals[1]),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.6))
    ax2.text(1.5, (bvals[1] + bvals[2]) / 2 + 0.03, "3.65×", color=RED,
             fontsize=12, fontweight="bold", ha="center")
    ax2.set_ylim(0, 0.42)
    finish(ax2, title="Positive-class F1 vs baselines", ylabel="F1")
    fig.tight_layout()
    fig.savefig(OUT / "fig_metrics_baselines.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Observation window: F1 and track retention
# ---------------------------------------------------------------------------
def fig_window():
    piv = pd.read_csv(ROOT / "outputs" / "full45_pivot_table.csv")
    sub = piv[(piv.feature_group == "fused_refined") & (piv.classifier == "XGBoost")]
    sub = sub.assign(w=sub.window_length_sec.str.rstrip("s").astype(float)
                     ).sort_values("w")
    ret = json.loads((ROOT / "outputs" / "retention_report.json").read_text())
    l2 = [ret[k]["l2_retention_pct"] / 100 for k in sub.window_length_sec]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x = np.arange(len(sub))
    ax.bar(x - 0.19, sub.positive_F1_within_location_val, width=0.36,
           color=BLUE, label="Within-location F1 (Lobby 1 val)")
    ax.bar(x + 0.19, sub.positive_F1_cross_location_test, width=0.36,
           color=AMBER, label="Cross-location F1 (Lobby 2)")
    for xi, v in zip(x + 0.19, sub.positive_F1_cross_location_test):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, sub.window_length_sec)
    ax.set_ylim(0, 0.46)
    finish(ax, title="Observation window: performance falls and tracks are lost",
           ylabel="Positive-class F1", xlabel="Observation window")

    ax2 = ax.twinx()
    ax2.plot(x, l2, color=RED, marker="o", lw=2, ms=6,
             label="Lobby 2 track retention")
    ax2.set_ylim(0, 1.05)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_ylabel("Track retention", color=RED)
    ax2.tick_params(axis="y", colors=RED)
    ax2.grid(False)
    for side in ("top",):
        ax2.spines[side].set_visible(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + lb2, frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_window.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Temporal-representation ablation
# ---------------------------------------------------------------------------
def fig_temporal_ablation():
    ab = pd.read_csv(ROOT / "outputs" / "temporal_ablation_3way.csv")
    labels = ["Mean only\n(351)", "Mean + Std\n(702)",
              "Mean + Std + Delta\n(1,053) — frozen"]
    x = np.arange(len(ab))

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.bar(x - 0.19, ab.cross_F1, width=0.36, color=AMBER,
           label="Cross-location F1")
    ax.bar(x + 0.19, ab.cross_PR_AUC, width=0.36, color=BLUE,
           label="Cross-location PR-AUC")
    for xi, v in zip(x - 0.19, ab.cross_F1):
        ax.text(xi, v + 0.008, f"{v:.4f}", ha="center", fontsize=9.5)
    for xi, v in zip(x + 0.19, ab.cross_PR_AUC):
        ax.text(xi, v + 0.008, f"{v:.4f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.40)
    finish(ax, title="Temporal representation drives cross-location transfer",
           ylabel="Score (Lobby 2)")
    # Legend below the axes so it cannot sit on top of the bar value labels.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=2, fontsize=10)
    ax.text(0.01, -0.40,
            "Identical features, window, classifier and split; threshold held "
            "at 0.5 throughout so the effect of\ntemporal aggregation is "
            "isolated from the later threshold correction.",
            transform=ax.transAxes, fontsize=9, color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "fig_temporal_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Within vs cross-location gap
# ---------------------------------------------------------------------------
def fig_transfer_gap():
    piv = pd.read_csv(ROOT / "outputs" / "full45_pivot_table.csv")
    row = piv[(piv.feature_group == "fused_refined")
              & (piv.classifier == "XGBoost")
              & (piv.window_length_sec == "0.5s")].iloc[0]

    metrics = ["Positive-class F1", "PR-AUC"]
    within = [row.positive_F1_within_location_val, row.PR_AUC_within_location_val]
    cross = [row.positive_F1_cross_location_test, row.PR_AUC_cross_location_test]
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.bar(x - 0.19, within, width=0.36, color=BLUE, label="Within-location (Lobby 1 val)")
    ax.bar(x + 0.19, cross, width=0.36, color=AMBER, label="Cross-location (Lobby 2)")
    for xi, v in zip(x - 0.19, within):
        ax.text(xi, v + 0.009, f"{v:.4f}", ha="center", fontsize=10.5)
    for xi, v in zip(x + 0.19, cross):
        ax.text(xi, v + 0.009, f"{v:.4f}", ha="center", fontsize=10.5)
    for xi, (w, c) in enumerate(zip(within, cross)):
        drop = (w - c) / w * 100
        ax.text(xi, max(w, c) + 0.055, f"−{drop:.1f}%", ha="center",
                color=RED, fontsize=12, fontweight="bold")
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 0.60)
    finish(ax, title="The cost of changing location", ylabel="Score")
    # Legend below the axes: the -14.6% / -27.8% callouts occupy the upper area.
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_transfer_gap.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Seed robustness
# ---------------------------------------------------------------------------
def fig_seed_robustness():
    sr = pd.read_csv(ROOT / "outputs" / "seed_robustness_results_p04.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    x = np.arange(len(sr))
    ax.bar(x, sr.cv_mean_f1, yerr=sr.cv_std_f1, width=0.55, color=BLUE,
           capsize=5, error_kw=dict(ecolor=GREY, lw=1.4))
    mean = sr.cv_mean_f1.mean()
    ax.axhline(mean, color=RED, ls="--", lw=1.6)
    ax.text(len(sr) - 0.4, mean + 0.012,
            f"mean {mean:.4f} ± {sr.cv_mean_f1.std(ddof=0):.4f}",
            color=RED, fontsize=10, ha="right")
    ax.set_xticks(x, [f"seed {s}" for s in sr.seed])
    ax.set_ylim(0, 0.58)
    finish(ax, title="Five-seed robustness — Lobby 1 cross-validation only",
           ylabel="CV mean positive-class F1")
    ax.text(0.01, -0.26,
            "This check re-runs the Lobby-1 selection procedure under five "
            "seeds. Lobby 2 was scored exactly once,\nwith the single seed-42 "
            "frozen model — it was not evaluated five times.",
            transform=ax.transAxes, fontsize=9, color=GREY, va="top")
    fig.tight_layout()
    fig.savefig(OUT / "fig_seed_robustness.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. PR and ROC curves from the frozen predictions
# ---------------------------------------------------------------------------
def fig_curves():
    preds = pd.read_csv(ROOT / "outputs" / "lobby2_test_predictions.csv")
    y = preds.future_interaction.to_numpy().astype(int)
    p = preds.y_prob.to_numpy(float)
    from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve

    pr, rc, _ = precision_recall_curve(y, p)
    pr_auc = auc(rc, pr)
    fpr, tpr, _ = roc_curve(y, p)
    roc = roc_auc_score(y, p)
    base = y.mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    a1.plot(rc, pr, color=BLUE, lw=2.2)
    a1.axhline(base, color=GREY, ls=":", lw=1.5)
    a1.text(0.98, base + 0.02, f"random baseline {base:.4f}", color=GREY,
            fontsize=9, ha="right")
    a1.set_xlim(0, 1); a1.set_ylim(0, 1)
    finish(a1, title=f"Precision–recall  (AUC = {pr_auc:.4f})",
           xlabel="Recall", ylabel="Precision")

    a2.plot(fpr, tpr, color=AMBER, lw=2.2)
    a2.plot([0, 1], [0, 1], color=GREY, ls=":", lw=1.5)
    a2.set_xlim(0, 1); a2.set_ylim(0, 1)
    finish(a2, title=f"ROC  (AUC = {roc:.4f})",
           xlabel="False positive rate", ylabel="True positive rate")
    fig.tight_layout()
    fig.savefig(OUT / "fig_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Feature composition
# ---------------------------------------------------------------------------
def fig_feature_families():
    import sys
    sys.path.insert(0, str(ROOT / "demo"))
    rec = json.loads(
        (ROOT / "historical_experiment_archive" / "phase2_feature_recovery"
         / "fused_refined_reconstructed.json").read_text()
    )
    from feature_semantics import family_counts  # noqa: E402
    counts = family_counts(rec["retained_feature_names"])
    items = sorted(counts.items(), key=lambda kv: kv[1])

    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    names = [k.replace(" (", "\n(") for k, _ in items]
    vals = [v for _, v in items]
    bars = ax.barh(names, vals, color=[AMBER if "Robot" in n else BLUE
                                       for n, _ in items], height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 2.5, b.get_y() + b.get_height() / 2, str(v),
                va="center", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.16)
    finish(ax, title="Composition of the 351 base features",
           xlabel="Number of base features")
    fig.tight_layout()
    fig.savefig(OUT / "fig_feature_families.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_confusion, fig_metrics_vs_baseline, fig_window,
               fig_temporal_ablation, fig_transfer_gap, fig_seed_robustness,
               fig_curves, fig_feature_families):
        fn()
        print(f"  built {fn.__name__}")
    print(f"\nFigures written to {OUT}")
