import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#E69F00", "#009E73", "#999999"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                      "axes.edgecolor": "#888888", "axes.labelcolor": "#333333",
                      "xtick.color": "#333333", "ytick.color": "#333333"})

labels = ["Mean\nonly", "Mean\n+ Std", "Mean + Std\n+ Delta"]
vals = [0.2878, 0.2922, 0.3275]
# single hue, ascending lightness->full tone to read as a magnitude progression, not 3 unrelated categories
colors = ["#AFCBE3", "#5B9BC9", BLUE]

fig, ax = plt.subplots(figsize=(6.6, 4.6))
x = np.arange(len(labels))
bars = ax.bar(x, vals, width=0.55, color=colors)
for xi, v in zip(x, vals):
    ax.text(xi, v + 0.006, f"{v:.4f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#1A1A2E")
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Cross-location positive-class F1")
ax.set_title("Fig 4 — Controlled temporal ablation\n(fused_refined, 0.5s window, XGBoost, threshold 0.5)", fontsize=12.5)
ax.set_ylim(0, 0.38)
ax.grid(axis="y", color="#EEEEEE", linewidth=1)
fig.tight_layout()
fig.savefig("/tmp/fig4_controlled_ablation.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)
print("saved")
