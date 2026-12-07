import pandas as pd, numpy as np, json, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

BLUE, ORANGE, GREEN, GRAY = "#0072B2", "#E69F00", "#009E73", "#999999"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                      "axes.edgecolor": "#888888", "axes.labelcolor": "#333333",
                      "xtick.color": "#333333", "ytick.color": "#333333"})

df = pd.read_csv("outputs/full45_results.csv")
cross = df[df.split == "cross_location_test"].copy()
within = df[df.split == "within_location_val"].copy()
GROUP_ORDER = ["skeleton_refined", "relative_refined", "fused_refined"]
GROUP_LABEL = {"skeleton_refined": "Skeleton", "relative_refined": "Relative", "fused_refined": "Fused"}
GROUP_COLOR = {"skeleton_refined": GREEN, "relative_refined": ORANGE, "fused_refined": BLUE}
WIN_ORDER = ["0.5s", "1.0s", "2.0s", "3.0s", "4.0s"]

# ---------- Fig 1: cross-location F1 vs window, per feature group (max across classifiers) ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
for g in GROUP_ORDER:
    vals = [cross[(cross.feature_group == g) & (cross.window_length_sec == w)]["positive_F1"].max() for w in WIN_ORDER]
    ax.plot(WIN_ORDER, vals, marker="o", markersize=7, linewidth=2.5, color=GROUP_COLOR[g], label=GROUP_LABEL[g])
ax.set_ylabel("Cross-location positive-class F1 (best classifier)")
ax.set_xlabel("Observation window length")
ax.set_title("Fig 1 — Cross-location F1 vs. observation window")
ax.legend(frameon=False)
ax.grid(axis="y", color="#EEEEEE", linewidth=1)
fig.tight_layout()
fig.savefig("outputs/plots_final/fig1_f1_vs_window.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

# ---------- Fig 2: within vs cross F1 by feature group (best config per group) ----------
best_per_group = cross.loc[cross.groupby("feature_group")["positive_F1"].idxmax()]
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(GROUP_ORDER)); width = 0.32
within_vals, cross_vals, labels = [], [], []
for g in GROUP_ORDER:
    row = best_per_group[best_per_group.feature_group == g].iloc[0]
    w_row = within[(within.feature_group == g) & (within.window_length_sec == row.window_length_sec) & (within.classifier == row.classifier)].iloc[0]
    within_vals.append(w_row.positive_F1); cross_vals.append(row.positive_F1)
    labels.append(f"{GROUP_LABEL[g]}\n({row.window_length_sec}, {row.classifier})")
ax.bar(x - width/2, within_vals, width, label="Within-location (L1 val)", color="#B8C4D9")
ax.bar(x + width/2, cross_vals, width, label="Cross-location (L2 test)", color=BLUE)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Positive-class F1")
ax.set_title("Fig 2 — Within-location vs. cross-location F1 (best config per feature group)")
ax.legend(frameon=False)
ax.grid(axis="y", color="#EEEEEE", linewidth=1)
fig.tight_layout()
fig.savefig("outputs/plots_final/fig2_within_vs_cross.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

# ---------- Fig 3: model comparison ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
clf_order = ["RandomForest", "LogisticRegression", "XGBoost"]
clf_color = {"RandomForest": GREEN, "LogisticRegression": GRAY, "XGBoost": BLUE}
data = [cross[cross.classifier == c]["positive_F1"].values for c in clf_order]
bp = ax.boxplot(data, labels=clf_order, patch_artist=True, widths=0.5, showmeans=True)
for patch, c in zip(bp["boxes"], clf_order):
    patch.set_facecolor(clf_color[c]); patch.set_alpha(0.55)
ax.set_ylabel("Cross-location positive-class F1 (all 15 configs each)")
ax.set_title("Fig 3 — Classifier comparison across all configurations")
ax.grid(axis="y", color="#EEEEEE", linewidth=1)
fig.tight_layout()
fig.savefig("outputs/plots_final/fig3_model_comparison.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

# ---------- Fig 4: mean-only vs mean+std+delta ----------
orig = pd.read_csv("outputs/results_table.csv")
orig_cross = orig[orig.split == "cross_location_test"]
mean_only_map = {"skeleton_refined": "skeleton", "relative_refined": "relative", "fused_refined": "fused"}
fig, ax = plt.subplots(figsize=(7, 4.5))
x = np.arange(len(GROUP_ORDER)); width = 0.32
before_vals, after_vals, labels = [], [], []
for g in GROUP_ORDER:
    before = orig_cross[(orig_cross.feature_set == mean_only_map[g]) & (orig_cross.window_length_sec == 0.5)]["positive_F1"].max()
    after = cross[(cross.feature_group == g) & (cross.window_length_sec == "0.5s")]["positive_F1"].max()
    before_vals.append(before); after_vals.append(after)
    labels.append(GROUP_LABEL[g])
ax.bar(x - width/2, before_vals, width, label="Mean only (original)", color="#D9B8B8")
ax.bar(x + width/2, after_vals, width, label="Mean + Std + Delta", color=ORANGE)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel("Cross-location positive-class F1 (0.5s window, best classifier)")
ax.set_title("Fig 4 — Effect of temporal aggregation", fontsize=13)
ax.legend(frameon=False)
ax.grid(axis="y", color="#EEEEEE", linewidth=1)
fig.tight_layout()
fig.savefig("outputs/plots_final/fig4_temporal_effect.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

# ---------- Fig 5: confusion matrix for final chosen model (fused_refined/0.5s/XGBoost, cross test) ----------
row = cross[(cross.feature_group == "fused_refined") & (cross.window_length_sec == "0.5s") & (cross.classifier == "XGBoost")].iloc[0]
cm = np.array([[row.tn, row.fp], [row.fn, row.tp]])
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{int(cm[i,j]):,}", ha="center", va="center",
                 color="white" if cm[i,j] > cm.max()/2 else "#333333", fontsize=13, fontweight="bold")
ax.set_xticks([0,1]); ax.set_xticklabels(["Predicted:\nNo interaction", "Predicted:\nWill interact"])
ax.set_yticks([0,1]); ax.set_yticklabels(["Actual: No interaction", "Actual: Will interact"])
ax.set_title("Fig 5 — Confusion matrix, final model", fontsize=13)
fig.tight_layout()
fig.savefig("outputs/plots_final/fig5_confusion_matrix.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

# ---------- Fig 6: feature importance ----------
best = joblib.load("outputs/models_full45/fused_refined_0.5s_XGBoost.joblib")
model, cols = best["model"], best["feature_cols"]
imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False).head(15)

def categorize(name):
    base = name.rsplit("__", 1)[0]
    suf = name.rsplit("__", 1)[1]
    if "dist" in base: kind = "distance"
    elif "velocity" in base or "_vel" in base or "speed" in base: kind = "movement"
    else: kind = "orientation/angle"
    return kind, suf

colors_map = {"distance": BLUE, "movement": GREEN, "orientation/angle": GRAY}
bar_colors = [colors_map[categorize(f)[0]] for f in imp.index]
fig, ax = plt.subplots(figsize=(8, 5.5))
y = np.arange(len(imp))
ax.barh(y, imp.values[::-1], color=[bar_colors[::-1][i] for i in range(len(imp))])
ax.set_yticks(y); ax.set_yticklabels([f"{n} ({categorize(n)[1]})" for n in imp.index[::-1]], fontsize=9)
ax.set_xlabel("XGBoost feature importance")
ax.set_title("Fig 6 — Top 15 features, final model")
from matplotlib.patches import Patch
handles = [Patch(color=colors_map[k], label=k) for k in colors_map]
ax.legend(handles=handles, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("outputs/plots_final/fig6_feature_importance.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
plt.close(fig)

print("all 6 figures saved")
