import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, GREEN, GRAY, DARK = "#0072B2", "#E69F00", "#009E73", "#999999", "#555555"
INK = "#333333"
plt.rcParams.update({"font.size": 10.5})

fig, ax = plt.subplots(figsize=(13.5, 6.3))
ax.set_xlim(0, 13.3)
ax.set_ylim(0, 6.2)
ax.axis("off")

def box(x, y, w, h, text, fc, fontsize=9.3, fontcolor="white"):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                        linewidth=1.2, edgecolor=INK, facecolor=fc, clip_on=False)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fontsize,
            color=fontcolor, fontweight="bold", linespacing=1.3, clip_on=False)
    return x + w/2, y + h/2

def arrow(p0, p1, color=GRAY, lw=1.6):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, linewidth=lw, color=color,
                         shrinkA=2, shrinkB=2, clip_on=False)
    ax.add_patch(a)

# ---- Row 1: main chain ----
y1, h1, w1, gap = 4.7, 0.95, 1.55, 0.22
x = 0.2
centers, tops = [], []
labels1 = [
    ("Person\nbecomes visible", GRAY),
    ("Observe\n0.5 s window\n(3 frames @ 5 Hz)", BLUE),
    ("Extract fused\nfeatures\n(mean+std+delta)", BLUE),
    ("XGBoost\n(frozen model)", BLUE),
    ("Interaction\nprobability", ORANGE),
    ("Threshold\n(0.4, frozen,\nLobby-1-only)", GREEN),
]
for text, c in labels1:
    cx, cy = box(x, y1, w1, h1, text, c)
    centers.append((cx, cy)); tops.append((x, y1, w1, h1))
    x += w1 + gap

for i in range(len(centers)-1):
    x0 = tops[i][0] + tops[i][2]
    x1 = tops[i+1][0]
    yc = y1 + h1/2
    arrow((x0, yc), (x1, yc))

thr_cx, thr_cy = centers[-1]
thr_x, thr_y, thr_w, thr_h = tops[-1]
print("thr box right edge:", thr_x+thr_w, "xlim:", ax.get_xlim())

# ---- Row 2: branch ----
y2, h2, w2 = 2.6, 0.95, 2.1
wait_x = thr_x - 1.5
greet_x = thr_x + 0.6
print("wait box", wait_x, wait_x+w2, "greet box", greet_x, greet_x+w2)
wcx, wcy = box(wait_x, y2, w2, h2, "Robot would wait /\ncontinue normal\noperation (simulated)", GRAY)
gcx, gcy = box(greet_x, y2, w2, h2, "Robot would prepare /\ninitiate a greeting\n(simulated)", ORANGE)

arrow((thr_cx, thr_y), (wcx, y2+h2))
arrow((thr_cx, thr_y), (gcx, y2+h2))
ax.text((thr_cx+wcx)/2 - 0.05, (thr_y+y2+h2)/2 + 0.12, "p < 0.4", fontsize=9.5, color=INK, ha="center")
ax.text((thr_cx+gcx)/2 + 0.05, (thr_y+y2+h2)/2 + 0.12, "p >= 0.4", fontsize=9.5, color=INK, ha="center")

# ---- evaluation note ----
ev_x, ev_y = wait_x - 0.15, 0.95
ev_w, ev_h = (greet_x + w2) - (wait_x - 0.15) + 0.15, 1.15
ev_box = FancyBboxPatch((ev_x, ev_y), ev_w, ev_h, boxstyle="round,pad=0.02,rounding_size=0.08",
                         linewidth=1.3, edgecolor=DARK, facecolor="none", linestyle="--", clip_on=False)
ax.add_patch(ev_box)
ax.text(ev_x + ev_w/2, ev_y + ev_h/2,
        "Both outcomes are compared ONCE against the real future_interaction label (ground truth).\nThis comparison is not used to pick the threshold — it only scores the already-frozen choice.",
        ha="center", va="center", fontsize=8.8, color=DARK, style="italic", linespacing=1.5, clip_on=False)

ax.text(0.1, 6.0, "Fig 7 — Timeline: observation window to simulated robot decision", fontsize=13, color=INK, fontweight="bold")
ax.text(0.1, 0.35, "Observation window = 0.5 s (established by the window-length sweep). Prediction point = end of each 0.5 s window, repeated every 0.2 s (5 Hz).\n"
                   "Future-interaction label horizon = defined by the dataset's own future_interaction label; this project does not re-derive or time it independently.",
        fontsize=8.3, color=GRAY, style="italic", linespacing=1.5)

fig.savefig("outputs/plots_final/fig7_timeline.png", dpi=150, bbox_inches="tight", pad_inches=0.3)
print("saved fig7_timeline.png")
