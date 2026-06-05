import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

LANGS = ["EN","RU","UK","DE","ES","ZH","AR","HI","AM"]

# ── 所有数据 ───────────────────────────────────────────────────────────
data = {
    "Duplicate [Paper]": [0.061,0.048,0.032,0.287,0.090,0.069,0.294,0.035,0.217],
    "Duplicate [Ours]":  [0.047,0.045,0.024,0.201,0.213,0.082,0.263,0.031,0.237],
    "Delete    [Paper]": [0.447,0.255,0.328,0.362,0.319,0.175,0.456,0.105,0.270],
    "Delete    [Ours]":  [0.495,0.340,0.596,0.290,0.467,0.101,0.469,0.102,0.293],
    "mBART     [Paper]": [0.339,0.321,0.345,0.409,0.289,0.068,0.397,0.171,0.204],
    "mBART     [Ours]":  [0.476,0.398,0.520,0.407,0.432,0.091,0.459,0.186,0.003],
}
avgs = {k: round(np.mean(v), 3) for k, v in data.items()}

COLORS = {
    "Duplicate [Paper]": "#d5d8dc",
    "Duplicate [Ours]":  "#808b96",
    "Delete    [Paper]": "#a9cce3",
    "Delete    [Ours]":  "#2e86c1",
    "mBART     [Paper]": "#a9dfbf",
    "mBART     [Ours]":  "#1e8449",
}

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor("#fafafa")

# ── 标题 ──────────────────────────────────────────────────────────────
fig.text(0.5, 0.97,
    "Multilingual Text Detoxification — Reproduction Report",
    ha="center", va="top", fontsize=16, fontweight="bold", color="#1a1a2e")
fig.text(0.5, 0.945,
    "COLING 2025 · Dementieva et al. · Joint Score J = STA × SIM × ChrF",
    ha="center", va="top", fontsize=11, color="#555")

# ══════════════════════════════════════════════════════════════════════
# 图1（上左）：逐语言完整柱状图（6条方法）
# ══════════════════════════════════════════════════════════════════════
ax1 = fig.add_axes([0.04, 0.54, 0.58, 0.36])

x = np.arange(len(LANGS))
n = len(data)
width = 0.13
offsets = np.linspace(-(n-1)/2, (n-1)/2, n) * width

for i, (label, vals) in enumerate(data.items()):
    ax1.bar(x + offsets[i], vals, width,
            label=f"{label}  (avg={avgs[label]:.3f})",
            color=COLORS[label], edgecolor="white", linewidth=0.4)

ax1.set_title("Per-Language Joint Score — All Methods", fontsize=12, fontweight="bold", pad=8)
ax1.set_xlabel("Language", fontsize=10)
ax1.set_ylabel("Joint Score", fontsize=10)
ax1.set_xticks(x); ax1.set_xticklabels(LANGS, fontsize=10)
ax1.set_ylim(0, 0.72)
ax1.legend(fontsize=7.5, loc="upper right", framealpha=0.9,
           ncol=2, columnspacing=0.8)
ax1.grid(axis="y", alpha=0.25, linestyle="--")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.set_facecolor("#f8f9fa")

# AM注记
ax1.annotate("AM: mBART-50\ndoes not support\nAmharic script",
             xy=(8+offsets[-1], 0.003+0.01), xytext=(7.2, 0.18),
             fontsize=7, color="#c0392b",
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8))

# ══════════════════════════════════════════════════════════════════════
# 图2（上右）：方法平均对比
# ══════════════════════════════════════════════════════════════════════
ax2 = fig.add_axes([0.68, 0.54, 0.30, 0.36])

methods    = ["Duplicate", "Delete", "mBART"]
paper_avgs = [avgs["Duplicate [Paper]"], avgs["Delete    [Paper]"], avgs["mBART     [Paper]"]]
ours_avgs  = [avgs["Duplicate [Ours]"],  avgs["Delete    [Ours]"],  avgs["mBART     [Ours]"]]
paper_colors = ["#d5d8dc", "#a9cce3", "#a9dfbf"]
ours_colors  = ["#808b96", "#2e86c1", "#1e8449"]

xm = np.arange(len(methods))
w2 = 0.32
b1 = ax2.bar(xm - w2/2, paper_avgs, w2, color=paper_colors,
             edgecolor="white", label="Paper")
b2 = ax2.bar(xm + w2/2, ours_avgs,  w2, color=ours_colors,
             edgecolor="white", label="Ours")

for bar, val in zip(list(b1)+list(b2), paper_avgs+ours_avgs):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
             f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

for i, (p, o) in enumerate(zip(paper_avgs, ours_avgs)):
    diff = o - p
    col  = "#1e8449" if diff >= 0 else "#c0392b"
    sign = "+" if diff >= 0 else ""
    ax2.annotate(f"Δ{sign}{diff:.3f}",
                 xy=(i, max(p,o)+0.018), ha="center",
                 fontsize=9, color=col, fontweight="bold")

ax2.set_title("Average Joint Score by Method", fontsize=12, fontweight="bold", pad=8)
ax2.set_ylabel("Avg Joint Score", fontsize=10)
ax2.set_xticks(xm); ax2.set_xticklabels(methods, fontsize=10)
ax2.set_ylim(0, 0.55)
ax2.legend(fontsize=9)
ax2.grid(axis="y", alpha=0.25, linestyle="--")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.set_facecolor("#f8f9fa")

# ══════════════════════════════════════════════════════════════════════
# 图3（下左）：Delta热力图
# ══════════════════════════════════════════════════════════════════════
ax3 = fig.add_axes([0.04, 0.10, 0.58, 0.34])

method_labels = ["Duplicate", "Delete (lexicon)", "mBART"]
paper_mat = np.array([
    [0.061,0.048,0.032,0.287,0.090,0.069,0.294,0.035,0.217],
    [0.447,0.255,0.328,0.362,0.319,0.175,0.456,0.105,0.270],
    [0.339,0.321,0.345,0.409,0.289,0.068,0.397,0.171,0.204],
])
ours_mat = np.array([
    [0.047,0.045,0.024,0.201,0.213,0.082,0.263,0.031,0.237],
    [0.495,0.340,0.596,0.290,0.467,0.101,0.469,0.102,0.293],
    [0.476,0.398,0.520,0.407,0.432,0.091,0.459,0.186,0.003],
])
delta = ours_mat - paper_mat

im = ax3.imshow(delta, cmap="RdYlGn", vmin=-0.30, vmax=0.30, aspect="auto")
plt.colorbar(im, ax=ax3, shrink=0.8, label="Δ Joint (Ours − Paper)")

ax3.set_xticks(range(len(LANGS))); ax3.set_xticklabels(LANGS, fontsize=10)
ax3.set_yticks(range(len(method_labels))); ax3.set_yticklabels(method_labels, fontsize=10)
ax3.set_title("Δ Joint Score Heatmap (Ours − Paper)", fontsize=12, fontweight="bold", pad=8)

for r in range(delta.shape[0]):
    for c in range(delta.shape[1]):
        v = delta[r, c]
        col = "white" if abs(v) > 0.18 else "black"
        sign = "+" if v >= 0 else ""
        ax3.text(c, r, f"{sign}{v:.3f}", ha="center", va="center",
                 fontsize=8.5, color=col, fontweight="bold")

# ══════════════════════════════════════════════════════════════════════
# 图4（下右）：STA / SIM / ChrF 分量雷达（mBART Ours）
# ══════════════════════════════════════════════════════════════════════
ax4 = fig.add_axes([0.68, 0.10, 0.30, 0.34], polar=False)

components = {
    "EN": {"STA":0.718,"SIM":0.899,"ChrF":0.712},
    "RU": {"STA":0.639,"SIM":0.900,"ChrF":0.688},
    "UK": {"STA":0.722,"SIM":0.922,"ChrF":0.761},
    "DE": {"STA":0.529,"SIM":0.962,"ChrF":0.803},
    "ES": {"STA":0.716,"SIM":0.924,"ChrF":0.645},
    "ZH": {"STA":0.210,"SIM":0.884,"ChrF":0.491},
    "AR": {"STA":0.641,"SIM":0.943,"ChrF":0.759},
    "HI": {"STA":0.266,"SIM":0.894,"ChrF":0.695},
    "AM": {"STA":0.981,"SIM":0.155,"ChrF":0.016},
}

langs_plot = list(components.keys())
sta_vals  = [components[l]["STA"]  for l in langs_plot]
sim_vals  = [components[l]["SIM"]  for l in langs_plot]
chrf_vals = [components[l]["ChrF"] for l in langs_plot]

xp = np.arange(len(langs_plot))
wp = 0.25
ax4.bar(xp - wp, sta_vals,  wp, label="STA",  color="#e74c3c", alpha=0.85)
ax4.bar(xp,      sim_vals,  wp, label="SIM",  color="#3498db", alpha=0.85)
ax4.bar(xp + wp, chrf_vals, wp, label="ChrF", color="#2ecc71", alpha=0.85)

ax4.set_title("mBART [Ours]: STA / SIM / ChrF\nper Language", fontsize=11, fontweight="bold", pad=8)
ax4.set_xticks(xp); ax4.set_xticklabels(langs_plot, fontsize=9)
ax4.set_ylabel("Score", fontsize=10)
ax4.set_ylim(0, 1.1)
ax4.legend(fontsize=9, loc="upper right")
ax4.grid(axis="y", alpha=0.25, linestyle="--")
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)
ax4.set_facecolor("#f8f9fa")

# ── 底部说明 ───────────────────────────────────────────────────────────
fig.text(0.5, 0.04,
    "Classifier: XLM-R-Large fine-tuned on multilingual_toxicity_dataset (9 langs × 5000)  |  "
    "Generator: mBART-large-50-many-to-many fine-tuned on multilingual_paradetox  |  "
    "Similarity: LaBSE\n"
    "Delete baseline uses official multilingual_toxic_lexicon (176k entries).  "
    "AM Joint≈0 for mBART because mBART-50 does not support Amharic (Ge'ez script).",
    ha="center", fontsize=8, color="#777", style="italic")

out = "/root/autodl-tmp/outputs/final_reproduction_report.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#fafafa")
print(f"Saved → {out}")
