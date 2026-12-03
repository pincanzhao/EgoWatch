#!/usr/bin/env python3
"""All 7 paper figures, redesigned per the aaai-writing figure modules + the dataviz skill.
Rules applied: form before color, validated palette (CVD dE>=12, contrast relief via labels),
emphasis form (ours = accent blue, baselines = grays), status colors only for faulty/clean,
thin marks, solid hairline grid, selective labels (never every point), text in ink not series
color, direct end labels, dashed lines only for thresholds/references, Times fonts, no titles,
grayscale-safe secondary encoding (line weight for the ego), vector PDF output."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon
import numpy as np, json, glob
from pathlib import Path

Path("figs").mkdir(exist_ok=True)

# validated palette (ported validator: CVD worst dE 16.2 PASS, green contrast WARN
# covered by legend/labels relief)
ACCENT = "#2a78d6"   # ours / peer views
GOOD   = "#1baf7a"   # clean / confirmed
BAD    = "#e34948"   # faulty / ego view
ORANGE = "#eb6834"   # 4th agent in the BEV panel
GRAY_L = "#c3c8cf"   # baseline 1 (PASAC)
GRAY_D = "#8d949e"   # baseline 2 (MADE)
INK    = "#1f2328"; MUT = "#6e7781"; GRID = "#e6e6e3"; GT = "#b9b9b6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9,
    "axes.edgecolor": "#9a9a97", "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "figure.dpi": 300,
})


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)


# (FIG 1 teaser is now the author-drawn figs/fig_threat.pdf, not generated here)

# (FIG 2 pipeline is now the author-drawn figs/fig_pipeline.pdf, not generated here)

# ============================================================================
# FIG 3  motivation (fig_motivation): same visual system as the other bar
# charts: thin bars, hairline y-grid, value labels, no extra ornaments.
# ============================================================================
fig, ax = plt.subplots(figsize=(3.3, 2.15))
names = ["No fault", "Faulty ego", "Faulty\ncollaborator"]
vals = [0.604, 0.005, 0.528]
cols = [GOOD, BAD, GRAY_D]
bars = ax.bar(names, vals, color=cols, width=0.5, zorder=3)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center",
            va="bottom", fontsize=8.5, color=INK)
ygrid(ax)
ax.set_ylabel("AP on real DAIR-V2X", fontsize=9)
ax.set_ylim(0, 0.72); ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.tick_params(labelsize=8.8, length=2.5)
fig.tight_layout()
fig.savefig("figs/fig_motivation.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 4  localization (fig_localization): emphasis form, one row, two panels,
# two groups each, selective labels (faulty-ego group only).
# ============================================================================
def load(d):
    return [json.loads(l) for f in glob.glob(f"results/{d}/*.jsonl") for l in open(f) if l.strip()]


def loc_stats(run):
    rows = load(run)
    ego = [r for r in rows if r["ego_corrupted"] == 1]
    col = [r for r in rows if r["ego_corrupted"] == 0]
    return {m: [np.mean([r[m + "_hit"] for r in ego]), np.mean([r[m + "_hit"] for r in col])]
            for m in ["ours", "pasac", "made"]}


fig, axes = plt.subplots(1, 2, figsize=(3.42, 2.15), sharey=True)
x = np.arange(2); w = 0.24
for ax, (run, name) in zip(axes, [("pm_v2xvit", "V2X-Sim"), ("pm_w2c", "OPV2V")]):
    st = loc_stats(run)
    b1 = ax.bar(x - w, st["ours"], w, color=ACCENT, zorder=3, label="EgoWatch")
    b2 = ax.bar(x, st["pasac"], w, color=GRAY_L, zorder=3, label="PASAC")
    b3 = ax.bar(x + w, st["made"], w, color=GRAY_D, zorder=3, label="MADE")
    ax.text(b1[0].get_x() + b1[0].get_width() / 2, b1[0].get_height() + 0.03,
            f"{b1[0].get_height():.2f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.text(w / 2, 0.035, "0.00", ha="center", va="bottom", fontsize=8.5, color=INK)
    ygrid(ax)
    ax.set_xticks(x); ax.set_xticklabels(["Faulty\nego", "Faulty\ncollab."], fontsize=8.8)
    ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.5, 1.0])
    ax.tick_params(labelsize=8.8, length=2.5)
    ax.text(0.5, 1.06, name, transform=ax.transAxes, fontsize=8.6, ha="center", style="italic")
axes[0].set_ylabel("Localization accuracy", fontsize=8.6)
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=3, frameon=False, fontsize=8.8,
           bbox_to_anchor=(0.55, -0.035), columnspacing=1.2, handlelength=1.2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("figs/fig_localization.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 5  repair (fig_repair): two panels, ideal as dashed reference line,
# selective labels on the story bars.
# ============================================================================
wj = [r for r in load("ego_w2c") if r["ego_corrupted"] == 1]
dense = dict(fault=np.nanmean([r["ap_corrupt"] for r in wj]),
             ours=np.nanmean([r["ap_drop_pred"] for r in wj]),
             ideal=np.nanmean([r["ap_drop_oracle"] for r in wj]))
xc = load("xcorrsm_v2xvit"); vt = load("voteego_v2xvit")
sparse = dict(fault=np.nanmean([r["ap_corrupt"] for r in xc]),
              remove=np.nanmean([r["ap_drop_oracle"] for r in xc]),
              vote=np.nanmean([r["ap_corrected"] for r in vt]),
              ours=np.nanmean([r["ap_corrected"] for r in xc]),
              ideal=np.nanmean([r["ap_oracle_deshift"] for r in xc]))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.42, 2.15), sharey=True,
                             gridspec_kw={"width_ratios": [2, 4]})
n1 = ["Fault", "Ours"]; v1 = [dense["fault"], dense["ours"]]; c1 = [BAD, ACCENT]
b = a1.bar(n1, v1, color=c1, width=0.52, zorder=3)
a1.text(b[0].get_x() + b[0].get_width() / 2, v1[0] + 0.025, f"{v1[0]:.2f}", ha="center", fontsize=7.6, color=INK)
a1.text(b[1].get_x() + b[1].get_width() / 2, v1[1] - 0.045, f"{v1[1]:.2f}", ha="center", va="top",
        fontsize=7.6, color="white", zorder=5)
a1.axhline(dense["ideal"], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=4)
a1.text(-0.42, dense["ideal"] + 0.035, "ideal", fontsize=7.2, color=INK, ha="left")
ygrid(a1)
a1.set_ylabel("AP after action", fontsize=8.6)
a1.set_ylim(0, 1.02); a1.set_yticks([0, 0.5, 1.0]); a1.tick_params(labelsize=7.8, length=2.5)
a1.text(0.5, 1.06, "Dense (OPV2V)", transform=a1.transAxes, fontsize=8.2, ha="center", style="italic")

n2 = ["Fault", "Remove", "Voting", "Ours"]
v2 = [sparse["fault"], sparse["remove"], sparse["vote"], sparse["ours"]]
c2 = [BAD, GRAY_L, GRAY_D, ACCENT]
b = a2.bar(n2, v2, color=c2, width=0.52, zorder=3)
for bb, v in zip(b, v2):
    a2.text(bb.get_x() + bb.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.6, color=INK)
a2.axhline(sparse["ideal"], color=INK, lw=0.9, ls=(0, (4, 3)), zorder=4)
a2.text(3.45, sparse["ideal"] + 0.03, "ideal", fontsize=7.2, color=INK, ha="right")
ygrid(a2)
a2.tick_params(axis="x", labelsize=7.8, length=2.5)
a2.text(0.5, 1.06, "Sparse (V2X-Sim)", transform=a2.transAxes, fontsize=8.2, ha="center", style="italic")
fig.tight_layout(w_pad=0.7)
fig.savefig("figs/fig_repair.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 6  fault-size sweep (fig_sweep): 2px lines, ringed markers, direct end
# labels instead of a legend box, dashed chance reference.
# ============================================================================
fig, ax = plt.subplots(figsize=(3.3, 2.15))
m_v = [1.6, 3.2, 4.8, 6.4, 9.6]; acc_v = [0.769, 0.792, 0.892, 0.873, 0.905]
m_o = [1.6, 3.2, 4.8, 6.4]; acc_o = [0.828, 0.981, 0.998, 0.999]
for m_, a_, c, lbl in [(m_o, acc_o, ACCENT, "OPV2V"), (m_v, acc_v, ORANGE, "V2X-Sim")]:
    ax.plot(m_, a_, color=c, lw=1.8, zorder=3, solid_capstyle="round")
    ax.plot(m_, a_, "o", color=c, ms=4.6, mec="white", mew=1.1, zorder=4)
    ax.annotate(lbl, (m_[-1], a_[-1]), xytext=(5, -1), textcoords="offset points",
                fontsize=9, color=INK, va="center")
ygrid(ax)
ax.axhline(0.25, color=MUT, lw=0.8, ls=(0, (4, 3)), zorder=2)
ax.text(9.3, 0.30, "chance", fontsize=8, color=MUT, ha="right")
ax.set_xlabel("Fault size (meters)", fontsize=8.6)
ax.set_ylabel("Localization accuracy", fontsize=8.6)
ax.set_xlim(1.0, 11.6); ax.set_ylim(0, 1.06)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticks([2, 4, 6, 8, 10])
ax.tick_params(labelsize=8.2, length=2.5)
fig.tight_layout()
fig.savefig("figs/fig_sweep.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================================
# FIG 7  qualitative BEV (fig_qual): validated agent palette, ego carries a
# heavier line as grayscale-safe secondary encoding.
# ============================================================================
def hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 3))))
    if len(pts) <= 2:
        return np.array(pts)
    def cr(o, a, b): return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo_, up_ = [], []
    for p in pts:
        while len(lo_) >= 2 and cr(lo_[-2], lo_[-1], p) <= 0: lo_.pop()
        lo_.append(p)
    for p in reversed(pts):
        while len(up_) >= 2 and cr(up_[-2], up_[-1], p) <= 0: up_.pop()
        up_.append(p)
    return np.array(lo_[:-1] + up_[:-1])


def draw_boxes(ax, boxes, color, lw=2.0, fill=False):
    for bx_ in boxes:
        h = hull(bx_[:, :2])
        if len(h) < 3: continue
        h = np.vstack([h, h[:1]])
        if fill:
            ax.fill(h[:, 0], h[:, 1], color=color, lw=0, zorder=1)
        else:
            ax.plot(h[:, 0], h[:, 1], color=color, lw=lw, zorder=3, solid_joinstyle="round")


d = np.load("results/qual_v2xvit/scene_0140.npz")
rl = int(d["rl"])
gt, clean, corrupt, corrected = d["gt"], d["clean"], d["corrupt"], d["corrected"]
solos = [d[f"solo_{k}"] for k in range(rl)]
AGENTS = [BAD, ACCENT, GOOD, ORANGE, "#7b5cb8"]

allp = gt.reshape(-1, 3)[:, :2]
cx, cy = allp[:, 0].mean(), allp[:, 1].mean()
R = 37
fig, axes = plt.subplots(1, 4, figsize=(13.4, 3.75))
panels = [("(a) No fault", lambda ax: draw_boxes(ax, clean, ACCENT, lw=2.4)),
          ("(b) Faulty ego", lambda ax: draw_boxes(ax, corrupt, BAD, lw=2.4)),
          ("(c) Per-agent view", None),
          ("(d) After repair", lambda ax: draw_boxes(ax, corrected, GOOD, lw=2.4))]
for ax, (tag, fn) in zip(axes, panels):
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#c4c4c1"); s.set_linewidth(1.3)
    draw_boxes(ax, gt, GT, fill=True)
    if fn is not None:
        fn(ax)
    else:
        for k in range(rl):
            draw_boxes(ax, solos[k], AGENTS[k], lw=3.4 if k == 0 else 1.8)
    ax.set_xlim(cx - R, cx + R); ax.set_ylim(cy - R, cy + R)
    ax.set_xlabel(tag, fontsize=19, labelpad=8)

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
handles = [mpatches.Patch(color=GT, label="ground truth"),
           mlines.Line2D([], [], color=ACCENT, label="fused, no fault"),
           mlines.Line2D([], [], color=BAD, lw=3.4, label="ego (faulty)"),
           mlines.Line2D([], [], color=GOOD, label="peers / repaired"),
           mlines.Line2D([], [], color=ORANGE, label="peer")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=17,
           bbox_to_anchor=(0.5, -0.12), columnspacing=2.2, handlelength=2.4)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig("figs/fig_qual.pdf", bbox_inches="tight")
plt.close(fig)

print("wrote all 7 figures (v2)")
