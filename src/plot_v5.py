"""Figs. 3 and 4 at SINGLE-COLUMN width for IEEEtran.

Generated at 3.5 in and inserted with \\includegraphics[width=\\columnwidth]{...}
so that 8 pt in the figure prints as 8 pt on the page.  The previous version
generated at 7.16 in and was inserted at 0.5\\textwidth, which scaled everything
down ~2x and made the 8 pt text print at roughly 4 pt.

Needs: schemes_eval_summary.csv, shock_split_eval_raw.csv, shock_split_matched.csv
"""
import math
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- same typography as the original plot.py -------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "figure.dpi": 400, "savefig.dpi": 400,
})

COL = 3.5                      # IEEEtran single-column width, inches
GRID = dict(color="#DDDDDD", linestyle="-", linewidth=0.35)

# colour + marker + dash + width + marker face: identity never rests on colour
# alone, so the figures survive greyscale printing and CVD.
# order validated CVD-safe: #0072B2, #009E73, #D55E00, #CC79A7
SERIES = [
    ("P3 round-start selection",     "P3 round-start",   "#0072B2", "o", "-",         1.0, "white"),
    ("P6 configured-rate periodic",  "P6 configured",    "#009E73", "s", "--",        1.0, "white"),
    ("P5 projection-based periodic", "P5 projection",    "#D55E00", "^", (0, (4, 2)), 1.0, "white"),
    ("X1 evaluated controller",      "X1 proposed",      "#CC79A7", "D", "-",         1.4, "#CC79A7"),
]

# Fig. 4 carries six schemes: the four above plus the two compression schemes.
# Palette checked with the dataviz validator -- all six pass the lightness
# band, chroma floor, CVD separation (worst adjacent dE 11.0 deutan, 8.6
# tritan), normal-vision floor and 3:1 contrast against white. The original
# four keep their colours so the schemes stay identifiable across figures.
SERIES6 = SERIES + [
    ("P7 JCDO-class compression",    "P7 comp.",   "#8C6D00", "v", (0, (1, 1.4)), 1.0, "white"),
    ("X1C controller + compression", "X1C + comp.", "#5D3A9B", "P", (0, (5, 1.5, 1, 1.5)), 1.4, "#5D3A9B"),
]
XT = [20, 40, 60, 80, 100, 120]

sm = pd.read_csv("schemes_eval_summary.csv")


def style(ax, xticks=True):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(colors="#333333", pad=1.5)
    ax.set_xticks(XT)
    ax.set_xlim(16, 134)
    if not xticks:
        ax.tick_params(labelbottom=False)


def legend_below(fig, handles, ncol, y):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False, handlelength=1.8,
               columnspacing=0.9, handletextpad=0.4, borderaxespad=0)


# ===================================================================== Fig. 3
fig, ax = plt.subplots(1, 2, figsize=(COL, 2.15))

# (a) URLLC violation rate -- identical for all four schemes
a = ax[0]
for traffic, lab, c, mk, ls in [("steady", "Stationary", "#0072B2", "o", "-"),
                                ("bursty", "MMPP bursty", "#D55E00", "s", "--")]:
    g = sm[(sm.policy == "X1 evaluated controller") & (sm.traffic == traffic)].sort_values("load_mbps")
    a.errorbar(g.load_mbps, g.urllc, yerr=g.urllc_ci, color=c, marker=mk, linestyle=ls,
               markersize=2.6, markerfacecolor="white", markeredgewidth=0.8,
               linewidth=1.0, capsize=1.2, elinewidth=0.5, label=lab, zorder=3)
style(a)
a.set_ylabel("URLLC violations (%)", labelpad=2)
a.set_ylim(-0.6, 15)
a.set_title("(a)", pad=2)
a.set_xlabel("Offered load (Mbit/s)", labelpad=1.5)
a.legend(frameon=False, loc="upper left", handlelength=1.6, borderpad=0.1,
         handletextpad=0.4, labelspacing=0.25)

# (b) shock: original-cohort completion vs burst onset
sh = pd.read_csv("shock_split_eval_raw.csv")
shm = pd.read_csv("shock_split_matched.csv")
frozen = {(int(r.offset_ms), float(r["mult"])): r["frozen P3"] for _, r in shm.iterrows()}
OFFS = sorted(sh.offset.unique())
b = ax[1]
for lab, pol, c, mk, ls, lw, mfc in [("P3", "P3", "#0072B2", "o", "-", 1.0, "white"),
                                     ("X1", "X1 proposed", "#CC79A7", "D", "-", 1.4, "#CC79A7")]:
    mu, ci = [], []
    for o in OFFS:
        v = []
        for m in sorted(sh["mult"].unique()):
            name = frozen[(o, m)] if pol == "P3" else pol
            v += list(sh[(sh.policy == name) & (sh.offset == o) & (sh["mult"] == m)]
                      .start_set_complete_pct.to_numpy(float))
        v = np.asarray(v)
        mu.append(v.mean()); ci.append(1.96 * v.std(ddof=1) / math.sqrt(len(v)))
    b.errorbar(range(len(OFFS)), mu, yerr=ci, color=c, marker=mk, linestyle=ls,
               markersize=2.6, markerfacecolor=mfc, markeredgewidth=0.8,
               linewidth=lw, capsize=1.2, elinewidth=0.5, label=lab, zorder=3)
b.grid(True, **GRID); b.set_axisbelow(True)
for s in ("top", "right"):
    b.spines[s].set_visible(False)
b.spines["left"].set_color("#888888"); b.spines["bottom"].set_color("#888888")
b.tick_params(colors="#333333", pad=1.5)
b.set_xticks(range(len(OFFS)))
b.set_xticklabels([str(o) for o in OFFS], rotation=45, ha="right")
b.set_xlim(-0.4, len(OFFS) - 0.6)
b.set_ylim(50, 99)
b.set_ylabel("Cohort completion (%)", labelpad=2)
b.set_title("(b)", pad=2)
b.set_xlabel("Burst onset (ms)", labelpad=1.5)
b.legend(frameon=False, loc="lower left", handlelength=1.6, borderpad=0.1,
         handletextpad=0.4, labelspacing=0.25)

fig.subplots_adjust(left=0.135, right=0.995, top=0.94, bottom=0.17, wspace=0.42)
fig.savefig("Fig3.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig("Fig3.png", bbox_inches="tight", pad_inches=0.01)
plt.close(fig)

# ===================================================================== Fig. 4
fig, ax = plt.subplots(2, 2, figsize=(COL, 3.5), sharex=True)
ax[0][1].sharey(ax[0][0]); ax[1][1].sharey(ax[1][0])

s6 = pd.read_csv("fig4_six_summary.csv")

for j, (t, tag) in enumerate([("steady", "Stationary"), ("bursty", "MMPP bursty")]):
    for row, metric in [(0, "part"), (1, "startset")]:
        a = ax[row][j]
        for name, lab, c, mk, ls, lw, mfc in SERIES6:
            g = s6[(s6.policy == name) & (s6.traffic == t)].sort_values("load_mbps")
            a.errorbar(g.load_mbps, g[metric], yerr=g[metric + "_ci"], color=c, marker=mk,
                       linestyle=ls, markersize=2.4, markerfacecolor=mfc,
                       markeredgewidth=0.8, linewidth=lw, capsize=1.0,
                       elinewidth=0.45, zorder=3)
        style(a, xticks=(row == 1))
    ax[0][j].set_title(tag, pad=2)

ax[0][0].set_ylim(64, 102)
ax[1][0].set_ylim(47, 103)
ax[0][0].set_ylabel("Participation (%)", labelpad=2)
ax[1][0].set_ylabel("Cohort completion (%)", labelpad=2)
for r in (0, 1):
    ax[r][1].tick_params(labelleft=False)

handles = [Line2D([], [], color=c, marker=mk, linestyle=ls, markersize=2.4,
                  markerfacecolor=mfc, markeredgewidth=0.8, linewidth=lw, label=lab)
           for _, lab, c, mk, ls, lw, mfc in SERIES6]
for j in (0, 1):
    ax[1][j].set_xlabel("Offered load (Mbit/s)", labelpad=1.5)
legend_below(fig, handles, 3, 0.105)
fig.subplots_adjust(left=0.155, right=0.995, top=0.955, bottom=0.235,
                    wspace=0.08, hspace=0.14)
fig.savefig("Fig4.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig("Fig4.png", bbox_inches="tight", pad_inches=0.01)
plt.close(fig)

print("Fig3.pdf / Fig4.pdf written at single-column width (%.1f in)" % COL)
