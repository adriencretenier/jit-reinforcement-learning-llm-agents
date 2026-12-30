"""Bloc 2, drift experiment: report figures from games.csv, one PNG per figure.
Run from Jericho/, after parse_results.py. Output: ../TextWorld/results/fig_*.png"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.environ.get("RESULTS_DIR", "../TextWorld/results")
d = pd.read_csv(f"{DATA}/games.csv")
ORDER = ["none", "window", "adwin_reset", "adwin_archive_v2"]
LABEL = {"none": "original", "window": "window", "adwin_reset": "ADWIN + reset", "adwin_archive_v2": "ADWIN + archive"}
COL = {"none": "#257de0", "window": "#f47230", "adwin_reset": "#00b894", "adwin_archive_v2": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PHASES = ((1, 15), (16, 30), (31, 45))
W = 3.3                                   # one ACL column, in inches
WIDE = 6.3                                # full page width (figure*), in inches
HALF = 3.05                               # half page width, for the mosaic
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.fontsize": 7, "savefig.dpi": 300})

def smooth_per_run(col):
    """3-game moving average inside each phase, per run, so the drop at game 16 stays sharp."""
    out = {}
    for (s, seed), g in d.groupby(["strategy", "seed"]):
        v = g.set_index("game")[col].astype(float)
        out[(s, seed)] = pd.concat([v.loc[a:b].rolling(3, min_periods=1, center=True).mean() for a, b in PHASES])
    return out

def phases(ax, top):
    for x in (15.5, 30.5):
        ax.axvline(x, color=INK2, lw=0.8, ls="--", zorder=0)
    for (a, b), name in zip(PHASES, ("A", "B", "A again")):
        ax.text((a + b) / 2, top, name, ha="center", va="bottom", color=INK2, fontsize=7)
    ax.set_xlim(0.5, 45.5); ax.set_xticks([1, 15, 30, 45]); ax.set_xlabel("game")
    

def line_figure(col, scale, ylabel, ylim, top, name, legend=True):
    runs = smooth_per_run(col)
    fig, ax = plt.subplots(figsize=(HALF, 1.75))
    for s in ORDER:
        m = pd.DataFrame({k[1]: v for k, v in runs.items() if k[0] == s}) * scale
        mean = m.mean(axis=1)
        ax.plot(mean.index, mean, color=COL[s], lw=1.3, label=LABEL[s])
    phases(ax, top); ax.set_ylim(*ylim); ax.set_ylabel(ylabel)
    if legend:
        ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.1), handlelength=1.2,
                  columnspacing=0.8, handletextpad=0.4, fontsize=6)
    fig.savefig(f"{DATA}/{name}", bbox_inches="tight", facecolor="white"); plt.close(fig)

# Figure 1: main metric per game
line_figure("right_first", 100, "right chest first (%)", (-3, 112), 103, "fig_right_chest.png", legend=False)
# Figure 2: score per game
line_figure("score", 1, "score (max 5)", (-0.15, 5.6), 5.15, "fig_score.png", legend=False)

# Figure 3: main metric per phase, bars + value labels
fig, ax = plt.subplots(figsize=(HALF, 1.75))
w, x = 0.2, np.arange(3)
for i, s in enumerate(ORDER):
    per_run = d[d.strategy == s].groupby(["seed", "phase"]).right_first.mean().unstack()[["A1", "B", "A2"]] * 100
    pos = x + (i - 1.5) * w
    bars = ax.bar(pos, per_run.mean().values, w * 0.9, color=COL[s], label=LABEL[s])
    for j, ph in enumerate(["A1", "B", "A2"]):
        ax.text(pos[j], per_run[ph].mean() + 2, f"{per_run[ph].mean():.0f}", ha="center", va="bottom", fontsize=6, color=INK)
ax.set_xticks(x, ["A", "B", "A again"]); ax.set_ylim(0, 115); ax.set_ylabel("right chest first (%)")

fig.savefig(f"{DATA}/fig_phase_bars.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# Figure 4: ADWIN alarms per run
fig, ax = plt.subplots(figsize=(HALF, 1.75))
y, ticks = 0, []
for s in ["adwin_archive_v2", "adwin_reset"]:
    for seed in range(7, 2, -1):
        al = d[(d.strategy == s) & (d.seed == seed) & (d.alarm == 1)].game
        ax.plot([1, 45], [y, y], color=GRID, lw=0.8, zorder=0)
        ax.scatter(al, np.full(len(al), y), s=16, color=COL[s], zorder=3, edgecolor="white", lw=0.8)
        ticks.append((y, f"seed {seed}")); y += 1
    y += 0.8
for xv in (15.5, 30.5):
    ax.axvline(xv, color=INK2, lw=0.8, ls="--", zorder=0)
ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=6)
ax.text(46.5, 2, "archive", rotation=90, va="center", color=INK2, fontsize=7)
ax.text(46.5, 7.8, "reset", rotation=90, va="center", color=INK2, fontsize=7)
ax.set_xlim(0.5, 45.5); ax.set_xticks([1, 15, 30, 45]); ax.set_xlabel("game")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.savefig(f"{DATA}/fig_alarms.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("4 figures written to", DATA)

# Figure 5: first chest opened in every game of every run (one strip per strategy)
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
CHEST = {"blue": 0, "green": 1, "red": 2}                       # no chest opened -> 3
cmap = ListedColormap(["#2f6fd6", "#3aa655", "#d64545", "#e8e8e8"])
fig, axes = plt.subplots(4, 1, figsize=(WIDE, 3.2), sharex=True)
for ax, s in zip(axes, ORDER):
    grid = np.full((5, 45), 3)
    for r, seed in enumerate(range(3, 8)):
        g = d[(d.strategy == s) & (d.seed == seed)].sort_values("game")
        grid[r] = [CHEST.get(c, 3) if isinstance(c, str) else 3 for c in g.first_chest]
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto", interpolation="nearest",
              extent=(0.5, 45.5, 5.5, 0.5))
    for x in (15.5, 30.5):
        ax.axvline(x, color="white", lw=2.5)
        ax.axvline(x, color=INK, lw=0.8, ls="--")
    ax.set_yticks(range(1, 6), [f"seed {k}" for k in range(3, 8)], fontsize=6)
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_ylabel(LABEL[s], rotation=0, ha="right", va="center", fontsize=7, labelpad=28)
for (a, b), name in zip(PHASES, ("A (key: blue, trap: red)", "B (key: red, trap: blue)", "A again")):
    axes[0].text((a + b) / 2, 0.2, name, ha="center", va="bottom", fontsize=7, color=INK2)
for ax in axes[:-1]:
    ax.tick_params(axis="x", length=0)
axes[-1].set_xticks([1, 15, 30, 45]); axes[-1].set_xlabel("game")
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(cmap.colors[:3], ["blue", "green (empty)", "red"])],
           frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.55, -0.04), fontsize=7)
fig.subplots_adjust(hspace=0.25, bottom=0.16)
fig.savefig(f"{DATA}/fig_first_chest.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("first-chest figure written")

# Shared legend for the mosaic (one strip, page width)
from matplotlib.lines import Line2D
fig = plt.figure(figsize=(WIDE, 0.22))
fig.legend(handles=[Line2D([], [], color=COL[s], lw=2, label=LABEL[s]) for s in ORDER],
           frameon=False, ncol=4, loc="center", fontsize=7, handlelength=2, columnspacing=2.5)
fig.savefig(f"{DATA}/fig_legend.png", facecolor="white"); plt.close(fig)
print("legend written")