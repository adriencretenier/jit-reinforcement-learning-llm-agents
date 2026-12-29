"""Bloc 2 round 2: comparison figure from round2_games.csv. Run from Jericho/, after parse_round2.py."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv("../TextWorld/round2/round2_games.csv")
ORDER = ["none", "window", "adwin_reset", "adwin_archive_v2"]
LABEL = {"none": "none (keep all)", "window": "window (last 5)", "adwin_reset": "ADWIN + reset",
         "adwin_archive_v2": "ADWIN + archive v2 (ours)"}
COL = {"none": "#257de0", "window": "#f47230", "adwin_reset": "#00b894", "adwin_archive_v2": "#f2a600"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

def phases(ax, top):
    for x in (15.5, 30.5):
        ax.axvline(x, color=INK2, lw=1, ls="--", zorder=0)
    for x0, x1, name in ((1, 15, "A (key: blue)"), (16, 30, "B (key: red)"), (31, 45, "A again")):
        ax.text((x0 + x1) / 2, top, name, ha="center", va="bottom", color=INK2, fontsize=9)
    ax.set_xlim(0.5, 45.5); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)

fig = plt.figure(figsize=(12, 8.2))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.8], hspace=0.42, wspace=0.32)

# (a) right chest first, per game, mean over 5 seeds, rolling 3 games inside each phase
ax = fig.add_subplot(gs[0, :2])
for s in ORDER:
    m = d[d.strategy == s].groupby("game").right_first.mean()
    sm = pd.concat([m.loc[a:b].rolling(3, min_periods=1, center=True).mean() for a, b in ((1, 15), (16, 30), (31, 45))])
    ax.plot(sm.index, 100 * sm.values, color=COL[s], lw=2, label=LABEL[s])
phases(ax, 103); ax.set_ylim(-3, 112); ax.set_ylabel("right chest opened first (%)")
ax.set_title("(a) Main metric: does the agent open the key chest first?", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, loc="lower left", fontsize=9, ncol=2, bbox_to_anchor=(0, -0.02))

# (b) phase bars for the main metric
ax = fig.add_subplot(gs[0, 2])
w = 0.2; x = np.arange(3)
for i, s in enumerate(ORDER):
    per_seed = d[d.strategy == s].groupby(["seed", "phase"]).right_first.mean().unstack()[["A1", "B", "A2"]] * 100
    ax.bar(x + (i - 1.5) * w, per_seed.mean().values, w * 0.92, color=COL[s], label=LABEL[s])
    for j, ph in enumerate(["A1", "B", "A2"]):
        ax.scatter(np.full(5, x[j] + (i - 1.5) * w), per_seed[ph].values, s=9, color=INK, zorder=3, lw=0)
ax.set_xticks(x, ["A", "B", "A again"]); ax.set_ylim(0, 105); ax.set_ylabel("right chest first (%)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("(b) Per phase (dots = seeds)", loc="left", fontsize=11, color=INK)

# (c) score per game
ax = fig.add_subplot(gs[1, :2])
for s in ORDER:
    m = d[d.strategy == s].groupby("game").score.mean()
    sm = pd.concat([m.loc[a:b].rolling(3, min_periods=1, center=True).mean() for a, b in ((1, 15), (16, 30), (31, 45))])
    ax.plot(sm.index, sm.values, color=COL[s], lw=2)
phases(ax, 5.15); ax.set_ylim(-0.15, 5.6); ax.set_ylabel("score (max 5)"); ax.set_xlabel("game")
ax.set_title("(c) Score per game (mean of 5 seeds, 3-game moving average)", loc="left", fontsize=11, color=INK)

# (d) ADWIN alarms per seed
ax = fig.add_subplot(gs[1, 2])
y = 0; ticks = []
for s in ["adwin_archive_v2", "adwin_reset"]:
    for seed in range(7, 2, -1):
        al = d[(d.strategy == s) & (d.seed == seed) & (d.alarm == 1)].game
        ax.plot([1, 45], [y, y], color=GRID, lw=1, zorder=0)
        ax.scatter(al, np.full(len(al), y), s=40, color=COL[s], zorder=3, edgecolor="white", lw=1)
        ticks.append((y, f"seed {seed}")); y += 1
    y += 0.8
for xv in (15.5, 30.5):
    ax.axvline(xv, color=INK2, lw=1, ls="--", zorder=0)
ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8)
ax.text(46, 2, "archive v2", rotation=90, va="center", color=INK2, fontsize=9)
ax.text(46, 7.8, "reset", rotation=90, va="center", color=INK2, fontsize=9)
ax.set_xlim(0.5, 45.5); ax.set_xlabel("game")
ax.set_title("(d) ADWIN alarms", loc="left", fontsize=11, color=INK)

fig.suptitle("Concept drift in the vault game: 4 memory strategies, 5 seeds each (round 2)",
             x=0.01, ha="left", fontsize=13, color=INK, weight="bold")
fig.savefig("../TextWorld/round2/round2_comparison.png", dpi=180, bbox_inches="tight", facecolor="white")