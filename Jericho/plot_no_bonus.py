"""Extra test on Zork 3: JitRL without the exploration bonus (--exploration_alpha 0 instead of 5).

From the Jericho folder:
    python plot_no_bonus.py

Reads  output/zork3_{jitrl,jitrl_alpha0,static}[_run2]
Writes figures/zork3_no_bonus.png and figures/zork3_no_bonus_scores.csv
"""
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_curves import GRAY, GRID, INK, WINDOW, load, smooth

METHODS = [("jitrl_alpha0", "JitRL, no bonus", "#6a4ce2"), ("jitrl", "JitRL", "#257de0"), ("static", "Static", "#f47230")]


def main():
    data = {m: load("zork3", m) for m, _, _ in METHODS}
    with open("figures/zork3_no_bonus_scores.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode"] + [f"{m}_run{i}" for m, runs in data.items() for i in range(1, len(runs) + 1)])
        w.writerows([i + 1] + [s[i] for runs in data.values() for s in runs] for i in range(50))

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    for m, name, color in METHODS:
        average = mean(mean(s) for s in data[m])
        ax.plot(range(1, 51), smooth([mean(v) for v in zip(*data[m])]), color=color, linewidth=2,
                solid_capstyle="round", label=f"{name} (average {average:.2f})")
        print(f"{name:16} {average:.2f}  runs: {[round(mean(s), 2) for s in data[m]]}")
    ax.set_xlim(0, 50.5)
    ax.set_ylim(0, 3.2)
    ax.set_yticks(range(4))
    ax.set_xlabel("Episode", color=GRAY)
    ax.set_ylabel("Score", color=GRAY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GRAY, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.005, f"Zork 3. Mean of the last {WINDOW} episodes, average of two runs. Qwen3-32B.", fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("figures/zork3_no_bonus.png")


if __name__ == "__main__":
    main()
