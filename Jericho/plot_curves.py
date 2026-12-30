"""

From the Jericho folder:
    python plot_curves.py zork1

Reads  output/<game>_<method> and, if there is a second run, output/<game>_<method>_run2
Writes figures/<game>.png and figures/<game>_scores.csv
"""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Average score of JitRL with Qwen3-32B in the paper (Table 14)
PAPER = {"library": 20.8, "zork1": 42.1, "zork3": 2.3}
METHODS = [("jitrl", "JitRL", "#257de0"), ("static", "Static", "#f47230"), ("awm", "AWM", "#00b894")]
WINDOW = 5
INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"


def load(game, method):
    """Scores of each run: one list per run."""
    runs = []
    for suffix in ("", "_run2"):
        files = Path(f"output/{game}_{method}{suffix}").rglob("evaluation_summary_*.json")
        scores = [json.loads(f.read_text())["individual_scores"] for f in files]
        if scores:
            runs.append(max(scores, key=len))
    return runs


def smooth(scores):
    return [mean(scores[max(0, i - WINDOW + 1):i + 1]) for i in range(len(scores))]


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in PAPER:
        sys.exit("Usage: python plot_curves.py library|zork1|zork3")
    game = sys.argv[1]
    data = {m: load(game, m) for m, _, _ in METHODS}
    if not all(data.values()):
        sys.exit(f"Missing results for {game} in output/.")
    twice = [name for m, name, _ in METHODS if len(data[m]) > 1]
    n = len(data["jitrl"][0])
    assert all(len(s) == n for runs in data.values() for s in runs), "unfinished run"

    Path("figures").mkdir(exist_ok=True)
    with open(f"figures/{game}_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode"] + [f"{m}_run{i}" if len(runs) > 1 else m for m, runs in data.items() for i in range(1, len(runs) + 1)])
        w.writerows([i + 1] + [s[i] for runs in data.values() for s in runs] for i in range(n))

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    x, ends = range(1, n + 1), []
    for m, name, color in METHODS:
        for s in data[m]:
            ax.scatter(x, s, s=12, color=color, alpha=0.35, linewidths=0, clip_on=False)
        line = smooth([mean(v) for v in zip(*data[m])])
        ax.plot(x, line, color=color, linewidth=2, label=name, solid_capstyle="round")
        ends.append([line[-1], name])
        print(f"{name:7} average {mean(mean(s) for s in data[m]):.2f}")
    paper = PAPER[game]
    ax.axhline(paper, color=GRAY, linewidth=1, linestyle=(0, (4, 3)))
    everything = [v for runs in data.values() for s in runs for v in s]
    top, bottom = max(max(everything), paper) * 1.12, min(0, min(everything) * 1.2)

    # Names at the end of the lines, moved apart when they overlap
    ends.append([paper, f"JitRL, paper\n(average: {paper})"])
    y = None
    for value, name in sorted(ends):
        y = value if y is None else max(value, y + (top - bottom) * 0.075)
        ax.text(n + 1, y, name, va="center", fontsize=9, color=GRAY if "paper" in name else INK)
        if "\n" in name:
            y += (top - bottom) * 0.03

    ax.set_xlim(0, n + 0.5)
    ax.set_ylim(bottom, top)
    if top < 5:
        ax.set_yticks(range(int(top) + 1))
    ax.set_xlabel("Episode", color=GRAY)
    ax.set_ylabel("Score", color=GRAY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GRAY, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, f"Dots: score of each episode. Lines: mean of the last {WINDOW} episodes. Qwen3-32B, "
             + ("one run per method." if not twice else "average of two runs per method." if len(twice) == len(METHODS)
                else f"one run per method (average of two for {', '.join(twice)})."), fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"figures/{game}.png")


if __name__ == "__main__":
    main()
