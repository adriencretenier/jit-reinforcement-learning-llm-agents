"""Plot one TextWorld run: score per game, coloured by the chest the agent opened first.

Usage, from Jericho/:
    python ../TextWorld/plot_run.py output/tw_baseline/vault/jitrl/qwen_qwen3-32b/20261227-143207

Writes drift_plot.png and episodes.csv in that folder.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Which chest holds the key / is the trap in each version (must match vault_game.py)
RULES = {"A": {"key": "blue", "trap": "green"},
         "B": {"key": "red", "trap": "blue"}}


def read_episode(path):
    """Extract what we need from one episode log."""
    text = path.read_text(encoding="utf-8")
    version = re.search(r"vault_([A-Z])\.z8", text.splitlines()[0]).group(1)
    chests = re.findall(r"\[CHOSEN_ACTION\] open (\w+) chest", text)
    final = re.search(r"Final score: (\d+)", text)
    trap = RULES[version]["trap"]
    return {
        "episode": int(re.search(r"episode_(\d+)", path.name).group(1)) + 1,   # 1-based, like the games
        "version": version,
        "score": int(final.group(1)) if final else 0,
        "first_chest": chests[0] if chests else "none",
        "fell_in_chest_trap": trap in chests,
    }


def main(run_dir):
    run_dir = Path(run_dir)
    episodes = sorted((read_episode(p) for p in run_dir.glob("episode_*.txt")), key=lambda e: e["episode"])

    # 1. Save a table, for the report and for later comparisons
    with open(run_dir / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=episodes[0].keys())
        writer.writeheader()
        writer.writerows(episodes)

    # 2. The plot
    style = {"blue": ("#2563c9", "o", "blue chest"), "red": ("#c8323c", "s", "red chest"),
             "green": ("#2e8b4e", "^", "green chest"), "none": ("#9aa0a6", "x", "no chest opened")}
    x = [e["episode"] for e in episodes]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)

    # background band for each phase (consecutive games with the same version)
    start = 0
    for i in range(1, len(episodes) + 1):
        if i == len(episodes) or episodes[i]["version"] != episodes[start]["version"]:
            v = episodes[start]["version"]
            ax.axvspan(x[start] - 0.5, x[i - 1] + 0.5, color="#eef2f8" if v == "A" else "#f8eeee", zorder=0)
            ax.text((x[start] + x[i - 1]) / 2, 5.75, f"Version {v}: key in {RULES[v]['key']}, trap in {RULES[v]['trap']}",
                    ha="center", va="bottom", fontsize=9, color="#333")
            if start > 0:
                ax.axvline(x[start] - 0.5, color="#666", lw=1, ls="--", zorder=1)
            start = i

    ax.plot(x, [e["score"] for e in episodes], color="#b5b9bf", lw=1.2, zorder=2)
    for chest, (col, marker, label) in style.items():
        pts = [e for e in episodes if e["first_chest"] == chest]
        if pts:
            ax.scatter([e["episode"] for e in pts], [e["score"] for e in pts], s=55, color=col, marker=marker,
                       label=label, zorder=3, edgecolors="white" if marker != "x" else None,
                       linewidths=0.8 if marker != "x" else 1.8)

    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_ylim(-0.4, 6.3)
    ax.set_yticks(range(6))
    ax.set_xlabel("Game")
    ax.set_ylabel("Score (max 5)")
    ax.grid(axis="y", color="#e2e4e8", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="First chest opened", loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4,
              frameon=False, fontsize=9, title_fontsize=9)
    ax.set_title(f"{run_dir.parts[-5] if len(run_dir.parts) >= 5 else run_dir.name}", loc="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(run_dir / "drift_plot.png")

    # 3. A short summary per phase, printed in the terminal
    print(f"{'phase':<8}{'games':>6}{'mean score':>12}{'chest traps':>13}")
    start = 0
    for i in range(1, len(episodes) + 1):
        if i == len(episodes) or episodes[i]["version"] != episodes[start]["version"]:
            block = episodes[start:i]
            mean = sum(e["score"] for e in block) / len(block)
            traps = sum(e["fell_in_chest_trap"] for e in block)
            label = f"{block[0]['version']} {block[0]['episode']}-{block[-1]['episode']}"
            print(f"{label:<8}{len(block):>6}{mean:>12.2f}{traps:>10}/{len(block)}")
            start = i
    print(f"\nSaved: {run_dir / 'drift_plot.png'} and episodes.csv")


if __name__ == "__main__":
    main(sys.argv[1])