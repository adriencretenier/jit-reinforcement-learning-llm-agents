"""Bloc 2, drift experiment: live dashboard in the terminal. Read-only: it only reads logs/drift_*.txt.
Usage, from Jericho/:   python ../TextWorld/live_dashboard.py        (Ctrl+C to quit)
"""
import glob
import re
import time
from pathlib import Path

REFRESH = 30                      # seconds between refreshes
N_GAMES = 45
KEY_CHEST = {"A": "blue", "B": "red"}
STRATS = ["none", "window", "adwin_reset", "adwin_archive_v2"]
GREEN, RED, GREY, BOLD, END = "\033[32m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"


def phase(game):                  # game numbers start at 1
    return "A1" if game <= 15 else ("B" if game <= 30 else "A2")


def parse(path):
    """Read one log: per finished game, its score and the first chest opened."""
    games, alarms, errors = [], [], 0
    first_chest = None
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = re.search(r"Action: open (blue|green|red) chest", line)
        if m and first_chest is None:
            first_chest = m.group(1)
        m = re.search(r"Run (\d+)/\d+ finished\. Score: (-?\d+)", line)
        if m:
            games.append((int(m.group(1)), int(m.group(2)), first_chest))
            first_chest = None
        m = re.search(r"\[ADWIN\] episode (\d+):.*drift=True", line)
        if m:
            alarms.append(int(m.group(1)))
        if "Traceback" in line or re.search(r"timeout|429", line, re.I):
            errors += 1
    return games, alarms, errors


def cell(values):
    return f"{sum(values) / len(values):4.2f}" if values else "   -"


def pct(values):
    return f"{100 * sum(values) / len(values):3.0f}%" if values else "   -"


def draw():
    print("\033[2J\033[H", end="")   # clear the screen
    print(f"{BOLD}Bloc 2 drift experiment   {time.strftime('%H:%M:%S')}   (refresh every {REFRESH}s){END}")
    print(f"{GREY}score = mean per phase (max 5) | right = right chest opened first | "
          f"drift at game 16, back to A at 31{END}\n")
    head = f"{'run':<24}{'progress':<22}{'score A1  B   A2':<20}{'right A1  B   A2':<20}{'alarms':<16}err"
    print(BOLD + head + END)
    total_done = 0
    for strat in STRATS:
        for path in sorted(glob.glob(f"logs/drift_{strat}_seed*.txt")):
            games, alarms, errors = parse(path)
            done = len(games)
            total_done += done
            bar = "#" * (done * 12 // N_GAMES)
            prog = f"[{bar:<12}] {done:2d}/45"
            scores, right = {}, {}
            for g, s, chest in games:
                p = phase(g)
                scores.setdefault(p, []).append(s)
                if chest is not None:
                    right.setdefault(p, []).append(chest == KEY_CHEST[p[0]])
            sc = " ".join(cell(scores.get(p, [])) for p in ("A1", "B", "A2"))
            rt = " ".join(pct(right.get(p, [])) for p in ("A1", "B", "A2"))
            al = ",".join(map(str, alarms)) or "-"
            name = Path(path).stem.replace("drift_", "")
            color = GREEN if done == N_GAMES else ""
            err = f"{RED}{errors}{END}" if errors else "0"
            print(f"{color}{name:<24}{END}{prog:<22}{sc:<20}{rt:<20}{al:<16}{err}")
        print()
    print(f"{GREY}total: {total_done}/{20 * N_GAMES} games{END}")


if __name__ == "__main__":
    try:
        while True:
            draw()
            time.sleep(REFRESH)
    except KeyboardInterrupt:
        print()