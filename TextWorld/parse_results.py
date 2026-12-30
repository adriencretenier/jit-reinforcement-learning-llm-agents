"""Bloc 2, drift experiment: turn logs/drift_*.txt into one table, one row per game. Run from Jericho/."""
import re, glob, csv, os
from pathlib import Path
OUT = Path("../TextWorld/results"); OUT.mkdir(exist_ok=True)
RULES = {"A": ("blue", "red"), "B": ("red", "blue")}   # (key chest, trap chest)
def phase(g): return "A1" if g <= 15 else ("B" if g <= 30 else "A2")
rows = []
for path in sorted(glob.glob("logs/drift_*.txt")):
    m = re.match(r"drift_(.+)_seed(\d+)\.txt", os.path.basename(path)); strat, seed = m.group(1), int(m.group(2))
    actions, game = [], 0
    alarms = []
    for line in open(path, errors="ignore"):
        s = re.match(r"\[STEP (\d+)\].*\|\| Action: (.*?)\s*\|\| Reward", line)
        if s:
            actions.append(s.group(2).strip()); continue
        a = re.search(r"\[ADWIN\] episode (\d+):.*drift=True", line)
        if a: alarms.append(int(a.group(1)))
        r = re.search(r"Run (\d+)/45 finished\. Score: (-?\d+)", line)
        if r:
            g, score = int(r.group(1)), int(r.group(2)); p = phase(g); key, trap = RULES[p[0]]
            chests = [x.split()[1] for x in actions if re.fullmatch(r"open (blue|green|red) chest", x)]
            kt = [c for c in chests if c in (key, trap)]
            rows.append(dict(strategy=strat, seed=seed, game=g, phase=p, score=score,
                first_chest=chests[0] if chests else "", right_first=int(bool(chests) and chests[0] == key),
                key_before_trap=(int(kt[0] == key) if kt else ""), cabinet_trap=int("open right cabinet" in actions),
                steps=len(actions), alarm=int(g in alarms)))
            actions = []
with open(OUT / "games.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows))