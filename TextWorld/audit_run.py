"""Audit one JitRL run on TextWorld: is memory used, how much does exploration weigh,
does JitRL change the LLM's choice, and what ends each game?

Usage, from Jericho/:
    python ../TextWorld/audit_run.py logs/tw_baseline_seed0.txt output/tw_baseline/vault/jitrl/qwen_qwen3-32b/20261227-143207

Argument 1: the terminal log (the file written by `tee`).
Argument 2: the run folder with the episode_*.txt files.
Argument 3 (optional): the step limit used for the run (default 18).
"""
import re
import sys
from collections import Counter
from pathlib import Path

STEP_LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 18   # optional 3rd argument
RULES = {"A": {"key": "blue", "trap": "red"},
         "B": {"key": "red", "trap": "blue"}}


# ---------- 1. Step by step, from the terminal log ----------
def audit_steps(terminal_log):
    lines = Path(terminal_log).read_text(encoding="utf-8", errors="replace").splitlines()
    steps = []          # one dict per step
    cur = None
    corr = []           # (action, original, corrected) of the current step

    def new_step():
        return {"retrieval": None, "exploration": None, "changed": None, "n_candidates": 0}

    cur = new_step()
    for i, line in enumerate(lines):
        if "Dual vector database is empty" in line:
            cur["retrieval"] = "empty"
        elif "Vector-based Retrieval (No matches above threshold)" in line:
            cur["retrieval"] = "below threshold"
        elif "=== Vector-based Retrieval ===" in line:
            cur["retrieval"] = "match"
        elif line.startswith("[Exploration]"):
            level = line.split("->")[-1].strip()
            cur["exploration"] = "0.80 (no reliable action in memory)" if "0.80" in level or "0.800" in level else "lower (a reliable action exists)"
        elif line.strip().startswith("Action:") and "Advantage" not in line:
            corr.append([line.split("Action:", 1)[1].strip(), None, None])
        elif "Original logprob:" in line and corr:
            m = re.search(r"Original logprob: (-?[\d.]+) -> Corrected: (-?[\d.]+)", line)
            if m:
                corr[-1][1], corr[-1][2] = float(m.group(1)), float(m.group(2))
        elif line.startswith("[STEP "):
            valid = [c for c in corr if c[1] is not None]
            if valid:
                best_llm = max(valid, key=lambda c: c[1])[0]
                best_jitrl = max(valid, key=lambda c: c[2])[0]
                cur["changed"] = best_llm != best_jitrl
                cur["n_candidates"] = len(valid)
            steps.append(cur)
            cur, corr = new_step(), []
    return steps


# ---------- 2. Game by game, from the episode logs ----------
def audit_games(run_dir):
    games = []
    for path in sorted(Path(run_dir).glob("episode_*.txt")):
        text = path.read_text(encoding="utf-8")
        version = re.search(r"vault_([A-Z])\.z8", text.splitlines()[0]).group(1)
        actions = re.findall(r"\[CHOSEN_ACTION\] (.*)", text)
        final = re.search(r"Final score: (\d+)", text)
        score = int(final.group(1)) if final else 0
        last = actions[-1].strip() if actions else ""
        trap = RULES[version]["trap"]
        if score == 5:
            cause = "won"
        elif last == f"open {trap} chest":
            cause = "chest trap"
        elif last == "open right cabinet":
            cause = "cabinet trap"
        elif "Step limit" in text or len(actions) >= STEP_LIMIT:
            cause = "step limit"
        else:
            cause = "other"
        n_examine = sum(a.startswith(("examine", "look", "inventory")) for a in actions)
        games.append({"version": version, "score": score, "cause": cause,
                      "steps": len(actions), "share_examine": n_examine / max(len(actions), 1)})
    return games


def pct(n, total):
    return f"{n:>4} / {total:<4} ({100 * n / max(total, 1):4.0f}%)"


if __name__ == "__main__":
    steps = audit_steps(sys.argv[1])
    games = audit_games(sys.argv[2])
    n = len(steps)

    print("=" * 60)
    print(f"STEPS: {n}    GAMES: {len(games)}")
    print("=" * 60)

    print("\n1. Was memory found at each step?")
    for k, v in Counter(s["retrieval"] for s in steps).most_common():
        print(f"   {str(k):<18}{pct(v, n)}")

    print("\n2. Exploration level announced by JitRL")
    for k, v in Counter(s["exploration"] for s in steps).most_common():
        print(f"   {str(k):<40}{pct(v, n)}")

    corrected = [s for s in steps if s["changed"] is not None]
    print("\n3. Did the memory correction change the LLM's preferred action?")
    print(f"   steps with a correction    {pct(len(corrected), n)}")
    print(f"   ... and the choice changed {pct(sum(s['changed'] for s in corrected), len(corrected))}")

    print("\n4. What ended each game?")
    for k, v in Counter(g["cause"] for g in games).most_common():
        print(f"   {k:<18}{pct(v, len(games))}")

    print("\n5. Same, per block of 15 games")
    for start in range(0, len(games), 15):
        block = games[start:start + 15]
        causes = Counter(g["cause"] for g in block)
        mean_steps = sum(g["steps"] for g in block) / len(block)
        share_ex = sum(g["share_examine"] for g in block) / len(block)
        print(f"   games {start + 1:>2}-{start + len(block):<2} ({block[0]['version']}): "
              + ", ".join(f"{k} {v}" for k, v in causes.most_common())
              + f" | {mean_steps:.1f} steps/game, {100 * share_ex:.0f}% look/examine/inventory")