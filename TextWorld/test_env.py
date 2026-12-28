from pathlib import Path
from textworld_env import TextWorldEnv

HERE = Path(__file__).parent                     # the TextWorld/ folder
GAME_A = str(HERE / "vault_A.z8")

walk_A = ["open blue chest", "take store key from blue chest",
    "unlock storage door with store key", "open storage door", "go east",
    "open left cabinet", "take gate key from left cabinet",
    "unlock sealed gate with gate key", "open sealed gate", "go east", "take trophy"]

def run(game, commands, step_limit, label):
    env = TextWorldEnv(game, step_limit)
    ob, info = env.reset()
    print(f"--- {label}  (valid at start: {len(info['valid'])} actions)")
    total = 0
    for cmd in commands:
        ob, reward, done, info = env.step(cmd)
        total += reward
        print(f"> {cmd:36s} reward={reward} score={info['score']} done={done}")
        if done:
            break
    print("sum of rewards =", total)

# 1. Cleaning check: no banner, no "0/1" at the end
env = TextWorldEnv(GAME_A, 18)
ob, _ = env.reset()
print("OPENING TEXT:", repr(ob))

# 2. Behaviour checks (same as before)
run(GAME_A, walk_A, 18, "A: winning path")
run(GAME_A, ["open red chest"], 18, "A: trap")
run(GAME_A, ["look"] * 5, 3, "A: step limit 3")

env = TextWorldEnv(GAME_A, 18)
env.reset()
_, _, _, info = env.step("open green chest")
print("after green (empty):", info["valid"])          # expected: open blue/red chest still there
env.step("open blue chest")
_, _, _, info = env.step("take store key from blue chest")
print("after taking the key:", info["valid"])         # expected: no open/close ... chest