from textworld_env import TextWorldEnv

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
        ob, reward, done, info = env.step(cmd)    # exactly what evaluation.py does
        total += reward
        print(f"> {cmd:36s} reward={reward} score={info['score']} done={done}")
        if done:
            break
    print("sum of rewards =", total)

run("./TextWorld/vault_A.z8", walk_A, 18, "A: winning path")
run("./TextWorld/vault_A.z8", ["open green chest"], 18, "A: trap")
run("./TextWorld/vault_A.z8", ["look"] * 5, 3, "A: step limit 3")