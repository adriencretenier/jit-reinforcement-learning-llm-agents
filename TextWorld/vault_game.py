import textworld
from textworld import GameMaker

def build_game(key_chest, trap_chest, path):
    
    M = GameMaker()                                 

    # STATIC SCENE 

    # --- Rooms ---
    store = M.new_room("Store", desc="A dusty storeroom. Three chests stand against the wall: "
                                 "a blue chest, a green chest and a red chest. "
                                 "A heavy storage door leads east.")
    workshop = M.new_room("Workshop", desc="A small workshop. Two cabinets on either side of the room: "
                                 "a left cabinet and a right cabinet. "
                                 "A sealed gate leads east.")
    vault = M.new_room("Vault", desc="A small vault with bare stone walls. The trophy rests on a pedestal.")


    # --- Connections --- 
    pathA = M.connect(store.east, workshop.west)         
    store_door = M.new_door(pathA, name="storage door", desc="A heavy wooden door.")
    pathB = M.connect(workshop.east, vault.west)    
    gate = M.new_door(pathB, name="sealed gate", desc="A massive iron gate.")

    # --- Chests in the storage room --- 
    blue_chest = M.new(type="c", name="blue chest", desc="A plain blue chest")      
    green_chest = M.new(type="c", name="green chest", desc="A plain green chest")      
    red_chest= M.new(type="c", name="red chest", desc="A plain red chest")      
    store.add(blue_chest, green_chest, red_chest)
    # Close chests at initialization
    M.add_fact("closed", blue_chest)
    M.add_fact("closed", green_chest)
    M.add_fact("closed", red_chest)
    # Place the store key in one of the chests
    store_key = M.new(type="k", name="store key", desc="A small iron key")                    
    chests = {"blue": blue_chest, "green": green_chest, "red": red_chest}
    chests[key_chest].add(store_key)   
    M.add_fact("match", store_key, store_door)   
    M.add_fact("locked", store_door)               

    # --- Cabinets in the workshop --- 
    left_cabinet = M.new(type="c", name="left cabinet", desc="A cabinet on the left")      
    right_cabinet = M.new(type="c", name="right cabinet", desc="A cabinet on the right") 
    M.add_fact("closed", left_cabinet)
    M.add_fact("closed", right_cabinet)
    workshop.add(left_cabinet, right_cabinet)
    gate_key = M.new(type="k", name="gate key", desc="A big steel key")           
    left_cabinet.add(gate_key)
    M.add_fact("match", gate_key, gate)   
    M.add_fact("locked", gate)  

    # --- The goal object in the vault ---
    trophy = M.new(type="o", name="trophy", desc="A golden and shiny trophy")          
    vault.add(trophy)


    # GAME MECHANICS  

    M.set_player(store)
    walkthrough = [
        f"open {key_chest} chest", f"take store key from {key_chest} chest",
        "unlock storage door with store key", "open storage door", "go east",
        "open left cabinet", "take gate key from left cabinet",
        "unlock sealed gate with gate key", "open sealed gate", "go east",
        "take trophy",
    ]

    # --- Intermediate points system --- 
    q_key  = M.new_quest_using_commands(walkthrough[:2]); q_key.reward  = 1  # key taken
    q_door = M.new_quest_using_commands(walkthrough[:4]); q_door.reward = 1  # door open
    q_gate = M.new_quest_using_commands(walkthrough[:9]); q_gate.reward = 1  # gate open
    q_win  = M.new_quest_using_commands(walkthrough);     q_win.reward  = 2  # trophy taken
    # --- Traps ---
    trap_chest_event = M.new_event_using_commands([f"open {trap_chest} chest"])
    trap_cabinet = M.new_event_using_commands(walkthrough[:5] + ["open right cabinet"])
    q_win.fail_events = [trap_chest_event, trap_cabinet]

    M.quests = [q_key, q_door, q_gate, q_win]

    game = M.build()
    game.objective = "Find a way into the vault and take the trophy."
    opts = textworld.GameOptions()
    opts.path = path
    opts.force_recompile = True
    return textworld.generator.compile_game(game, opts), walkthrough

game_A, walk_A = build_game("blue", "red", "./TextWorld/vault_A.z8") # key in blue, trap in green
game_B, walk_B = build_game("red",  "blue",  "./TextWorld/vault_B.z8") # key in red, trap in blue


def trace(game, commands):
    env = textworld.start(game, textworld.EnvInfos(feedback=True))
    state = env.reset()
    texts = [state.feedback]                 # the intro + first room text
    for cmd in commands:
        state, _, _ = env.step(cmd)
        texts.append(state.feedback)         # what the game answers
    return texts

probe = ["look", "examine blue chest", "examine green chest",
         "examine red chest", "inventory"]
print("Identical before choosing:", trace(game_A, probe) == trace(game_B, probe))

# --- Quick check: play the solution automatically ---
def play(game, commands, label):
    infos = textworld.EnvInfos(score=True, max_score=True, won=True, lost=True)
    env = textworld.start(game, infos)
    state = env.reset()
    print(f"--- {label}")
    for cmd in commands:
        state, score, done = env.step(cmd)
        print(f"> {cmd:38s} score={score}/{state.max_score} won={state.won} lost={state.lost}")
        if done:
            break

print("--- GAME A ---")
play(game_A, walk_A, "winning path")
play(game_A, ["open red chest"], "chest trap")
play(game_A, walk_A[:5] + ["open right cabinet"], "cabinet trap")
play(game_A, ["open green chest"], "green is empty in A")
print("--- GAME B ---")
play(game_B, walk_B, "winning path")
play(game_B, ["open blue chest"], "chest trap")
play(game_B, walk_B[:5] + ["open right cabinet"], "cabinet trap")