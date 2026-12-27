import textworld
import re

def clean(text):
    text = text.rsplit("\n>", 1)[0]                                       
    lines = [l for l in text.splitlines() if re.search(r"[A-Za-z]", l)]   
    return "\n".join(l.strip() for l in lines).strip()                    

class TextWorldEnv:
    def __init__(self, game_file, step_limit):
        self.game_file = game_file
        self.step_limit = step_limit
        self.steps = 0 
        self.prev_score = 0

        self.infos = textworld.EnvInfos(
            admissible_commands=True,   # the valid actions
            inventory=True,             # what the player carries
            description=True,           # the current room's text
            score=True, won=True, lost=True,
        )
        self.env = textworld.start(game_file, self.infos)

    def _make_info(self, state):
        return {
            "valid": [a for a in (state.admissible_commands or [])
                      if not a.startswith(("look", "inventory", "examine"))],
            "inv":   state.inventory.lower(),
            "look":  state.description.lower(),
            "score": state.score,
        }

    def reset(self):
        state = self.env.reset()
        self.steps = 0 
        self.prev_score = 0
        ob = clean(state.feedback).lower()
        return ob, self._make_info(state)

    def step(self, action):
        state, score, done = self.env.step(action)
        self.steps += 1
        reward = score - self.prev_score
        self.prev_score = score

        if self.steps >= self.step_limit:     
            done = True

        ob = clean(state.feedback).lower()
        info = self._make_info(state)
        return ob, reward, done, info   


def parse_schedule(schedule, game_files):
    """
    schedule   : "A:15,B:15,A:15"
    game_files : {"A": "path/vault_A.z8", "B": "path/vault_B.z8"}
    returns    : a list with one game file per episode (45 items here)
    """
    schedule_parsed = []
    for sequence in schedule.split(','):
        version, iterations = sequence.strip().split(':')
        schedule_parsed.extend([game_files[version.strip()]] * int(iterations))
    return schedule_parsed


if __name__ == "__main__":
    s = parse_schedule("A:2, B:3", {"A": "vault_A.z8", "B": "vault_B.z8"})
    print(s, len(s))

        