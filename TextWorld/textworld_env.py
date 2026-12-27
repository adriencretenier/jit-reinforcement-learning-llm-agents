import textworld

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
            "valid": state.admissible_commands or [],
            "inv":   state.inventory.lower(),
            "look":  state.description.lower(),
            "score": state.score,
        }

    def reset(self):
        state = self.env.reset()
        self.steps = 0 
        self.prev_score = 0
        ob = state.feedback.lower()
        return ob, self._make_info(state)

    def step(self, action):
        state, score, done = self.env.step(action)
        self.steps += 1
        reward = score - self.prev_score
        self.prev_score = score

        if self.steps >= self.step_limit:     
            done = True

        ob = state.feedback.lower()
        info = self._make_info(state)
        return ob, reward, done, info         