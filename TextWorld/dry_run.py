"""Free check of the TextWorld pipeline: the real evaluator loop, with a dummy agent (no LLM, no API key)."""
import random, sys
from pathlib import Path

JERICHO = Path(__file__).resolve().parents[1] / "Jericho"
sys.path.insert(0, str(JERICHO))           # so that "import main" and "src..." work

import main
from src.evaluation import GameEvaluator

class DummyAgent:
    """Same methods as JitRLAgent, but picks a random valid action."""
    guiding_prompt = "dummy"
    def start_episode(self): pass
    def generate_action(self, state_node, info=None):
        return random.choice(info["valid"]), "(dummy, no LLM)"
    def update_game_history_reward(self, reward, score): pass
    def end_episode(self, state, score): pass

if __name__ == "__main__":
    sys.argv = ["main.py", "--tw_schedule", "A:2,B:2", "--game_name", "vault",
                "--env_step_limit", "18", "--output_path", str(JERICHO / "output" / "dry_run")]
    args = main.parse_args()
    ev = GameEvaluator(args)
    ev.log_dir = str(JERICHO / "output" / "dry_run" / "logs")
    agent = DummyAgent()
    print("episodes:", args.eval_runs)
    for i in range(args.eval_runs):
        score, log = ev.run_game_episode(agent, episode_num=i)
        header = open(log).readline().strip()
        print(f"episode {i}: score={score} | {header.split('Game file: ')[-1].split('/')[-1]}")